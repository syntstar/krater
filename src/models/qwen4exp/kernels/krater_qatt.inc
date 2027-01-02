// krater_qatt.inc - Krater: the decode attention of a sparse layer for gfx11 (included by qsa_decode_attn_body.inc, G = 8).
// The same sums in the same order as attn_chunk_kernel / attn_merge_kernel, so the same bits; only the waiting is gone: a
// wave asks for all its cells before it computes, and the lane sums of eight heads are folded together.

// eight heads' lane sums at once: lanes swap halves, so 7 exchanges stand for 24; then lanes 4h .. 4h+3 hold head h.
// Two more levels fold four cells the same way: lane 4h + i ends with head h of cell i.
__device__ __forceinline__ float krq_swap(float a, float b, int o, int lane) {
    const bool up = (lane & o) != 0;
    return (up ? b : a) + __shfl_xor_sync(0xffffffffu, up ? a : b, o);
}
__device__ __forceinline__ float krq_heads(const float* s, int lane) {
    const float a = krq_swap(s[0], s[4], 16, lane), b = krq_swap(s[1], s[5], 16, lane), c = krq_swap(s[2], s[6], 16, lane),
                d = krq_swap(s[3], s[7], 16, lane);
    return krq_swap(krq_swap(a, c, 8, lane), krq_swap(b, d, 8, lane), 4, lane);
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) krq_chunk_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                            const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
                                                            int n_kv_heads, int page_size, float scale,
                                                            float* __restrict__ part_acc, float* __restrict__ part_m,
                                                            float* __restrict__ part_l, int n_chunks, int cap,
                                                            long long scratch_stride) {
    static_assert(G == 8 && (KV_MODE == 1 || KV_MODE == 4));
    constexpr int FB = (HD / QK4_0) * (int) sizeof(block_q4_0);   // a head's nvfp4 row
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ float sp[G][CHUNK];
    __shared__ int srow[CHUNK];
    const int n_ids = step[kStepWidth];
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK, n_here = min(CHUNK, n_ids - c0), slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // this lane's 8 dimensions of the 8 query heads
    float qv[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float4* a = reinterpret_cast<const float4*>(q + (size_t) (kvh * G + h) * HD + lane * 8);
        const float4 x = a[0], y = a[1];
        qv[h][0] = x.x; qv[h][1] = x.y; qv[h][2] = x.z; qv[h][3] = x.w;
        qv[h][4] = y.x; qv[h][5] = y.y; qv[h][6] = y.z; qv[h][7] = y.w;
    }
    if (t < CHUNK) {
        int r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t], page = p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    // scores: wave w takes cells w, w + 8, ..: all asked for first (a masked cell reads row 0 and is dropped below)
    {
        int row[8];
        uint2 raw[8];
        uint32_t sb[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) row[k] = srow[warp + 8 * k];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t r = (uint32_t) max(row[k], 0);
            if constexpr (KV_MODE == 1) {
                raw[k] = *reinterpret_cast<const uint2*>(p.k_q + (r * (uint32_t) HD + (uint32_t) lane * 8u));
                sb[k] = p.k_scale[r * (uint32_t) (HD / KV_Q8_GROUP) + (uint32_t) (lane / (KV_Q8_GROUP / 8))];
            } else {
                const uint8_t* b = p.k_q4 + (r * (uint32_t) FB + (uint32_t) (lane >> 2) * (uint32_t) sizeof(block_q4_0));
                sb[k] = *reinterpret_cast<const uint16_t*>(b);
                memcpy(&raw[k], b + 2 + (lane & 1) * 8, 8);
            }
        }
        float at[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float k8[8];
            if constexpr (KV_MODE == 1) {
                const float sc0 = __half2float(__ushort_as_half((unsigned short) sb[k])), sc = isfinite(sc0) ? sc0 : 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) k8[j] = (float) packed_s8(j < 4 ? raw[k].x : raw[k].y, j & 3) * sc;
            } else {
                const int hi = (lane >> 1) & 1;
                const float d = kv4_e4m3_value(hi ? (sb[k] >> 8) : (sb[k] & 0xffu)) * 16384.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t by = ((j < 4 ? raw[k].x : raw[k].y) >> (8 * (j & 3) + 4 * hi)) & 15u;
                    k8[j] = kv4_e2m1_value14(by) * d;
                }
            }
            float s[G];
#pragma unroll
            for (int h = 0; h < G; ++h)
                s[h] = k8[0] * qv[h][0] + k8[1] * qv[h][1] + k8[2] * qv[h][2] + k8[3] * qv[h][3] + k8[4] * qv[h][4] +
                       k8[5] * qv[h][5] + k8[6] * qv[h][6] + k8[7] * qv[h][7];
            at[k] = krq_heads(s, lane);
        }
        const int h = lane >> 2, i = lane & 3;
#pragma unroll
        for (int k = 0; k < 8; k += 4) {
            const float v = krq_swap(krq_swap(at[k], at[k + 2], 2, lane), krq_swap(at[k + 1], at[k + 3], 2, lane), 1, lane);
            const int c = warp + 8 * (k + i);
            sp[h][c] = (c < n_here && srow[c] >= 0) ? v * scale : -FLT_MAX;
        }
    }
    __syncthreads();
    {
        const int h = warp;
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t, 16 cells in flight
    constexpr int B = 16;
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; c += B) {
        int code[B], row[B];
        uint32_t sb[B];
#pragma unroll
        for (int k = 0; k < B; ++k) row[k] = srow[c + k];
#pragma unroll
        for (int k = 0; k < B; ++k) {
            const uint32_t r = (uint32_t) (c + k < n_here ? max(row[k], 0) : 0);
            if constexpr (KV_MODE == 1) {
                code[k] = p.v_q[r * (uint32_t) HD + (uint32_t) t];
                sb[k] = p.v_scale[r * (uint32_t) (HD / KV_Q8_GROUP) + (uint32_t) (t / KV_Q8_GROUP)];
            } else {
                const uint8_t* b = p.v_q4 + (r * (uint32_t) FB + (uint32_t) warp * (uint32_t) sizeof(block_q4_0));
                sb[k] = b[lane >> 4];
                code[k] = b[2 + (lane & 15)];
            }
        }
#pragma unroll
        for (int k = 0; k < B; ++k) {
            const bool ok = c + k < n_here && row[k] >= 0;
            float v;
            if constexpr (KV_MODE == 1) {
                const float sc0 = __half2float(__ushort_as_half((unsigned short) sb[k]));
                v = (float) code[k] * (isfinite(sc0) ? sc0 : 0.0f);
            } else {
                v = kv4_e2m1_value14(((uint32_t) code[k] >> (lane < 16 ? 0 : 4)) & 15u) * (kv4_e4m3_value(sb[k]) * 16384.0f);
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float w = sp[h][c + k], n = fmaf(w, v, acc[h]);
                acc[h] = ok ? n : acc[h];
            }
        }
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

// attn_merge_kernel with eight chunks in flight.  ROT: a rotated cache's output H o is turned back here (fwht256's
// butterflies in its order, so its bits): wave j holds elements 32 j + lane, the other seven come through the group's memory.
template <bool ROT>
__global__ void __launch_bounds__(HD) krq_merge_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                                                       const float* __restrict__ part_l, int n_chunks, float* __restrict__ attn,
                                                       long long scratch_stride, const float* __restrict__ q_full,
                                                       float* __restrict__ attn_gated, void* __restrict__ xq) {
    constexpr int B = 8;
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x, kvh = h / G, hl = h % G, d = threadIdx.x;
    const uint32_t s0 = (uint32_t) (kvh * n_chunks) * G + (uint32_t) hl;
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; c += B) {
        float m[B];
#pragma unroll
        for (int k = 0; k < B; ++k) m[k] = part_m[s0 + (uint32_t) min(c + k, n_chunks - 1) * G];
#pragma unroll
        for (int k = 0; k < B; ++k) M = fmaxf(M, m[k]);
    }
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_chunks; c += B) {
        float m[B], l[B], a[B];
#pragma unroll
        for (int k = 0; k < B; ++k) {
            const uint32_t s = s0 + (uint32_t) min(c + k, n_chunks - 1) * G;
            m[k] = part_m[s];
            l[k] = part_l[s];
            a[k] = part_acc[s * (uint32_t) HD + (uint32_t) d];
        }
#pragma unroll
        for (int k = 0; k < B; ++k) {
            const bool ok = c + k < n_chunks && m[k] != -FLT_MAX;
            const float w = __expf(m[k] - M), Ln = fmaf(l[k], w, L), an = fmaf(a[k], w, acc);
            L = ok ? Ln : L;
            acc = ok ? an : acc;
        }
    }
    float out = L > 0.0f ? acc / L : 0.0f;
    if constexpr (ROT) {
        __shared__ float turned[HD];
        turned[d] = basalt::kernels::fwht256_lane_bits(out, d & 31, 1.0f / 16.0f);
        __syncthreads();
        float reg[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) reg[j] = turned[j * 32 + (d & 31)];
        basalt::kernels::fwht256_high_bits(reg);
        out = reg[d >> 5];
    }
    attn[(size_t) h * HD + d] = out;
    if (q_full != nullptr && attn_gated != nullptr) {
        const size_t gh = (size_t) blockIdx.y * (size_t) gridDim.x + (size_t) h;
        const float raw = q_full[gh * (2 * HD) + HD + d];
        const float gv = out * (1.0f / (1.0f + expf(-raw)));
        attn_gated[gh * HD + d] = gv;
        if (xq != nullptr)
            basalt::kernels::q8_1_store_fm(gv, static_cast<basalt::kernels::Q81Fm*>(xq), (gh * HD + (size_t) d) / 32, d & 31);
    }
}

// BASALT_KRATER_QATT: bit 0 the chunks, bit 1 the merge, bit 2 the merge turns a rotated cache's output back (7)
inline int krq_on() {
    const char* e = std::getenv("BASALT_KRATER_QATT");
    return e != nullptr ? std::atoi(e) : 7;
}
