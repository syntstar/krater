// The prompt path's FP8 hyper-connection kernels of the 2048-wide shape, hc_read_f8 and gr_up_mix_f8, against a CPU
// reference.  E4M3 codes of hc_read_f8 must be exact, sums close, the bytes after every output untouched.  Synthetic.
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

#include <basalt/gpu/runtime.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace p = basalt::prefill;
namespace {
constexpr int N = 2048, HC = 4, D = N * HC, LR = 256;
constexpr size_t GUARD = 256;
int g_bad = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "GPU error in %s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
void expect(bool ok, const char* what, int T, double got, double limit) {
    if (ok) return;
    ++g_bad;
    std::printf("FAIL %s, %d tokens: %g (limit %g)\n", what, T, got, limit);
}
// device memory with a guard after it
template <typename V> struct Buf {
    V* d = nullptr;
    size_t n;
    explicit Buf(size_t n) : n(n) {
        ck(cudaMalloc(&d, n * sizeof(V) + GUARD), "malloc");
        ck(cudaMemset(d, 0xA5, n * sizeof(V) + GUARD), "memset");
    }
    explicit Buf(const std::vector<V>& v) : Buf(v.size()) { ck(cudaMemcpy(d, v.data(), n * sizeof(V), cudaMemcpyHostToDevice), "upload"); }
    Buf(const Buf&) = delete;
    ~Buf() { cudaFree(d); }
    std::vector<V> get(const char* what, int T) const {
        std::vector<uint8_t> raw(n * sizeof(V) + GUARD);
        ck(cudaMemcpy(raw.data(), d, raw.size(), cudaMemcpyDeviceToHost), "download");
        const auto hit = std::count_if(raw.end() - (long) GUARD, raw.end(), [](uint8_t b) { return b != 0xA5; });
        expect(hit == 0, (std::string(what) + " guard bytes").c_str(), T, (double) hit, 0);
        std::vector<V> v(n);
        std::memcpy(v.data(), raw.data(), n * sizeof(V));
        return v;
    }
};

float from_bf(uint16_t h) { const uint32_t u = (uint32_t) h << 16; float f; std::memcpy(&f, &u, 4); return f; }
uint16_t to_bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t) (u >> 16); }
double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }
// E4M3 from its definition: bias 7, subnormal step 2^-9, largest finite 448
double from_e4m3(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e ? std::ldexp(8 + m, e - 10) : std::ldexp(m, -9);
    return c & 128 ? -v : v;
}
uint8_t to_e4m3(float f) {
    const uint8_t s = std::signbit(f) ? 128 : 0;
    const double a = std::min(std::fabs((double) f), 448.0);
    const int e = a < std::ldexp(1.0, -6) ? -6 : std::ilogb(a);
    const int q = (int) std::nearbyint(std::ldexp(a, 3 - e));   // half to even; 16 carries into the next exponent
    return (uint8_t) (s | (e == -6 ? q : ((e + 6) << 3) + q));
}
std::vector<uint16_t> bf_rows(size_t n, float sd, std::mt19937& g) {
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = to_bf(nd(g));
    return v;
}

enum Mode { kRead, kWrite, kCombine };
void hc_read(int T, Mode mode, std::mt19937& g) {
    constexpr float EPS = 1e-6f;
    constexpr int K = 10, ROWS = 64;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto R = bf_rows((size_t) T * D, 1.0f, g);
    // streams of very different size, so that codes cover the subnormal range too
    std::vector<float> wn(D), inj((size_t) T * HC), w((size_t) T * K), sg((size_t) T);
    for (int i = 0; i < D; ++i) wn[i] = nd(g) * std::ldexp(1.0f, -(i % 13));
    for (auto& x : inj) x = nd(g) * 4;
    for (auto& x : w) x = std::fabs(nd(g)) / K;
    for (auto& x : sg) x = nd(g);
    const auto wi = bf_rows((size_t) HC * D, 0.02f, g), bo = bf_rows((size_t) T * N, 0.5f, g);
    const auto dm = bf_rows((size_t) ROWS * N, 0.5f, g), sh = bf_rows((size_t) T * N, 0.5f, g);
    std::vector<int32_t> slot((size_t) T * K);
    for (auto& x : slot) x = (int32_t) (g() % ROWS);
    if (mode == kRead) std::fill_n(R.begin() + (long) (T - 1) * D, D, (uint16_t) 0);   // an all-zero token: scale 0, codes 0

    Buf<uint16_t> dR(R), dwi(wi), dbo(bo), ddm(dm), dsh(sh);
    Buf<float> dwn(wn), dinj(inj), dw(w), dsg(sg), drs((size_t) T * HC), dxs((size_t) T);
    Buf<int32_t> dslot(slot);
    Buf<uint8_t> dxq((size_t) T * D);
    p::HcCombine cb;
    cb.Dm = ddm.d; cb.slot = dslot.d; cb.w = dw.d; cb.shared = dsh.d; cb.sg = dsg.d; cb.k = K;
    p::hc_read_f8(dR.d, mode == kWrite ? dbo.d : nullptr, dinj.d, dwn.d, dwi.d, EPS, drs.d, dxq.d, dxs.d, T, nullptr,
                  mode == kCombine ? &cb : nullptr);
    ck(cudaDeviceSynchronize(), "hc_read_f8");
    const auto R1 = dR.get("hc_read R", T);
    const auto rs = drs.get("hc_read rs", T), xs = dxs.get("hc_read xs", T), inj1 = dinj.get("hc_read inj", T);
    const auto xq = dxq.get("hc_read xq", T);

    double e_R = 0, e_rs = 0, e_inj = 0, e_xs = 0;
    long codes = 0;
    std::vector<float> z(D);
    for (int t = 0; t < T; ++t) {
        float amax = 0;
        for (int c = 0; c < HC; ++c) {
            const double sc = 2 * sigm(inj[(size_t) t * HC + c] / HC);
            double ss = 0;
            for (int d = 0; d < N; ++d) {
                const size_t i = (size_t) t * D + c * N + d;
                double want = from_bf(R[i]), b = 0;
                if (mode == kWrite) b = from_bf(bo[(size_t) t * N + d]);
                if (mode == kCombine) {
                    for (int k = 0; k < K; ++k) b += (double) w[(size_t) t * K + k] * from_bf(dm[(size_t) slot[(size_t) t * K + k] * N + d]);
                    b += from_bf(sh[(size_t) t * N + d]) * sigm(sg[t]);
                }
                const double term = std::fabs(want) + std::fabs(b * sc);
                want += b * sc;
                const double got = from_bf(R1[i]);
                e_R = std::max(e_R, term > 0 ? std::fabs(got - want) / term : std::fabs(got));
                ss += got * got;
            }
            const double want_rs = 1 / std::sqrt(ss / N + EPS), got_rs = rs[(size_t) t * HC + c];
            e_rs = std::max(e_rs, std::fabs(got_rs / want_rs - 1));
            for (int d = 0; d < N; ++d) {   // the kernel's own products, from the rows and scales it stored
                const float x = from_bf(R1[(size_t) t * D + c * N + d]) * rs[(size_t) t * HC + c];
                z[(size_t) c * N + d] = x * wn[(size_t) c * N + d];
                amax = std::max(amax, std::fabs(z[(size_t) c * N + d]));
            }
        }
        for (int j = 0; j < HC; ++j) {
            double s = 0, a = 1e-30;
            for (int i = 0; i < D; ++i) { const double v = (double) z[i] * from_bf(wi[(size_t) j * D + i]); s += v; a += std::fabs(v); }
            e_inj = std::max(e_inj, std::fabs(inj1[(size_t) t * HC + j] - s) / a);
        }
        const float scale = amax / 448.0f, inv = scale > 0 ? 1.0f / scale : 0.0f;
        e_xs = std::max(e_xs, (double) std::fabs(xs[t] - scale));
        for (int i = 0; i < D; ++i) codes += xq[(size_t) t * D + i] != to_e4m3(z[i] * inv);
    }
    const char* m = mode == kRead ? "read" : mode == kWrite ? "write" : "combine";
    std::printf("hc_read_f8 %-7s %4d tokens: R %.1e rs %.1e inj %.1e scale %.1e, %ld of %ld codes differ\n", m, T, e_R, e_rs, e_inj,
                e_xs, codes, (long) T * D);
    if (mode == kRead) expect(R1 == R, "hc_read R unchanged", T, 1, 0);
    expect(e_R <= 8e-3, "hc_read R", T, e_R, 8e-3);   // two BF16 roundings (combine and write), 2^-8 each
    expect(e_rs <= 1e-6, "hc_read rs", T, e_rs, 1e-6);
    expect(e_inj <= 1e-6, "hc_read inj", T, e_inj, 1e-6);
    expect(e_xs == 0, "hc_read scale", T, e_xs, 0);
    expect(codes == 0, "hc_read codes", T, (double) codes, 0);
}

void up_mix(int T, std::mt19937& g) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> lo((size_t) T * LR), wn(D), rs((size_t) T * HC);
    for (auto& x : lo) x = nd(g) * 4;
    for (auto& x : wn) x = nd(g);
    for (auto& x : rs) x = 0.5f + std::fabs(nd(g));
    const auto R = bf_rows((size_t) T * D, 1.0f, g);
    std::vector<uint8_t> wq((size_t) D * LR);
    std::vector<uint16_t> ws(D);
    std::vector<double> wd(wq.size());
    for (int r = 0; r < D; ++r) {
        ws[r] = to_bf((0.5f + std::fabs(nd(g))) * 1e-3f);
        for (int k = 0; k < LR; ++k) {
            const size_t i = (size_t) r * LR + k;
            wd[i] = from_e4m3(wq[i] = to_e4m3(nd(g) * 120 * std::ldexp(1.0f, -(k % 11))));
        }
    }
    Buf<float> dlo(lo), dwn(wn), drs(rs), dls((size_t) T), dm((size_t) T * N);
    Buf<uint8_t> dwq(wq), dlq((size_t) T * LR);
    Buf<uint16_t> dws(ws), dR(R), dm16((size_t) T * N), dmh((size_t) T * N);
    p::gr_up_mix_f8(dlo.d, dlq.d, dls.d, dwq.d, dws.d, dR.d, drs.d, dwn.d, dm.d, dm16.d, dmh.d, T, nullptr);
    ck(cudaDeviceSynchronize(), "gr_up_mix_f8");
    const auto lq = dlq.get("up_mix lq", T);
    const auto ls = dls.get("up_mix ls", T), mixed = dm.get("up_mix mixed", T);
    const auto m16 = dm16.get("up_mix mixed16", T), mh = dmh.get("up_mix mixed_h", T);
    double e_lq = 0, e_mix = 0, gate = 0;
    long b16 = 0, bh = 0;
    std::vector<double> a(LR);
    for (int t = 0; t < T; ++t) {
        double amax = 0;
        for (int k = 0; k < LR; ++k) { const double x = lo[(size_t) t * LR + k] / HC; a[k] = x * sigm(x); amax = std::max(amax, std::fabs(a[k])); }
        for (int k = 0; k < LR; ++k) {   // half a code step: 1/16 of the value, or half the subnormal step
            const double got = from_e4m3(lq[(size_t) t * LR + k]), want = a[k] * 448 / amax;
            e_lq = std::max(e_lq, std::fabs(got - want) / std::max(std::fabs(want) / 16, std::ldexp(1.0, -10)));
            a[k] = got * ls[t];
        }
        for (int d = 0; d < N; ++d) {
            double s = 0, mag = 1e-30;
            for (int c = 0; c < HC; ++c) {
                const int r = c * N + d;
                const double* wr = wd.data() + (size_t) r * LR;
                double acc = 0;
                for (int k = 0; k < LR; ++k) acc += a[k] * wr[k];
                const double gv = acc * from_bf(ws[r]);
                gate = std::max(gate, std::fabs(gv));
                const double v = (double) from_bf(R[(size_t) t * D + r]) * rs[(size_t) t * HC + c] * wn[r];
                s += v * sigm(gv); mag += std::fabs(v);
            }
            const size_t i = (size_t) t * N + d;
            e_mix = std::max(e_mix, std::fabs(mixed[i] - s / HC) / (mag / HC));
            b16 += m16[i] != to_bf(mixed[i]);
            uint16_t h; const _Float16 f = (_Float16) mixed[i]; std::memcpy(&h, &f, 2);
            bh += mh[i] != h;
        }
    }
    std::printf("gr_up_mix_f8      %4d tokens: codes %.3f of half a step, mix %.1e (gates to %.1f), %ld BF16 and %ld FP16 differ\n", T,
                e_lq, e_mix, gate, b16, bh);
    expect(e_lq <= 1.001, "up_mix codes", T, e_lq, 1.001);
    expect(e_mix <= 2e-6, "up_mix mixed", T, e_mix, 2e-6);
    expect(gate > 0.5, "up_mix gates too flat to test", T, gate, 0.5);
    expect(b16 == 0, "up_mix mixed16", T, (double) b16, 0);
    expect(bh == 0, "up_mix mixed_h", T, (double) bh, 0);
}
}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd == 0) return 77;
    std::mt19937 g(7);
    for (const int T : {1, 129, 300}) {   // 128-token tiles: under one, one over, a partial third
        for (const Mode m : {kRead, kWrite, kCombine}) hc_read(T, m, g);
        up_mix(T, g);
    }
    std::printf(g_bad ? "hc_prompt_f8_parity: %d FAILED\n" : "hc_prompt_f8_parity: all passed\n", g_bad);
    return g_bad ? 1 : 0;
}
