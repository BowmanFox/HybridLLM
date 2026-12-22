// hx-pack: offline work for hx.
//   hx-pack pack <index> <threads>                    tree codebooks, bitplanes and error profiles (PagedMoE 5, 6.1)
//   hx-pack fit-keep <index> <trace.keep> <out>       KEEP's prefill -> decode map, by ridge regression (4.1)
//   hx-pack fit-cecar <index> <trace.ids> <k> <out>   CECAR's hot / cold eviction scorers (A.2)
#include "hx-core.h"
#include <chrono>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>
using namespace hx;

static FILE * fopen_u(const std::string & p, const char * m) {
    FILE * f = open_file(p, m);
    if (!f) fail("cannot open " + p);
    return f;
}
static void seek(FILE * f, uint64_t o) {
#ifdef _WIN32
    if (_fseeki64(f, (long long) o, SEEK_SET)) fail("seek failed");
#else
    if (fseeko(f, (off_t) o, SEEK_SET)) fail("seek failed");
#endif
}
static void move_file(const std::string & a, const std::string & b) {
#ifdef _WIN32
    if (!MoveFileExW(wide(a).c_str(), wide(b).c_str(), MOVEFILE_REPLACE_EXISTING)) fail("cannot rename " + a);
#else
    if (rename(a.c_str(), b.c_str())) fail("cannot rename " + a);
#endif
}

// one block of weights -> sorted codebook + indices + the reconstruction value of every tree node
struct Coder {
    static constexpr int BINS = 4096;
    int bmax; std::vector<double> cnt, sum; std::vector<int> bin_of; std::vector<uint8_t> code;
    explicit Coder(int b) : bmax(b), cnt(BINS), sum(BINS), code(BINS) {}
    void encode(const float * w, size_t n, uint8_t * idx, float * nodes) {
        const int K = 1 << bmax;
        float lim = 0;
        for (size_t i = 0; i < n; i++) lim = std::max(lim, std::fabs(w[i]));
        if (!(lim > 0)) lim = 1e-30f;
        // square-root companding: fine bins near zero, where most weights are
        bin_of.resize(n);
        std::fill(cnt.begin(), cnt.end(), 0); std::fill(sum.begin(), sum.end(), 0);
        for (size_t i = 0; i < n; i++) {
            const float a = std::sqrt(std::fabs(w[i]) / lim) * (BINS / 2 - 1);
            const int b = w[i] < 0 ? BINS / 2 - 1 - (int) a : BINS / 2 + (int) a;
            bin_of[i] = b; cnt[b]++; sum[b] += w[i];
        }
        std::vector<int> used;
        for (int b = 0; b < BINS; b++) if (cnt[b] > 0) used.push_back(b);
        const int m = (int) used.size();
        std::vector<double> c(K), f(K);
        std::vector<int> cut(K + 1);
        if (m <= K) {                                                    // every value gets its own codeword, spread over
            for (int j = 0; j < K; j++) cut[j] = int((int64_t(j) * m + K - 1) / K);   // the tree so that each prefix splits them evenly
            cut[K] = m;
        } else {                                                         // 1-D k-means: start at quantiles of |w|^(2/3) mass
            double tot = 0, run = 0; int j = 0;
            for (int b : used) tot += std::cbrt(cnt[b]);
            cut[0] = 0;
            for (int i = 0; i < m; i++) { run += std::cbrt(cnt[used[i]]); while (j + 1 < K && run >= tot * (j + 1) / K) cut[++j] = i + 1; }
            while (j < K) cut[++j] = m;
            for (int it = 0; it < 60; it++) {
                for (int q = 0; q < K; q++) { double a = 0, s = 0; for (int i = cut[q]; i < cut[q + 1]; i++) { a += cnt[used[i]]; s += sum[used[i]]; }
                    f[q] = a; c[q] = a > 0 ? s / a : cut[q] < m ? sum[used[cut[q]]] / cnt[used[cut[q]]] : lim; }
                bool moved = false;
                for (int q = 1; q < K; q++) {
                    const double mid = (c[q - 1] + c[q]) / 2;
                    int i = cut[q];
                    while (i > cut[q - 1] && sum[used[i - 1]] / cnt[used[i - 1]] > mid) i--;
                    while (i < m && sum[used[i]] / cnt[used[i]] <= mid) i++;
                    if (i != cut[q]) { cut[q] = i; moved = true; }
                }
                if (!moved) break;
            }
        }
        for (int q = 0; q < K; q++) {
            double a = 0, s = 0;
            for (int i = cut[q]; i < cut[q + 1]; i++) { a += cnt[used[i]]; s += sum[used[i]]; code[used[i]] = (uint8_t) q; }
            f[q] = a; c[q] = a > 0 ? s / a : q ? c[q - 1] : 0;
        }
        for (size_t i = 0; i < n; i++) idx[i] = code[bin_of[i]];
        for (int d = bmax; d >= 1; d--) {                                // leaves, then frequency-weighted parents
            float * nd = nodes + ((size_t(1) << d) - 2);
            for (int q = 0; q < (1 << d); q++) nd[q] = (float) c[q];
            for (int q = 0; q < (1 << (d - 1)); q++) {
                const double a = f[2 * q], b = f[2 * q + 1];
                c[q] = a + b > 0 ? (a * c[2 * q] + b * c[2 * q + 1]) / (a + b) : (c[2 * q] + c[2 * q + 1]) / 2; f[q] = a + b;
            }
        }
    }
};

static void run_expert(const Index & ix, const Layer & l, const View & v, const float * z, int nz, std::vector<float> & out) {
    const Part & U = l.parts[0], & G = l.parts[1], & D = l.parts[2];
    std::vector<float> row(std::max(U.n, D.n)), h(size_t(nz) * U.rows), g(nz);
    for (int64_t r = 0; r < U.rows; r++) {
        expert_row(ix, l, v, 0, r, row.data());
        for (int i = 0; i < nz; i++) h[i * U.rows + r] = dot(row.data(), z + i * U.n, U.n);
        if (G.rows) {
            expert_row(ix, l, v, 1, r, row.data());
            for (int i = 0; i < nz; i++) { const float x = dot(row.data(), z + i * U.n, U.n); activate(ix.act, ix.clampv, &h[i * U.rows + r], &x, 1); }
        } else for (int i = 0; i < nz; i++) activate(ix.act, ix.clampv, &h[i * U.rows + r], nullptr, 1);
    }
    out.assign(size_t(nz) * D.rows, 0);
    for (int64_t r = 0; r < D.rows; r++) {
        expert_row(ix, l, v, 2, r, row.data());
        for (int i = 0; i < nz; i++) out[i * D.rows + r] = dot(row.data(), &h[i * U.rows], D.n);
    }
    if (ix.post_norm) for (int i = 0; i < nz; i++) {                     // the model normalises each expert's output
        float * o = &out[i * D.rows]; const float s = std::sqrt(dot(o, o, D.rows) / D.rows) + 1e-12f;
        for (int64_t r = 0; r < D.rows; r++) o[r] /= s;
    }
}

static void pack(const std::string & index, int nt) {
    Index ix(index);
    if (ix.bmax < 1 || ix.bmax > 8 || ix.pack.empty()) fail("the index asks for no pack");
    Index raw = ix; raw.bmax = 0;
    std::vector<std::unique_ptr<File>> files;
    for (auto & f : ix.files) files.push_back(std::make_unique<File>(f));
    const int nl = (int) ix.layers.size(), ne = ix.n_expert, B = ix.bmax;
    const std::string pp = ix.pack + ".part", ep = ix.eps + ".part";
    const uint64_t total = ix.plane_off(nl - 1, ne - 1, B - 1) + up(ix.plane_bytes(ix.layers[nl - 1], B - 1));
    fclose(fopen_u(ep, "ab")); fclose(fopen_u(pp, "ab"));
    FILE * fe = fopen_u(ep, "r+b"); fseek(fe, 0, SEEK_END);
    const int done = int(ftell(fe) / (4 * size_t(ne) * B));              // whole layers only: safe to continue after a stop
    seek(fe, uint64_t(done) * 4 * ne * B);
    if (done) printf("continuing after %d of %d layers\n", done, nl);
    std::mt19937 rng(7); std::normal_distribution<float> nd;
    const int NZ = 4;
    std::vector<float> z(size_t(NZ) * ix.n_embd);
    for (auto & x : z) x = nd(rng);
    std::vector<double> mean(B, 0);
    const auto t0 = std::chrono::steady_clock::now();
    for (int li = done; li < nl; li++) {
        const Layer & l = ix.layers[li];
        std::vector<float> eps(size_t(ne) * B);
        std::atomic<int> next{0}; std::string err; std::mutex em; std::vector<std::thread> th;
        for (int t = 0; t < nt; t++) th.emplace_back([&] {
            try {
                FILE * fp = fopen_u(pp, "r+b");
                size_t src = 0, nw = 0; int64_t rn = 0;
                for (auto & p : l.parts) { src += up(p.bytes) + 2 * PAGE; nw += p.n * p.rows; rn = std::max(rn, p.n); }
                uint8_t * buf = (uint8_t *) page_alloc(src);
                std::vector<float> w(size_t(rn) * ix.rows_cb); std::vector<uint8_t> idx(size_t(rn) * ix.rows_cb);
                Coder coder(B);
                std::vector<std::vector<uint8_t>> pl(B);
                for (int j = 0; j < B; j++) pl[j].resize(up(ix.plane_bytes(l, j)));
                std::vector<float> ref, got;
                for (int e; (e = next++) < ne;) {
                    View vr, vp; uint8_t * at = buf;
                    for (int i = 0; i < 3; i++) if (l.parts[i].rows) {
                        const Part & p = l.parts[i];
                        vr.part[i] = files[p.file]->read(p.off + (uint64_t) p.stride * e, p.bytes, at); at += up(p.bytes) + 2 * PAGE;
                    }
                    float * cb = (float *) (pl[0].data() + ix.plane_bits(l));
                    size_t byte = 0;
                    for (int i = 0; i < 3; i++) {
                        const Part & p = l.parts[i];
                        for (int64_t r = 0; r < p.rows; r += ix.rows_cb) {
                            const int64_t nr = std::min(ix.rows_cb, p.rows - r);
                            for (int64_t q = 0; q < nr; q++) decode_row(p.type, vr.part[i] + (r + q) * p.row_bytes, &w[q * p.n], p.n);
                            coder.encode(w.data(), size_t(nr * p.n), idx.data(), cb); cb += ix.cb_nodes();
                            for (int64_t x = 0; x < nr * p.n; x += 8, byte++) {
                                uint64_t v; memcpy(&v, &idx[x], 8);
                                for (int j = 0; j < B; j++)
                                    pl[j][byte] = (uint8_t) _mm_movemask_epi8(_mm_cvtsi64_si128((long long) (v << (7 - (B - 1 - j)))));
                            }
                        }
                    }
                    for (int j = 0; j < B; j++) vp.plane[j] = pl[j].data();
                    vp.cb = (const float *) (pl[0].data() + ix.plane_bits(l));
                    run_expert(raw, l, vr, z.data(), NZ, ref);
                    for (int b = 1; b <= B; b++) {                       // PagedMoE eq. in 6.1
                        vp.bits = b; run_expert(ix, l, vp, z.data(), NZ, got);
                        double s = 0;
                        for (int i = 0; i < NZ; i++) {
                            double d = 0; const double zn = std::sqrt((double) dot(&z[i * ix.n_embd], &z[i * ix.n_embd], ix.n_embd));
                            for (int64_t r = 0; r < l.parts[2].rows; r++) { const double x = got[i * l.parts[2].rows + r] - ref[i * l.parts[2].rows + r]; d += x * x; }
                            s += std::sqrt(d) / zn;
                        }
                        eps[size_t(e) * B + b - 1] = float((s / NZ) * (s / NZ));
                    }
                    for (int j = 0; j < B; j++) { seek(fp, ix.plane_off(li, e, j)); if (fwrite(pl[j].data(), 1, pl[j].size(), fp) != pl[j].size()) fail("write failed (disk full?)"); }
                }
                if (fclose(fp)) fail("write failed (disk full?)");
#ifdef _WIN32
                VirtualFree(buf, 0, MEM_RELEASE);
#else
                munmap(buf, src);
#endif
            } catch (const std::exception & x) { std::lock_guard<std::mutex> g(em); err = x.what(); next = ne; }
        });
        for (auto & t : th) t.join();
        if (!err.empty()) throw std::runtime_error(err);
        if (fwrite(eps.data(), 4, eps.size(), fe) != eps.size() || fflush(fe)) fail("write failed (disk full?)");
        for (int e = 0; e < ne; e++) for (int b = 0; b < B; b++) mean[b] += std::sqrt(eps[size_t(e) * B + b]) / ne / (nl - done);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("layer %d/%d  %.0f s left\n", li + 1, nl, s / (li + 1 - done) * (nl - li - 1)); fflush(stdout);
    }
    fclose(fe);
    move_file(ep, ix.eps); move_file(pp, ix.pack);
    printf("packed %.2f GiB; mean output error by bits:", total / 1073741824.0);
    for (int b = 0; b < B; b++) printf(" %d:%.4f", b + 1, mean[b]);
    printf("\n");
}

static std::vector<float> load_f(const std::string & p) {
    FILE * f = fopen_u(p, "rb"); std::vector<float> v; float b[4096]; size_t n;
    while ((n = fread(b, 4, 4096, f)) > 0) v.insert(v.end(), b, b + n);
    fclose(f); return v;
}

// share of the response's saliency that the n best-ranked experts hold
static double held(const std::vector<float> & v, const float * s, int K, int n) {
    std::vector<int> o(K); std::iota(o.begin(), o.end(), 0);
    std::partial_sort(o.begin(), o.begin() + n, o.end(), [&](int a, int b) { return v[a] != v[b] ? v[a] > v[b] : a < b; });
    double a = 0, t = 1e-30; for (int i = 0; i < K; i++) t += s[i]; for (int i = 0; i < n; i++) a += s[o[i]];
    return a / t;
}

static std::vector<double> ridge(const std::vector<std::vector<float>> & R, const std::vector<std::vector<float>> & Y, int K, double lam, double c0) {
    std::vector<double> A(size_t(K) * K, 0), B(size_t(K) * K, 0);
    for (size_t n = 0; n < R.size(); n++) for (int i = 0; i < K; i++) if (R[n][i]) for (int j = 0; j < K; j++) {
        A[size_t(i) * K + j] += double(R[n][i]) * R[n][j]; B[size_t(i) * K + j] += R[n][i] * (Y[n][j] - c0 * R[n][j]);
    }
    double tr = 1e-30; for (int i = 0; i < K; i++) tr += A[size_t(i) * K + i];
    for (int i = 0; i < K; i++) A[size_t(i) * K + i] += lam * tr / K + 1e-12;
    for (int i = 0; i < K; i++) for (int j = 0; j <= i; j++) {           // Cholesky
        double s = A[size_t(i) * K + j]; for (int q = 0; q < j; q++) s -= A[size_t(i) * K + q] * A[size_t(j) * K + q];
        A[size_t(i) * K + j] = i == j ? std::sqrt(std::max(s, 1e-30)) : s / A[size_t(j) * K + j];
    }
    for (int i = 0; i < K; i++) { for (int q = 0; q < i; q++) { const double a = A[size_t(i) * K + q]; for (int c = 0; c < K; c++) B[size_t(i) * K + c] -= a * B[size_t(q) * K + c]; }
        for (int c = 0; c < K; c++) B[size_t(i) * K + c] /= A[size_t(i) * K + i]; }
    for (int i = K; i-- > 0;) { for (int q = i + 1; q < K; q++) { const double a = A[size_t(q) * K + i]; for (int c = 0; c < K; c++) B[size_t(i) * K + c] -= a * B[size_t(q) * K + c]; }
        for (int c = 0; c < K; c++) B[size_t(i) * K + c] /= A[size_t(i) * K + i]; }
    for (int i = 0; i < K; i++) B[size_t(i) * K + i] += c0;
    return B;
}

static void fit_keep(const std::string & index, const std::string & trace, const std::string & out) {
    Index ix(index); const int nl = (int) ix.layers.size(), K = ix.n_expert;
    const auto v = load_f(trace); const size_t rec = size_t(nl) * 2 * K, N = v.size() / rec;
    if (N < 8) fail("KEEP needs at least 8 calibration samples, got " + std::to_string(N));
    const double lams[] = { 0.01, 0.1, 1, 10, 100 };
    const size_t ntr = N - std::max<size_t>(2, N / 4); const int top = std::max(1, K / 4);
    std::vector<double> qual(5, 0); double base = 0; int used = 0;
    std::vector<std::vector<std::vector<float>>> R(nl), Y(nl), S(nl); std::vector<double> c0(nl, 0);
    for (int l = 0; l < nl; l++) {
        double a = 0, b = 1e-30;
        for (size_t n = 0; n < N; n++) {
            const float * r = &v[n * rec + size_t(l) * 2 * K], * s = r + K;
            const double rt = std::accumulate(r, r + K, 0.0), st = std::accumulate(s, s + K, 0.0);
            if (!(rt > 0) || !(st > 0)) continue;                        // the last layer never sees the prompt
            std::vector<float> x(K), y(K);
            for (int i = 0; i < K; i++) { x[i] = float(r[i] / rt); y[i] = (float) std::sqrt(s[i] / st); a += x[i] * y[i]; b += double(x[i]) * x[i]; }
            R[l].push_back(x); Y[l].push_back(y); S[l].emplace_back(s, s + K);
        }
        c0[l] = a / b;                                                   // with little data the map falls back to "rank by use"
        if (R[l].size() != N) continue;
        used++;
        const std::vector<std::vector<float>> Rt(R[l].begin(), R[l].begin() + ntr), Yt(Y[l].begin(), Y[l].begin() + ntr);
        for (size_t n = ntr; n < N; n++) base += held(R[l][n], S[l][n].data(), K, top) / (N - ntr);
        for (int q = 0; q < 5; q++) {
            const auto T = ridge(Rt, Yt, K, lams[q], c0[l]);
            for (size_t n = ntr; n < N; n++) {
                std::vector<float> p(K, 0); for (int i = 0; i < K; i++) if (R[l][n][i]) for (int j = 0; j < K; j++) p[j] += float(R[l][n][i] * T[size_t(i) * K + j]);
                qual[q] += held(p, S[l][n].data(), K, top) / (N - ntr);
            }
        }
    }
    if (!used) fail("the trace has no layer with both a prompt and a response");
    const int q = int(std::max_element(qual.begin(), qual.end()) - qual.begin());
    FILE * f = fopen_u(out, "wb");
    for (int l = 0; l < nl; l++) {
        std::vector<double> T(size_t(K) * K, 0);
        if (R[l].empty()) for (int i = 0; i < K; i++) T[size_t(i) * K + i] = 1; else T = ridge(R[l], Y[l], K, lams[q], c0[l]);
        std::vector<float> t(T.begin(), T.end()); fwrite(t.data(), 4, t.size(), f);
    }
    if (fclose(f)) fail("write failed");
    printf("{\"samples\": %zu, \"lambda\": %g, \"held_by_use\": %.4f, \"held_by_map\": %.4f}\n", N, lams[q], base / used, qual[q] / used);
}

struct Net { float w1[16][2], b1[16], w2[16], b2; };
static Net train(const std::vector<std::array<float, 3>> & d, std::mt19937 & rng, double & mse) {
    constexpr int P = sizeof(Net) / 4;
    Net n; float * p = (float *) &n; std::normal_distribution<float> nd(0, 0.7f);
    for (int i = 0; i < P; i++) p[i] = nd(rng);
    std::vector<double> m(P, 0), s(P, 0); std::uniform_int_distribution<size_t> pick(0, d.size() - 1);
    const int steps = 3000;
    for (int t = 1; t <= steps; t++) {                                   // Adam on the squared error
        double g[P] = {}; Net * G = nullptr; (void) G;
        for (int b = 0; b < 64; b++) {
            const auto & x = d[pick(rng)]; float h[16], y = n.b2;
            for (int i = 0; i < 16; i++) { h[i] = std::max(0.0f, n.w1[i][0] * x[0] + n.w1[i][1] * x[1] + n.b1[i]); y += n.w2[i] * h[i]; }
            const float o = 1 / (1 + std::exp(-y)); const double e = 2 * (o - x[2]) * o * (1 - o) / 64;
            for (int i = 0; i < 16; i++) { if (h[i] > 0) { const double q = e * n.w2[i]; g[i * 2] += q * x[0]; g[i * 2 + 1] += q * x[1]; g[32 + i] += q; } g[48 + i] += e * h[i]; }
            g[64] += e;
        }
        const double lr = 0.02 * (1 - 0.9 * t / steps);
        for (int i = 0; i < P; i++) { m[i] = 0.9 * m[i] + 0.1 * g[i]; s[i] = 0.999 * s[i] + 0.001 * g[i] * g[i];
            p[i] -= float(lr * (m[i] / (1 - std::pow(0.9, t))) / (std::sqrt(s[i] / (1 - std::pow(0.999, t))) + 1e-8)); }
    }
    mse = 0;
    for (auto & x : d) { float y = n.b2; for (int i = 0; i < 16; i++) y += n.w2[i] * std::max(0.0f, n.w1[i][0] * x[0] + n.w1[i][1] * x[1] + n.b1[i]);
        const double e = 1 / (1 + std::exp(-y)) - x[2]; mse += e * e / d.size(); }
    return n;
}

static void fit_cecar(const std::string & index, const std::string & trace, int k, const std::string & out) {
    Index ix(index); const int nl = (int) ix.layers.size(), K = ix.n_expert;
    if (k < 1 || k > K) fail("bad k");
    std::vector<std::vector<uint16_t>> h(nl);
    FILE * f = fopen_u(trace, "rb"); std::vector<uint16_t> r(1 + k);
    while (fread(r.data(), 2, r.size(), f) == r.size()) { if (r[0] >= nl) fail("the trace does not fit this model"); h[r[0]].insert(h[r[0]].end(), r.begin() + 1, r.end()); }
    fclose(f);
    FILE * o = fopen_u(out, "wb"); std::mt19937 rng(11); double mh = 0, mc = 0;
    for (int l = 0; l < nl; l++) {
        const int64_t T = (int64_t) h[l].size() / k;
        if (T < 64) fail("CECAR needs at least 64 traced tokens per layer, got " + std::to_string(T));
        const int64_t FAR_ = 1 << 30;
        std::vector<int64_t> next(K, FAR_), dist(size_t(T) * K);         // reuse distance of every expert after step t
        for (int64_t t = T; t-- > 0;) { for (int e = 0; e < K; e++) dist[t * K + e] = next[e] == FAR_ ? FAR_ : next[e] - t; for (int i = 0; i < k; i++) next[h[l][t * k + i]] = t; }
        std::vector<int64_t> dh(T); std::vector<int64_t> tmp(K); double md = 0; int64_t nd = 0;
        for (int64_t t = 0; t < T; t++) { tmp.assign(&dist[t * K], &dist[t * K] + K); std::nth_element(tmp.begin(), tmp.begin() + k - 1, tmp.end()); dh[t] = std::max<int64_t>(2, tmp[k - 1]); if (dh[t] < FAR_) { md += (double) dh[t]; nd++; } }
        const int64_t dc = std::max<int64_t>(4, int64_t(2.5 * md / std::max<int64_t>(1, nd)));   // the paper's example: 15 for 6
        std::vector<int64_t> last(K, -1), use(K, 0); int64_t mx = 1; std::vector<std::array<float, 3>> H, C;
        for (int64_t t = 0; t < T; t++) {
            for (int i = 0; i < k; i++) { const int e = h[l][t * k + i]; last[e] = t; mx = std::max(mx, ++use[e]); }
            const int64_t end = T - t;                                   // too close to the end to know "far"
            for (int e = 0; e < K; e++) {
                if (last[e] < 0) continue;
                const int64_t D = dist[t * K + e]; const float a = 1.0f / float(t - last[e] + 1), b = float(use[e]) / float(mx);
                if (dh[t] < FAR_ && (D < FAR_ || end > dh[t])) H.push_back({a, b, D < dh[t] ? float(D - 1) / float(dh[t] - 1) : 1.0f});
                if (D < FAR_ || end > 2 * dc) C.push_back({a, b, D < dc ? 0.0f : D < 2 * dc ? 0.5f : 1.0f});
            }
        }
        if (H.size() < 64 || C.size() < 64) fail("the trace is too short to train CECAR's scorers");
        double a, b; const Net x = train(H, rng, a), y = train(C, rng, b); mh += a / nl; mc += b / nl;
        fwrite(&x, sizeof x, 1, o); fwrite(&y, sizeof y, 1, o);
    }
    if (fclose(o)) fail("write failed");
    printf("{\"tokens\": %zu, \"hot_mse\": %.4f, \"cold_mse\": %.4f}\n", h[0].size() / k, mh, mc);
}

int main(int argc, char ** argv) {
    std::vector<std::string> a;
#ifdef _WIN32
    int n; LPWSTR * w = CommandLineToArgvW(GetCommandLineW(), &n);
    for (int i = 0; i < n; i++) { std::string s(WideCharToMultiByte(CP_UTF8, 0, w[i], -1, nullptr, 0, nullptr, nullptr), 0); WideCharToMultiByte(CP_UTF8, 0, w[i], -1, &s[0], (int) s.size(), nullptr, nullptr); s.pop_back(); a.push_back(s); }
    argc = n; (void) argv;
#else
    a.assign(argv, argv + argc);
#endif
    try {
        if (argc >= 4 && a[1] == "pack") pack(a[2], std::max(1, atoi(a[3].c_str())));
        else if (argc >= 5 && a[1] == "fit-keep") fit_keep(a[2], a[3], a[4]);
        else if (argc >= 6 && a[1] == "fit-cecar") fit_cecar(a[2], a[3], atoi(a[4].c_str()), a[5]);
        else { fprintf(stderr, "usage: hx-pack pack|fit-keep|fit-cecar ...\n"); return 2; }
    } catch (const std::exception & e) { fprintf(stderr, "%s\n", e.what()); return 1; }
    return 0;
}
