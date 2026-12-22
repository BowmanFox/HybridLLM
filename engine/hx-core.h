// hx: expert store shared by the runtime (hx.cpp, inside llama.dll) and the packer (hx-pack.cpp).
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <immintrin.h>
#include "ggml.h"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace hx {

constexpr size_t PAGE = 4096;
inline size_t up(size_t n, size_t a = PAGE) { return (n + a - 1) / a * a; }

[[noreturn]] inline void fail(const std::string & m) { throw std::runtime_error("hx: " + m); }

inline void * try_page_alloc(size_t n) {
#ifdef _WIN32
    void * p = VirtualAlloc(nullptr, n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    void * p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) p = nullptr;
#endif
    return p;
}
inline void * page_alloc(size_t n) {
    void * p = try_page_alloc(n);
    if (!p) fail("not enough system RAM (" + std::to_string(n >> 20) + " MiB)");
    return p;
}
inline void page_free(void * p, size_t n) {
#ifdef _WIN32
    (void) n; VirtualFree(p, 0, MEM_RELEASE);
#else
    munmap(p, n);
#endif
}

#ifdef _WIN32
inline std::wstring wide(const std::string & s) {
    std::wstring w(MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0), 0);
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), &w[0], (int) w.size());
    return w;
}
#endif
inline FILE * open_file(const std::string & p, const char * m) {
#ifdef _WIN32
    return _wfopen(wide(p).c_str(), wide(m).c_str());
#else
    return fopen(p.c_str(), m);
#endif
}

// unbuffered reads at any offset; thread safe
struct File {
#ifdef _WIN32
    HANDLE h = INVALID_HANDLE_VALUE;
#else
    int h = -1;
#endif
    uint64_t size = 0;
    std::string name;
    explicit File(const std::string & path) : name(path) {
#ifdef _WIN32
        h = CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                        OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) fail("cannot open " + path);
        LARGE_INTEGER s; GetFileSizeEx(h, &s); size = s.QuadPart;
#else
        h = open(path.c_str(), O_RDONLY | O_DIRECT);
        if (h < 0) h = open(path.c_str(), O_RDONLY);
        if (h < 0) fail("cannot open " + path);
        size = lseek(h, 0, SEEK_END);
#endif
    }
    File(const File &) = delete;
    ~File() {
#ifdef _WIN32
        CloseHandle(h);
#else
        close(h);
#endif
    }
    // buf must be page aligned with room for up(n) + PAGE bytes; returns where the data starts in it
    uint8_t * read(uint64_t off, size_t n, uint8_t * buf) const {
        if (off + n > size) fail("read past the end of " + name);
        const uint64_t a = off / PAGE * PAGE;
        const size_t want = up((size_t) (off - a) + n), need = (size_t) (off - a) + n;
        size_t got = 0;
        while (got < need) {
            const size_t step = std::min<size_t>(want - got, 8u << 20);
#ifdef _WIN32
            OVERLAPPED o = {};
            const uint64_t at = a + got;
            o.Offset = (DWORD) at; o.OffsetHigh = (DWORD) (at >> 32);
            thread_local HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            o.hEvent = ev;
            DWORD r = 0;
            if (!ReadFile(h, buf + got, (DWORD) step, nullptr, &o) && GetLastError() != ERROR_IO_PENDING) fail("read failed: " + name);
            if (!GetOverlappedResult(h, &o, &r, TRUE)) fail("read failed: " + name);
#else
            const ssize_t r = pread(h, buf + got, step, a + got);
            if (r < 0) fail("read failed: " + name);
#endif
            if (r == 0) fail("short read: " + name);
            got += r;
            if (got < need && got % PAGE) fail("unaligned short read: " + name);
        }
        return buf + (off - a);
    }
};

struct Part { int type = 0; int64_t n = 0, rows = 0; int file = 0; uint64_t off = 0; size_t row_bytes = 0, bytes = 0, stride = 0; };  // of one expert
struct Layer { int il = -1; std::vector<Part> parts; };

// The index the launcher writes. '|' separates fields:
//   H|n_expert|n_embd|bmax|rows_per_codebook|act|clamp|post norm    act: see activate(); bmax 0: no pack
//   F|path                                         files, numbered in order
//   T|il|part|ggml type|n|rows|file|offset|stride  part: 0 up, 1 gate, 2 down; stride: from one expert to the next
//   P|pack path|eps path                           bitplane pack and error profiles (written by hx-pack)
struct Index {
    int n_expert = 0, bmax = 0; int64_t n_embd = 0, rows_cb = 1; int act = 0, post_norm = 0; float clampv = 0;
    std::vector<std::string> files; std::vector<Layer> layers; std::map<int, int> by_il;
    std::string pack, eps;

    explicit Index(const std::string & path) {
#ifdef _WIN32
        std::ifstream in(wide(path).c_str());
#else
        std::ifstream in(path);
#endif
        if (!in) fail("cannot open the index " + path);
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::vector<std::string> f; std::stringstream ss(line); std::string x;
            while (std::getline(ss, x, '|')) f.push_back(x);
            if (f.empty()) continue;
            auto I = [&](size_t i) { return (int64_t) std::stoll(f.at(i)); };
            if (f[0] == "H") { n_expert = (int) I(1); n_embd = I(2); bmax = (int) I(3); rows_cb = I(4); act = (int) I(5); clampv = std::stof(f.at(6)); post_norm = (int) I(7); }
            else if (f[0] == "F") files.push_back(f.at(1));
            else if (f[0] == "P") { pack = f.at(1); eps = f.at(2); }
            else if (f[0] == "T") {
                const int il = (int) I(1);
                if (!by_il.count(il)) { by_il[il] = (int) layers.size(); layers.push_back({}); layers.back().il = il; }
                Layer & l = layers[by_il[il]];
                if (l.parts.empty()) l.parts.resize(3);
                Part & p = l.parts.at(I(2));
                p.type = (int) I(3); p.n = I(4); p.rows = I(5); p.file = (int) I(6); p.off = I(7);
                p.row_bytes = ggml_row_size((ggml_type) p.type, p.n); p.bytes = p.row_bytes * p.rows; p.stride = I(8);
            }
        }
        if (layers.empty() || n_expert < 1) fail("the index is empty");
        for (const auto & l : layers) {
            if (!l.parts[0].rows || !l.parts[2].rows) fail("a layer has no up / down experts");
            for (const auto & p : l.parts) {
                if (p.rows && bmax && p.n % 8) fail("row length is not a multiple of 8");
            }
        }
    }
    // ---- pack geometry: per expert bmax planes, each page aligned; the codebooks follow plane 0
    int64_t n_cb(const Layer & l) const { int64_t n = 0; for (auto & p : l.parts) n += (p.rows + rows_cb - 1) / rows_cb; return n; }
    size_t cb_nodes() const { return (size_t(2) << bmax) - 2; }                       // depth 1 .. bmax
    size_t plane_bits(const Layer & l) const { size_t n = 0; for (auto & p : l.parts) n += size_t(p.n) / 8 * p.rows; return n; }
    size_t plane_bytes(const Layer & l, int j) const { return plane_bits(l) + (j ? 0 : n_cb(l) * cb_nodes() * sizeof(float)); }
    size_t expert_stride(const Layer & l) const { size_t n = 0; for (int j = 0; j < bmax; j++) n += up(plane_bytes(l, j)); return n; }
    uint64_t plane_off(int li, int e, int j) const {
        uint64_t o = 0;
        for (int i = 0; i < li; i++) o += (uint64_t) expert_stride(layers[i]) * n_expert;
        const Layer & l = layers[li];
        o += (uint64_t) expert_stride(l) * e;
        for (int i = 0; i < j; i++) o += up(plane_bytes(l, i));
        return o;
    }
};

inline float hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps(a, a, 1)));
}

inline float dot(const float * a, const float * b, int64_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    float r = hsum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < n; i++) r += a[i] * b[i];
    return r;
}

// one row in its GGUF type -> f32
inline void decode_row(int type, const uint8_t * src, float * dst, int64_t n) {
    if (type == GGML_TYPE_MXFP4) {                       // 17 bytes per 32 weights: shared exponent, 16 x 2 nibbles
        const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
        const __m128i lo4 = _mm_set1_epi8(15);
        for (int64_t i = 0; i < n; i += 32, src += 17, dst += 32) {
            const uint32_t e = src[0], bits = e < 2 ? 0x00200000u << e : (e - 1) << 23;
            float d; memcpy(&d, &bits, 4);
            const __m256 vd = _mm256_set1_ps(d);
            const __m128i q = _mm_loadu_si128((const __m128i *) (src + 1));
            const __m128i a = _mm_shuffle_epi8(lut, _mm_and_si128(q, lo4));
            const __m128i b = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), lo4));
            _mm256_storeu_ps(dst,      _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a))));
            _mm256_storeu_ps(dst + 8,  _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a, 8)))));
            _mm256_storeu_ps(dst + 16, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b))));
            _mm256_storeu_ps(dst + 24, _mm256_mul_ps(vd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b, 8)))));
        }
        return;
    }
    if (type == GGML_TYPE_F32) { memcpy(dst, src, n * sizeof(float)); return; }
    const auto * tr = ggml_get_type_traits((ggml_type) type);
    if (!tr->to_float) fail(std::string("no decoder for ") + ggml_type_name((ggml_type) type));
    tr->to_float(src, dst, n);
}

struct Spread {                                          // bit i of a byte -> byte i of a u64
    uint64_t t[256];
    Spread() { for (int v = 0; v < 256; v++) { t[v] = 0; for (int i = 0; i < 8; i++) t[v] |= uint64_t((v >> i) & 1) << (8 * i); } }
};
inline const Spread & spread() { static const Spread s; return s; }

// one row from its first b bitplanes. cb: the nodes of this block, depth d starts at 2^d - 2 (PagedMoE 5.2, 7.3)
inline void decode_planes(const uint8_t * const * plane, size_t byte_off, int b, const float * cb, float * dst, int64_t n) {
    const uint64_t * sp = spread().t;
    const float * node = cb + ((size_t(1) << b) - 2);
    const __m256 t0 = b <= 3 ? _mm256_setzero_ps() : _mm256_loadu_ps(node);
    const __m256 t1 = b == 4 ? _mm256_loadu_ps(node + 8) : t0;
    float small[8] = {};
    if (b <= 3) memcpy(small, node, sizeof(float) << b);
    const __m256 ts = _mm256_loadu_ps(small);
    for (int64_t i = 0, k = byte_off; i < n; i += 8, k++) {
        uint64_t idx = 0;
        for (int j = 0; j < b; j++) idx = (idx << 1) | sp[plane[j][k]];
        const __m256i ix = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long) idx));
        __m256 v;
        if (b <= 3) v = _mm256_permutevar8x32_ps(ts, ix);
        else if (b == 4) v = _mm256_blendv_ps(_mm256_permutevar8x32_ps(t0, ix), _mm256_permutevar8x32_ps(t1, ix),
                                              _mm256_castsi256_ps(_mm256_slli_epi32(ix, 28)));
        else v = _mm256_i32gather_ps(node, ix, 4);
        _mm256_storeu_ps(dst + i, v);
    }
}

// where one expert's weights are in memory
struct View {
    const uint8_t * part[3] = {};                        // bmax 0: rows in the GGUF type
    const uint8_t * plane[8] = {};                       // else: bitplanes of all parts, one after another
    const float * cb = nullptr; int bits = 0;
};

inline void expert_row(const Index & ix, const Layer & l, const View & v, int part, int64_t row, float * dst) {
    const Part & p = l.parts[part];
    if (!ix.bmax) { decode_row(p.type, v.part[part] + row * p.row_bytes, dst, p.n); return; }
    size_t off = 0; int64_t cb = 0;
    for (int i = 0; i < part; i++) { off += size_t(l.parts[i].n) / 8 * l.parts[i].rows; cb += (l.parts[i].rows + ix.rows_cb - 1) / ix.rows_cb; }
    decode_planes(v.plane, off + size_t(row) * (p.n / 8), v.bits, v.cb + (cb + row / ix.rows_cb) * ix.cb_nodes(), dst, p.n);
}

// R weight rows times T inputs, over n columns. Every (row, input) pair is summed the same way whatever R and T are,
// so the result does not depend on how many tokens happen to share an expert.
template <int R, int T> inline void kernel(const float * const * w, const float * const * x, int64_t n, float * const * sum) {
    __m256 a[R][T];
    for (int i = 0; i < R; i++) for (int t = 0; t < T; t++) a[i][t] = _mm256_setzero_ps();
    int64_t c = 0;
    for (; c + 8 <= n; c += 8) for (int t = 0; t < T; t++) {
        const __m256 v = _mm256_loadu_ps(x[t] + c);
        for (int i = 0; i < R; i++) a[i][t] = _mm256_fmadd_ps(v, _mm256_loadu_ps(w[i] + c), a[i][t]);
    }
    for (int i = 0; i < R; i++) for (int t = 0; t < T; t++) {
        float y = hsum(a[i][t]);
        for (int64_t d = c; d < n; d++) y += w[i][d] * x[t][d];
        sum[t][i] += y;
    }
}

// rows r0 .. r1 of one part of an expert times np inputs: out(p)[r - r0]. Blocked, so that weights and inputs both stay
// in the CPU caches when a prompt sends many tokens to the same expert.
template <class In, class Out>
inline void multiply(const Index & ix, const Layer & l, const View & v, int part, int64_t r0, int64_t r1, size_t np, In in, Out out) {
    constexpr int RB = 8; constexpr int64_t CB = 1024;
    const int64_t n = l.parts[part].n;
    thread_local std::vector<float> buf; buf.resize(size_t(n) * RB);
    for (int64_t r = r0; r < r1; r += RB) {
        const int m = (int) std::min<int64_t>(RB, r1 - r);
        for (int i = 0; i < m; i++) expert_row(ix, l, v, part, r + i, &buf[size_t(i) * n]);
        for (size_t p = 0; p < np; p++) std::fill_n(out(p) + (r - r0), m, 0.0f);
        for (int64_t c = 0; c < n; c += CB) {
            const int64_t w = std::min(CB, n - c);
            for (int i = 0; i < m;) {
                const int R = m - i >= 4 ? 4 : 1;
                const float * a[4];
                for (int q = 0; q < R; q++) a[q] = &buf[size_t(i + q) * n + c];
                for (size_t p = 0; p < np;) {
                    const int T = np - p >= 2 ? 2 : 1;
                    const float * x[2]; float * y[2];
                    for (int t = 0; t < T; t++) { x[t] = in(p + t) + c; y[t] = out(p + t) + (r - r0) + i; }
                    if (R == 4) { if (T == 2) kernel<4, 2>(a, x, w, y); else kernel<4, 1>(a, x, w, y); }
                    else        { if (T == 2) kernel<1, 2>(a, x, w, y); else kernel<1, 1>(a, x, w, y); }
                    p += T;
                }
                i += R;
            }
        }
    }
}

enum Act { ACT_RELU_SQR = 0, ACT_SILU = 1 };

inline void activate(int act, float clampv, float * up_, const float * gate, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        if (act == ACT_RELU_SQR) {
            float x = up_[i] > 0 ? up_[i] : 0;
            if (clampv > 0) x = std::max(0.0f, clampv * std::tanh(up_[i] / clampv));   // as build_relu_clamp
            up_[i] = x * x;
        } else {
            const float g = gate ? gate[i] : up_[i], s = g / (1.0f + std::exp(-g));
            up_[i] = gate ? s * up_[i] : s;
        }
    }
}

} // namespace hx
