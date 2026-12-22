// hx: runs the routed experts of a MoE model from its own store instead of the memory-mapped GGUF, and
// changes the routing where a method asks for it. Everything is off unless HX_INDEX is set.
//
//   HX_MODE    off    experts stay with llama.cpp (its GPU expert cache keeps working)
//              exact  experts read from the GGUF with unbuffered parallel reads into a RAM cache; same output
//              paged  PagedMoE (2611.03173): bitplane prefixes, precision per expert chosen before the read
//              apro   APRO-MoE (2612.16084): the low bitplanes of every expert stay in RAM, the rest is loaded
//                     for the experts with the most recent gate mass
//   HX_KEEP    KEEP (2611.36547): share of experts kept for decoding (0..1), or "auto" for what fits in RAM
//   HX_KEEP_T  its calibrated prefill -> decode map (hx-pack fit-keep); without it experts are ranked by use
//   HX_CECAR   CECAR (2611.20119): its rank threshold tau; an uncached expert ranked below tau is skipped
//   HX_CECAR_M its margin index m; HX_CECAR_NET the trained eviction scorer (hx-pack fit-cecar)
//   HX_RAM_MIB RAM for experts; HX_IO reader threads; HX_BITS average bits (paged)
//   HX_APRO_LOW bits kept in RAM for all; HX_APRO_EVERY, HX_APRO_HALF, HX_APRO_GAIN its update rule
//   HX_TRACE   file prefix for calibration traces; HX_STATS json file with counters
#include "hx.h"
#include "hx-core.h"
#include "llama-batch.h"
#include "llama-impl.h"
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

using namespace hx;

namespace {

#ifdef _WIN32
std::string env(const char * k, const char * d = "") {                      // UTF-8: folder names can hold anything
    const wchar_t * v = _wgetenv(wide(k).c_str());
    if (!v || !*v) return d;
    std::string s(WideCharToMultiByte(CP_UTF8, 0, v, -1, nullptr, 0, nullptr, nullptr), 0);
    WideCharToMultiByte(CP_UTF8, 0, v, -1, &s[0], (int) s.size(), nullptr, nullptr);
    s.pop_back();
    return s;
}
#else
std::string env(const char * k, const char * d = "") { const char * v = getenv(k); return v && *v ? v : d; }
#endif
double envf(const char * k, double d) { const std::string s = env(k); return s.empty() ? d : atof(s.c_str()); }

enum Mode { OFF, EXACT, PAGED, APRO };

struct Slot {
    uint8_t * mem = nullptr;
    const uint8_t * at[3] = {};                 // where each part (exact) or the plane (at[0]) starts
    int li = -1, e = -1, j = 0, pins = 0;
    uint64_t tick = 0;
    std::atomic<int> state{0};                  // 0 free, 1 loading, 2 ready
};

struct Seq {                                    // what KEEP knows about one sequence
    int64_t n = 0;                              // tokens recorded
    std::vector<std::vector<uint16_t>> hist;    // layer -> k ids per token (0xFFFF: not seen by this layer)
    std::vector<std::vector<uint32_t>> cnt;     // layer -> uses per expert
    std::vector<char> dirty;                    // layer -> the prompt grew since the kept set was chosen
    std::vector<std::vector<char>> keep;        // layer -> expert kept? empty: no restriction
    std::vector<std::vector<uint32_t>> pcnt;    // trace: prompt uses
    std::vector<std::vector<double>> sal;       // trace: g * |f| over the response
};

struct Job {
    int e = 0, bits = 1, got = 0;               // got: planes acquired so far
    std::vector<int> pairs;                     // token * k + rank
    Slot * s[8] = {};
    std::vector<float> h;                       // hidden activations, n_ff per pair
    std::atomic<int> next1{0}, done1{0}, next2{0}, done2{0};
    int n1 = 0, n2 = 0;
    std::atomic<int> state{0};                  // 0 waiting for slots, 1 waiting for reads, 2 can run, 3 finished
    View v;
};

struct Net { float w1[16][2], b1[16], w2[16], b2; };   // CECAR A.2.2: one small network shared by all experts
inline float net_eval(const Net & n, float r, float f) {
    float y = n.b2;
    for (int i = 0; i < 16; i++) y += n.w2[i] * std::max(0.0f, n.w1[i][0] * r + n.w1[i][1] * f + n.b1[i]);
    return 1.0f / (1.0f + std::exp(-y));
}

struct Engine {
    Index ix;
    Mode mode = OFF;
    int k = 0, nl = 0, ne = 0;

    // ---- store
    std::vector<std::unique_ptr<File>> files; std::unique_ptr<File> pack;
    std::vector<std::unique_ptr<Slot>> slots; size_t slot_bytes = 0;
    std::unordered_map<uint64_t, Slot *> where;
    std::mutex mu; std::condition_variable io_cv, done_cv;
    std::deque<Slot *> io, io_low; std::vector<std::thread> readers;
    std::string io_error;
    std::atomic<uint32_t> events{0}; std::atomic<int> sleepers{0};
    // Windows rounds short waits up to a 15 ms tick, so a sleeping thread has to be woken by what it waits for
    void event() {
        events.fetch_add(1);
        if (sleepers.load() > 0) { { std::lock_guard<std::mutex> l(done_mu); } done_cv.notify_all(); }
    }
    std::mutex done_mu;
    uint64_t tick = 0;
    std::vector<int> layer_slots;               // slots in use per layer (CECAR keeps one cache per layer)
    std::vector<std::vector<char>> kept;        // union of the kept sets, protected from eviction

    // ---- options
    double keep_share = 0; bool keep_auto = false; std::vector<std::vector<float>> keep_T;
    int tau = 0, margin = 0; std::vector<Net> hot, cold; double ccap = 0.5;
    double bits = 3; std::vector<float> eps;    // [layer][expert][bit]
    int low = 2, apro_every = 16; double half = 256, gain = 0.02; int hi_slots = 0;
    std::vector<uint8_t *> base; std::vector<size_t> base_stride;       // apro: the low planes of every expert
    std::vector<std::vector<double>> mass; std::vector<std::vector<char>> high; std::vector<int64_t> seen; int64_t since = 0;

    // ---- routing state
    std::map<int, Seq> seqs;
    std::vector<std::vector<int64_t>> last_use, uses; std::vector<int64_t> step;   // CECAR recency / frequency
    struct Tok { int seq; int64_t pos; bool out; };
    std::vector<Tok> toks; std::vector<int> outs;
    std::vector<std::vector<char>> skip;        // layer -> pair dropped by CECAR
    std::string trace; FILE * f_ids = nullptr, * f_keep = nullptr;

    // ---- the running op
    std::vector<std::unique_ptr<Job>> jobs; size_t njobs = 0, next_job = 0; std::atomic<int> left{0};
    std::atomic<int> phase{0}, finished{0}, acc_done{0};
    std::atomic<bool> failed{false};

    // ---- counters
    std::atomic<uint64_t> bytes_read{0}; uint64_t hits = 0, misses = 0, skipped = 0, bit_sum = 0, ran = 0, dec_miss = 0, dec_tok = 0;
    double t_wait = 0, t_op = 0; int64_t last_stats = 0;

    explicit Engine(const std::string & index) : ix(index) {
        const std::string m = env("HX_MODE", "off");
        mode = m == "exact" ? EXACT : m == "paged" ? PAGED : m == "apro" ? APRO : OFF;
        nl = (int) ix.layers.size(); ne = ix.n_expert;
        if (mode == EXACT) ix.bmax = 0;
        if ((mode == PAGED || mode == APRO) && ix.bmax < 1) fail("this mode needs a bitplane pack");
        kept.assign(nl, std::vector<char>(ne, 0));
        last_use.assign(nl, std::vector<int64_t>(ne, -1)); uses.assign(nl, std::vector<int64_t>(ne, 0));
        step.assign(nl, 0); skip.resize(nl); layer_slots.assign(nl, 0);

        const std::string ks = env("HX_KEEP");
        keep_auto = ks == "auto"; keep_share = keep_auto ? 1 : ks.empty() ? 0 : atof(ks.c_str());
        if (keep_auto && mode != EXACT && mode != PAGED) fail("HX_KEEP=auto needs HX_MODE exact or paged");
        load_keep(env("HX_KEEP_T"));
        tau = (int) envf("HX_CECAR", 0); margin = (int) envf("HX_CECAR_M", 0);
        if (tau && mode != EXACT && mode != PAGED) fail("CECAR needs HX_MODE exact or paged");
        load_net(env("HX_CECAR_NET"));
        trace = env("HX_TRACE");
        if (!trace.empty()) {
            f_ids = open_file(trace + ".ids", "wb"); f_keep = open_file(trace + ".keep", "wb");
            if (!f_ids || !f_keep) fail("cannot write the trace " + trace);
        }
        if (mode != OFF) open_store();
        LLAMA_LOG_INFO("hx: mode %s, %d layers x %d experts, %zu slots of %.1f MiB, keep %s, cecar tau %d%s\n", m.c_str(), nl, ne,
                       slots.size(), slot_bytes / 1048576.0, ks.empty() ? "off" : ks.c_str(), tau, trace.empty() ? "" : ", tracing");
    }

    void flush() { if (f_keep) { for (auto & s : seqs) end_trace(s.second); fflush(f_keep); fflush(f_ids); } write_stats(true); }

    static std::vector<float> read_floats(const std::string & path, size_t want) {
        FILE * f = open_file(path, "rb");
        if (!f) fail("cannot open " + path);
        std::vector<float> v(want + 1);
        const size_t got = fread(v.data(), 4, want + 1, f);
        fclose(f);
        if (got != want) fail(path + " does not fit this model");
        v.pop_back();
        return v;
    }
    void load_keep(const std::string & p) {
        if (p.empty()) return;
        const auto v = read_floats(p, size_t(nl) * ne * ne);
        for (int l = 0; l < nl; l++) keep_T.emplace_back(v.begin() + size_t(l) * ne * ne, v.begin() + size_t(l + 1) * ne * ne);
    }
    void load_net(const std::string & p) {
        if (p.empty()) return;
        const auto v = read_floats(p, size_t(nl) * 2 * sizeof(Net) / 4);
        hot.resize(nl); cold.resize(nl);
        for (int l = 0; l < nl; l++) { memcpy((void *) &hot[l], &v[l * 2 * sizeof(Net) / 4], sizeof(Net)); memcpy((void *) &cold[l], &v[(l * 2 + 1) * sizeof(Net) / 4], sizeof(Net)); }
    }

    // ------------------------------------------------------------------ store

    void open_store() {
        size_t budget = (size_t) (envf("HX_RAM_MIB", 8192) * 1048576.0);
        if (mode == EXACT) {
            for (auto & f : ix.files) files.push_back(std::make_unique<File>(f));
            for (auto & l : ix.layers) { size_t n = 0; for (auto & p : l.parts) n += p.rows ? up(p.bytes) + PAGE : 0; slot_bytes = std::max(slot_bytes, n); }
        } else {
            pack = std::make_unique<File>(ix.pack);
            const int from = mode == APRO ? low = std::max(1, std::min(ix.bmax, (int) envf("HX_APRO_LOW", 2))) : 0;
            for (auto & l : ix.layers) for (int j = from; j < ix.bmax; j++) slot_bytes = std::max(slot_bytes, up(ix.plane_bytes(l, j)) + PAGE);
            eps = read_floats(ix.eps, size_t(nl) * ne * ix.bmax);
            for (size_t i = 0; i < size_t(nl) * ne; i++) monotone(&eps[i * ix.bmax], ix.bmax);
            bits = std::max(1.0, std::min<double>(ix.bmax, envf("HX_BITS", 3)));
        }
        if (mode == APRO) load_base(budget);
        const size_t need = mode == EXACT ? 2 : mode == PAGED ? 2 * ix.bmax : 0;
        const size_t all = size_t(nl) * ne * (mode == EXACT ? 1 : mode == PAGED ? ix.bmax : ix.bmax - low);
        const size_t n = slot_bytes ? std::min(all, budget / slot_bytes) : 0;
        // Reserved now, so that a shortage shows here and not in the middle of an answer. Pages are only used once filled.
        for (size_t i = 0; i < n; i++) {
            void * m = try_page_alloc(slot_bytes);
            if (!m) {                                // less than hoped: use what there is, and leave some for the rest
                size_t back = 0;
                while (!slots.empty() && back < (size_t(2) << 30)) { page_free(slots.back()->mem, slot_bytes); slots.pop_back(); back += slot_bytes; }
                LLAMA_LOG_WARN("hx: mode %s: only %zu of %zu MiB of RAM could be reserved\n", env("HX_MODE").c_str(), slots.size() * slot_bytes >> 20, budget >> 20);
                break;
            }
            slots.push_back(std::make_unique<Slot>()); slots.back()->mem = (uint8_t *) m;
        }
        if (slots.size() < need) fail("not enough RAM for the expert cache");
        if (mode == APRO) {
            hi_slots = ix.bmax > low ? int(slots.size() / (ix.bmax - low) / nl) : 0;
            hi_slots = std::min(hi_slots, ne);
            apro_every = std::max(1, (int) envf("HX_APRO_EVERY", 16)); half = envf("HX_APRO_HALF", 256); gain = envf("HX_APRO_GAIN", 0.02);
            mass.assign(nl, std::vector<double>(ne, 0)); high.assign(nl, std::vector<char>(ne, 0)); seen.assign(nl, 0);
        }
        const int nr = std::max(1, (int) envf("HX_IO", 8));
        for (int i = 0; i < nr; i++) readers.emplace_back([this] { reader(); });
    }

    // PagedMoE 6.3: error reductions made non-negative and non-increasing (pool adjacent violators)
    static void monotone(float * e, int b) {
        std::vector<std::pair<double, int>> bl;
        for (int i = 1; i < b; i++) {
            bl.push_back({std::max(0.0f, e[i - 1] - e[i]), 1});
            while (bl.size() > 1 && bl[bl.size() - 2].first < bl.back().first) {
                auto y = bl.back(); bl.pop_back(); auto & x = bl.back();
                x.first = (x.first * x.second + y.first * y.second) / (x.second + y.second); x.second += y.second;
            }
        }
        int i = 1;
        for (auto & x : bl) for (int c = 0; c < x.second; c++, i++) e[i] = e[i - 1] - (float) x.first;
    }

    void load_base(size_t & budget) {
        size_t total = 0;
        for (auto & l : ix.layers) { size_t s = 0; for (int j = 0; j < low; j++) s += up(ix.plane_bytes(l, j)); base_stride.push_back(s); total += s * ne; }
        if (total > budget) fail("APRO-MoE keeps the low bits of every expert in RAM: that is " + std::to_string(total >> 20) + " MiB here");
        budget -= total;
        for (int li = 0; li < nl; li++) base.push_back((uint8_t *) page_alloc(base_stride[li] * ne));
        std::atomic<int> nx{0}; std::vector<std::thread> th; std::string err; std::mutex em;
        for (int t = 0; t < 8; t++) th.emplace_back([&] {
            try {
                uint8_t * tmp = (uint8_t *) page_alloc(up(*std::max_element(base_stride.begin(), base_stride.end())) + 2 * PAGE);
                for (int i; (i = nx++) < nl * ne;) {
                    const int li = i / ne, e = i % ne;
                    memcpy(base[li] + base_stride[li] * e, pack->read(ix.plane_off(li, e, 0), base_stride[li], tmp), base_stride[li]);
                }
            } catch (const std::exception & x) { std::lock_guard<std::mutex> l(em); err = x.what(); }
        });
        for (auto & t : th) t.join();
        if (!err.empty()) throw std::runtime_error(err);
        bytes_read += total;
    }

    void reader() {
        while (true) {
            Slot * s;
            {
                std::unique_lock<std::mutex> l(mu);
                io_cv.wait(l, [&] { return !io.empty() || !io_low.empty(); });
                auto & q = io.empty() ? io_low : io;
                s = q.front(); q.pop_front();
            }
            try {
                const Layer & l = ix.layers[s->li];
                if (mode == EXACT) {
                    uint8_t * at = s->mem;
                    for (int i = 0; i < 3; i++) {
                        const Part & p = l.parts[i];
                        if (!p.rows) continue;
                        s->at[i] = files[p.file]->read(p.off + (uint64_t) p.stride * s->e, p.bytes, at);
                        at += up(p.bytes) + PAGE; bytes_read += p.bytes;
                    }
                } else {
                    s->at[0] = pack->read(ix.plane_off(s->li, s->e, s->j), ix.plane_bytes(l, s->j), s->mem);
                    bytes_read += ix.plane_bytes(l, s->j);
                }
                s->state.store(2, std::memory_order_release);
            } catch (const std::exception & e) {
                std::lock_guard<std::mutex> l(mu);
                io_error = e.what(); failed = true;
            }
            event();
        }
    }

    static uint64_t key(int li, int e, int j) { return (uint64_t(li) << 32) | (uint64_t(e) << 8) | uint64_t(j); }

    // CECAR A.2: eviction score, high = unlikely to be used again soon
    float score(int li, int e) const {
        const float r = last_use[li][e] < 0 ? 0.0f : 1.0f / float(step[li] - last_use[li][e] + 1);
        const float f = float(uses[li][e]) / float(std::max<int64_t>(1, max_use[li]));
        const double c = double(slots.size()) / (mode == PAGED ? bits : 1) / nl / ne;          // share of the layer that fits
        const float w = (float) std::min(0.5, c / ccap * 0.5);
        if (hot.empty()) return (1 - w) * (1 - r) + w * (1 - f);                                // untrained: LRU / LFU blend
        return (1 - w) * net_eval(hot[li], r, f) + w * net_eval(cold[li], r, f);
    }
    std::vector<int64_t> max_use;

    // a slot to load into; mu held. want_kept: may only a protected expert make room for this one?
    Slot * victim(int li, bool background) {
        Slot * best = nullptr; double bs = -1;
        const int quota = std::max<int>(1, int(slots.size()) / nl);
        const bool own = tau && layer_slots[li] >= quota;
        for (auto & up_ : slots) {
            Slot * s = up_.get();
            if (s->state == 0) { if (!own) return s; continue; }
            if (s->pins || s->state != 2) continue;
            const bool prot = kept[s->li][s->e] != 0;
            if (background && prot) continue;
            double v = double(tick - s->tick) + (prot ? 0 : 1e15);
            if (tau) {
                if (own ? s->li != li : layer_slots[s->li] <= quota) v -= 1e18;               // other layers' caches last
                v = v + (score(s->li, s->e) + s->j * 1e-3) * 1e12;                            // deeper planes go first
            }
            if (!best || v > bs) { best = s; bs = v; }
        }
        if (best) { where.erase(key(best->li, best->e, best->j)); layer_slots[best->li]--; best->state = 0; }
        return best;
    }

    // plane j of an expert: resident, being read, or now queued. nullptr: no slot is free yet. mu held
    Slot * acquire(int li, int e, int j, bool background) {
        auto it = where.find(key(li, e, j));
        if (it != where.end()) return it->second;
        Slot * s = victim(li, background);
        if (!s) return nullptr;
        s->li = li; s->e = e; s->j = j; s->tick = ++tick; s->state = 1;
        where[key(li, e, j)] = s; layer_slots[li]++;
        (background ? io_low : io).push_back(s);
        io_cv.notify_one();
        return s;
    }

    int planes(const Job & j) const { return mode == EXACT ? 1 : mode == PAGED ? j.bits : std::max(0, j.bits - low); }
    int plane0() const { return mode == APRO ? low : 0; }

    bool resident(int li, int e, int b) {
        for (int j = 0; j < b; j++) {
            auto it = where.find(key(li, e, j));
            if (it == where.end() || it->second->state != 2) return false;
        }
        return true;
    }

    // ------------------------------------------------------------------ routing (KEEP, CECAR, traces)

    void end_trace(Seq & s) {                    // one KEEP calibration sample: per layer r[K], S[K]
        if (!f_keep || s.pcnt.empty()) return;
        std::vector<float> row(size_t(nl) * 2 * ne);
        double any = 0;
        for (int l = 0; l < nl; l++) for (int e = 0; e < ne; e++) {
            row[(size_t(l) * 2) * ne + e] = (float) s.pcnt[l][e]; row[(size_t(l) * 2 + 1) * ne + e] = (float) s.sal[l][e]; any += s.sal[l][e];
        }
        if (any > 0) fwrite(row.data(), 4, row.size(), f_keep);
        s.pcnt.clear(); s.sal.clear();
    }

    void begin(const llama_ubatch & u) {
        toks.clear(); outs.clear();
        std::map<int, int64_t> first;
        for (uint32_t i = 0; i < u.n_tokens; i++) {
            const int sq = u.seq_id && u.n_seq_id && u.n_seq_id[i] ? u.seq_id[i][0] : 0;
            const int64_t p = u.pos ? (int64_t) u.pos[i] : 0;
            const bool o = u.output ? u.output[i] != 0 : true;
            toks.push_back({sq, p, o});
            if (o) outs.push_back(i);
            auto it = first.find(sq);
            if (it == first.end() || p < it->second) first[sq] = p;
        }
        for (auto & f : first) {                 // positions computed again replace what was recorded for them
            Seq & s = seqs[f.first];
            if (s.cnt.empty()) { s.hist.resize(nl); s.cnt.assign(nl, std::vector<uint32_t>(ne, 0)); s.dirty.assign(nl, 1); s.keep.resize(nl); }
            if (f.second < s.n) {
                if (f.second == 0) end_trace(s);
                for (int l = 0; l < nl && k; l++) {
                    auto & h = s.hist[l]; const size_t from = size_t(f.second) * k;
                    for (size_t i = from; i < h.size(); i++) if (h[i] != 0xFFFF) s.cnt[l][h[i]]--;
                    if (h.size() > from) h.resize(from);
                }
                s.n = f.second;
            }
            if (f_keep && s.pcnt.empty()) { s.pcnt.assign(nl, std::vector<uint32_t>(ne, 0)); s.sal.assign(nl, std::vector<double>(ne, 0)); }
        }
        for (auto & t : toks) seqs[t.seq].n = std::max(seqs[t.seq].n, t.pos + 1);
        if (!outs.empty() && outs.size() == toks.size()) dec_tok += toks.size();
    }

    // rows of the last layer hold only the tokens with an output
    const Tok & tok(int row, int n) const { static const Tok none{0, 0, true};
        if (n == (int) toks.size()) return toks[row];
        return row < (int) outs.size() ? toks[outs[row]] : none; }

    int keep_count() const {
        if (!keep_auto) return std::max(k, std::min(ne, (int) std::lround(keep_share * ne)));
        const double per = mode == PAGED ? bits : 1;                        // leave room for the experts being run
        const double free_ = double(slots.size()) - 2.0 * k * per;
        return std::max(k, std::min(ne, int(free_ / per / nl)));
    }

    void choose_keep(Seq & s, int li) {          // KEEP 4.1 / 4.2: rank by r T, keep the best
        s.dirty[li] = 0;
        uint64_t total = 0;
        for (uint32_t c : s.cnt[li]) total += c;
        if (!total) { s.keep[li].clear(); return; }                         // nothing seen: no restriction
        std::vector<float> r(ne), v(ne, 0);
        for (int e = 0; e < ne; e++) r[e] = float(double(s.cnt[li][e]) / total);
        if (keep_T.empty()) v = r;
        else for (int e = 0; e < ne; e++) if (r[e]) for (int j = 0; j < ne; j++) v[j] += r[e] * keep_T[li][size_t(e) * ne + j];
        std::vector<int> o(ne);
        for (int e = 0; e < ne; e++) o[e] = e;
        const int n = keep_count();
        std::partial_sort(o.begin(), o.begin() + n, o.end(), [&](int a, int b) { return v[a] != v[b] ? v[a] > v[b] : a < b; });
        s.keep[li].assign(ne, 0);
        for (int i = 0; i < n; i++) s.keep[li][o[i]] = 1;
        std::lock_guard<std::mutex> l(mu);
        std::fill(kept[li].begin(), kept[li].end(), 0);
        for (auto & q : seqs) if (!q.second.keep.empty() && !q.second.keep[li].empty()) for (int e = 0; e < ne; e++) kept[li][e] |= q.second.keep[li][e];
        if (mode == EXACT || mode == PAGED) {     // read what is missing now, so that decoding does not have to
            const int b = mode == PAGED ? (int) std::lround(bits) : 1;
            for (int j = 0; j < b; j++) for (int i = 0; i < n; i++) if (!acquire(li, o[i], j, true)) return;
        }
    }

    void route(ggml_tensor * dst, int li) {
        const ggml_tensor * sc = dst->src[0];
        const int n = (int) sc->ne[1], kk = (int) dst->ne[0];
        k = kk;
        if ((int) max_use.size() != nl) max_use.assign(nl, 0);
        skip[li].assign(size_t(n) * kk, 0);
        std::vector<int> o(ne); std::vector<float> z(ne); std::vector<char> cached;
        std::vector<uint16_t> rec(1 + kk);
        for (int t = 0; t < n; t++) {            // the prompt first: it decides what is kept for the outputs
            const Tok & T = tok(t, n);
            const float * s = (const float *) ((const char *) sc->data + t * sc->nb[1]);
            int32_t * id = (int32_t *) ((char *) dst->data + t * dst->nb[1]);
            top(s, o, kk);
            for (int i = 0; i < kk; i++) id[i] = o[i];
            Seq & q = seqs[T.seq];
            if (q.cnt.empty()) continue;
            auto & h = q.hist[li];
            if (h.size() < size_t(T.pos + 1) * kk) h.resize(size_t(T.pos + 1) * kk, 0xFFFF);
            for (int i = 0; i < kk; i++) { h[size_t(T.pos) * kk + i] = (uint16_t) o[i]; q.cnt[li][o[i]]++; }
            if (!T.out) { q.dirty[li] = 1; if (!q.pcnt.empty()) for (int i = 0; i < kk; i++) q.pcnt[li][o[i]]++; }
            if (f_ids) { rec[0] = (uint16_t) li; for (int i = 0; i < kk; i++) rec[1 + i] = (uint16_t) o[i]; fwrite(rec.data(), 2, rec.size(), f_ids); }
        }
        if (keep_share > 0) for (int t = 0; t < n; t++) {
            const Tok & T = tok(t, n);
            if (!T.out) continue;
            Seq & q = seqs[T.seq];
            if (q.cnt.empty()) continue;
            if (q.dirty[li]) choose_keep(q, li);
            if (q.keep[li].empty()) continue;
            const float * s = (const float *) ((const char *) sc->data + t * sc->nb[1]);
            for (int e = 0; e < ne; e++) z[e] = q.keep[li][e] ? s[e] : -1e30f;
            top(z.data(), o, kk);
            int32_t * id = (int32_t *) ((char *) dst->data + t * dst->nb[1]);
            for (int i = 0; i < kk; i++) id[i] = o[i];
        }
        if (tau) for (int t = 0; t < n; t++) {   // CECAR algorithm 1, decoding only
            if (!tok(t, n).out) continue;
            const float * s = (const float *) ((const char *) sc->data + t * sc->nb[1]);
            const int m = margin > 1 ? std::min(margin, ne) : kk;
            std::lock_guard<std::mutex> l(mu);
            cached.assign(ne, 0);
            float smax = 1e-9f; std::vector<float> ev(ne, 0);
            for (int e = 0; e < ne; e++) if ((cached[e] = resident(li, e, 1))) smax = std::max(smax, ev[e] = score(li, e));
            top(s, o, m);
            const float gap = s[o[0]] - s[o[m - 1]];
            for (int e = 0; e < ne; e++) z[e] = s[e] + (cached[e] ? gap * (1 - ev[e] / smax) : 0);
            top(z.data(), o, kk);
            int32_t * id = (int32_t *) ((char *) dst->data + t * dst->nb[1]);
            for (int i = 0; i < kk; i++) { id[i] = o[i]; if (!cached[o[i]] && i >= tau) { skip[li][size_t(t) * kk + i] = 1; skipped++; } }
        }
        if (mode == OFF && li == nl - 1) write_stats(false);
        for (int t = 0; t < n; t++) {            // recency and frequency of what really runs
            const int32_t * id = (const int32_t *) ((const char *) dst->data + t * dst->nb[1]);
            step[li]++;
            for (int i = 0; i < kk; i++) if (!skip[li][size_t(t) * kk + i]) { last_use[li][id[i]] = step[li]; max_use[li] = std::max(max_use[li], ++uses[li][id[i]]); }
        }
    }
    void top(const float * s, std::vector<int> & o, int n) const {
        for (int e = 0; e < ne; e++) o[e] = e;
        std::partial_sort(o.begin(), o.begin() + n, o.end(), [&](int a, int b) { return s[a] != s[b] ? s[a] > s[b] : a < b; });
    }

    void saliency(const ggml_tensor * dst, int li) {
        const ggml_tensor * f = dst->src[0], * ids = dst->src[1];
        const int kk = (int) ids->ne[0], n = (int) ids->ne[1];
        for (int t = 0; t < n; t++) {
            const Tok & T = tok(t, n);
            if (!T.out) continue;
            Seq & q = seqs[T.seq];
            if (q.sal.empty()) continue;
            for (int i = 0; i < kk; i++) {
                const float * x = (const float *) ((const char *) f->data + t * f->nb[2] + i * f->nb[1]);
                q.sal[li][*(const int32_t *) ((const char *) ids->data + t * ids->nb[1] + i * 4)] += std::sqrt((double) dot(x, x, f->ne[0]));
            }
        }
    }

    // ------------------------------------------------------------------ precision

    // PagedMoE 6.3 for one token. In a batch an expert runs once for all its tokens, so its weight is the sum of g^2
    // over them and the budget counts every expert once.
    void allocate_bits(const std::vector<double> & g2, int li) {
        struct G { double v; int i, bit; };
        std::vector<G> all;
        for (size_t x = 0; x < njobs; x++) {
            const float * e = &eps[(size_t(li) * ne + jobs[x]->e) * ix.bmax];
            for (int j = 1; j < ix.bmax; j++) all.push_back({g2[x] * (e[j - 1] - e[j]), (int) x, j});
        }
        std::sort(all.begin(), all.end(), [](const G & x, const G & y) { return x.v != y.v ? x.v > y.v : x.bit != y.bit ? x.bit < y.bit : x.i < y.i; });
        const size_t n = std::min(all.size(), (size_t) std::max(0.0, std::floor((bits - 1) * njobs + 1e-6)));
        for (size_t i = 0; i < n; i++) jobs[all[i].i]->bits++;
    }

    void apro_update() {                         // APRO-MoE 3.3 / 3.4, between two forward passes; mu held
        since = 0;
        if (!hi_slots) return;
        std::vector<std::vector<char>> cand(nl, std::vector<char>(ne, 0));
        double rho = 0;
        for (int li = 0; li < nl; li++) {
            double tot = 1e-30, a = 0, b = 0;
            for (double x : mass[li]) tot += x;
            std::vector<int> o(ne);
            for (int e = 0; e < ne; e++) o[e] = e;
            std::partial_sort(o.begin(), o.begin() + hi_slots, o.end(), [&](int x, int y) { return mass[li][x] != mass[li][y] ? mass[li][x] > mass[li][y] : x < y; });
            for (int i = 0; i < hi_slots; i++) if (mass[li][o[i]] > 0) { cand[li][o[i]] = 1; a += mass[li][o[i]]; }
            for (int e = 0; e < ne; e++) if (high[li][e]) b += mass[li][e];
            rho += (a - b) / tot / nl;
        }
        if (rho < gain) return;
        high = cand;
        for (auto & s : slots) if (s->state == 2 && !s->pins && !high[s->li][s->e]) {
            where.erase(key(s->li, s->e, s->j)); layer_slots[s->li]--; s->state = 0;
        }
        for (int li = 0; li < nl; li++) for (int e = 0; e < ne; e++) if (high[li][e])
            for (int j = low; j < ix.bmax; j++) if (!acquire(li, e, j, true)) return;
    }

    // ------------------------------------------------------------------ running the experts

    void start_jobs(int li) {                    // hand out slots in order; mu held
        while (next_job < njobs) {
            Job & j = *jobs[next_job];
            const int n = planes(j), p0 = plane0();
            if (j.state == 0) {
                while (j.got < n) {
                    Slot * s = acquire(li, j.e, p0 + j.got, false);
                    if (!s) return;              // a running expert has to finish first
                    s->pins++; j.s[j.got++] = s;
                }
                for (int i = n - 1; i >= 0; i--) j.s[i]->tick = ++tick;      // plane 1 stays the longest
                j.state = 1;
            }
            next_job++;
        }
    }

    bool ready(Job & j, int li) {
        int st = j.state.load(std::memory_order_acquire);
        if (st == 2) return true;
        if (st != 1) return false;
        const int n = planes(j);
        for (int i = 0; i < n; i++) if (j.s[i]->state.load(std::memory_order_acquire) != 2) return false;
        std::lock_guard<std::mutex> l(mu);
        if (j.state != 1) return j.state == 2;
        const Layer & L = ix.layers[li];
        if (mode == EXACT) for (int i = 0; i < 3; i++) j.v.part[i] = j.s[0]->at[i];
        else {
            const uint8_t * first = nullptr;
            if (mode == APRO) {
                size_t off = 0;
                for (int p = 0; p < low; p++) { j.v.plane[p] = base[li] + base_stride[li] * j.e + off; off += up(ix.plane_bytes(L, p)); }
                for (int i = 0; i < n; i++) j.v.plane[low + i] = j.s[i]->at[0];
                first = j.v.plane[0];
            } else { for (int i = 0; i < n; i++) j.v.plane[i] = j.s[i]->at[0]; first = j.v.plane[0]; }
            j.v.cb = (const float *) (first + ix.plane_bits(L)); j.v.bits = j.bits;
        }
        j.state.store(2, std::memory_order_release);
        return true;
    }

    void plan(ggml_tensor * dst, int li) {
        const ggml_tensor * ids = dst->src[1], * w = dst->src[2];
        const int kk = (int) ids->ne[0], n = (int) ids->ne[1];
        const Layer & L = ix.layers[li];
        std::vector<int> of(ne, -1); std::vector<double> g2;
        if (skip[li].size() != size_t(n) * kk) skip[li].assign(size_t(n) * kk, 0);
        njobs = 0; next_job = 0;
        std::lock_guard<std::mutex> l(mu);
        if (mode == APRO && li == 0 && since >= apro_every) apro_update();
        const double decay = std::pow(2.0, -1.0 / half);
        for (int t = 0; t < n; t++) {
            const int32_t * id = (const int32_t *) ((const char *) ids->data + t * ids->nb[1]);
            const float * g = (const float *) ((const char *) w->data + size_t(t) * kk * 4);
            const char * sk = &skip[li][size_t(t) * kk];
            if (mode == APRO) {
                double sum = 1e-30;
                for (int i = 0; i < kk; i++) sum += std::fabs(g[i]);
                for (double & x : mass[li]) x *= decay;
                for (int i = 0; i < kk; i++) mass[li][id[i]] += std::fabs(g[i]) / sum;
            }
            for (int i = 0; i < kk; i++) {
                if (sk[i]) continue;
                int & x = of[id[i]];
                if (x < 0) {
                    x = (int) njobs++; g2.push_back(0);
                    if (jobs.size() < njobs) jobs.push_back(std::make_unique<Job>());
                    Job & j = *jobs[x];
                    j.e = id[i]; j.bits = 1; j.got = 0; j.pairs.clear(); j.next1 = j.done1 = j.next2 = j.done2 = 0; j.state = 0; j.v = View();
                    if (mode == APRO) {
                        bool hi = high[li][j.e] != 0;
                        for (int p = low; hi && p < ix.bmax; p++) { auto it = where.find(key(li, j.e, p)); hi = it != where.end() && it->second->state == 2; }
                        j.bits = hi ? ix.bmax : low;                     // still loading: the low bits serve it, no wait
                    }
                }
                Job & j = *jobs[x];
                j.pairs.push_back(t * kk + i); g2[x] += double(g[i]) * g[i];
            }
        }
        if (mode == PAGED) allocate_bits(g2, li);
        if (mode == APRO && li == nl - 1) since += n;
        const bool decode = n == (int) outs.size();
        for (size_t x = 0; x < njobs; x++) {
            Job & j = *jobs[x];
            j.n1 = (int) (L.parts[0].rows + 63) / 64; j.n2 = (int) (L.parts[2].rows + 63) / 64;
            j.h.resize(j.pairs.size() * L.parts[0].rows);
            const bool hit = mode == APRO || resident(li, j.e, planes(j));
            hit ? hits++ : misses++; if (!hit && decode) dec_miss++;
            ran++; bit_sum += mode == EXACT ? 0 : j.bits;
            if (hit) for (int i = planes(j) - 1; i >= 0; i--) {          // pin before anything can be evicted
                Slot * s = where[key(li, j.e, plane0() + i)];
                s->pins++; s->tick = ++tick; j.s[i] = s; j.got = planes(j);
            }
            if (hit) j.state = 1;
        }
        std::stable_sort(jobs.begin(), jobs.begin() + njobs, [](const std::unique_ptr<Job> & a, const std::unique_ptr<Job> & c) { return a->state > c->state; });
        left = (int) njobs;
        start_jobs(li);
    }

    void work(ggml_tensor * dst, int li, int act, float clampv) {
        const Layer & L = ix.layers[li];
        const ggml_tensor * cur = dst->src[0];
        const int kk = (int) dst->ne[1];
        const Part & U = L.parts[0], & G = L.parts[1], & D = L.parts[2];
        auto in = [&](int pair) { return (const float *) ((const char *) cur->data + size_t(pair / kk) * cur->nb[cur->ne[1] == 1 && cur->ne[2] > 1 ? 2 : 1]); };
        auto out = [&](int pair) { return (float *) ((char *) dst->data + size_t(pair / kk) * dst->nb[2] + size_t(pair % kk) * dst->nb[1]); };
        int idle = 0; int64_t t0 = 0;
        while (true) {
            const uint32_t ev = events.load();           // before looking at anything: what happens later must wake us
            if (left.load() <= 0 || failed) break;
            bool did = false;
            for (size_t x = 0; x < njobs && !failed; x++) {
                Job & j = *jobs[x];
                if (j.state.load(std::memory_order_acquire) == 3 || !ready(j, li)) continue;
                for (int c; j.next1 < j.n1 && (c = j.next1++) < j.n1;) {
                    did = true;
                    const int64_t r0 = c * 64, r1 = std::min<int64_t>(r0 + 64, U.rows);
                    const size_t np = j.pairs.size();
                    auto x = [&](size_t p) { return in(j.pairs[p]); };
                    multiply(ix, L, j.v, 0, r0, r1, np, x, [&](size_t p) { return &j.h[p * U.rows + r0]; });
                    if (G.rows) {
                        thread_local std::vector<float> gs; gs.resize(np * 64);
                        multiply(ix, L, j.v, 1, r0, r1, np, x, [&](size_t p) { return &gs[p * 64]; });
                        for (size_t p = 0; p < np; p++) activate(act, clampv, &j.h[p * U.rows + r0], &gs[p * 64], r1 - r0);
                    } else for (size_t p = 0; p < np; p++) activate(act, clampv, &j.h[p * U.rows + r0], nullptr, r1 - r0);
                    if (j.done1.fetch_add(1, std::memory_order_acq_rel) + 1 == j.n1) event();
                }
                if (j.done1.load(std::memory_order_acquire) < j.n1) continue;
                for (int c; j.next2 < j.n2 && (c = j.next2++) < j.n2;) {
                    did = true;
                    multiply(ix, L, j.v, 2, c * 64, std::min<int64_t>(c * 64 + 64, D.rows), j.pairs.size(),
                             [&](size_t p) { return (const float *) &j.h[p * U.rows]; }, [&](size_t p) { return out(j.pairs[p]) + c * 64; });
                    if (j.done2.fetch_add(1, std::memory_order_acq_rel) + 1 == j.n2) {
                        {
                            std::lock_guard<std::mutex> l(mu);
                            for (int i = 0; i < planes(j); i++) j.s[i]->pins--;
                            j.state = 3;
                            start_jobs(li);
                            left.fetch_sub(1, std::memory_order_release);
                        }
                        event();
                    }
                }
            }
            if (did) { idle = 0; continue; }
            if (++idle < 300) { for (int i = 0; i < 20; i++) _mm_pause(); continue; }
            if (!t0) t0 = ggml_time_us();
            {   // a job may be waiting for slots that were being filled in the background; they can be reused now
                std::lock_guard<std::mutex> l(mu);
                const size_t was = next_job;
                start_jobs(li);
                if (next_job != was) { idle = 0; continue; }
            }
            std::unique_lock<std::mutex> l(done_mu);
            sleepers++;
            done_cv.wait(l, [&] { return events.load() != ev; });
            sleepers--;
        }
        if (t0) wait_us += ggml_time_us() - t0;
    }
    std::atomic<int64_t> wait_us{0};

    void run(ggml_tensor * dst, int ith, int nth, int li, int act, float clampv) {
        const int64_t t0 = ith ? 0 : ggml_time_us();
        if (ith == 0) {
            memset(dst->data, 0, ggml_nbytes(dst));
            plan(dst, li);
            phase.store(1, std::memory_order_release);
        } else while (phase.load(std::memory_order_acquire) == 0) _mm_pause();
        work(dst, li, act, clampv);
        // ggml only starts the next op when every thread is out of this one, so the last one out resets
        if (finished.fetch_add(1, std::memory_order_acq_rel) + 1 == nth) { finished = 0; phase.store(0, std::memory_order_release); }
        if (ith == 0) {
            t_op += (ggml_time_us() - t0) / 1e6; t_wait = wait_us / 1e6 / nth;
            if (failed) {
                LLAMA_LOG_ERROR("hx: %s\n", io_error.c_str());
                GGML_ABORT("hx: reading an expert failed");              // wrong weights must never look like an answer
            }
            if (li == nl - 1) write_stats(false);
        }
    }

    void write_stats(bool now) {
        static const std::string path = env("HX_STATS");
        if (path.empty() || (!now && ggml_time_us() - last_stats < 1000000)) return;
        last_stats = ggml_time_us();
        if (FILE * f = open_file(path, "w")) {
            fprintf(f, "{\"hits\": %llu, \"misses\": %llu, \"skipped\": %llu, \"gib_read\": %.4f, \"wait_s\": %.3f, \"experts_s\": %.3f, "
                       "\"avg_bits\": %.3f, \"keep\": %d, \"slots\": %zu, \"high\": %d, \"decode_tokens\": %llu, \"decode_misses\": %llu}\n",
                    (unsigned long long) hits, (unsigned long long) misses, (unsigned long long) skipped, bytes_read / 1073741824.0, t_wait, t_op,
                    ran ? double(bit_sum) / ran : 0.0, keep_share > 0 && k ? keep_count() : 0, slots.size(), hi_slots,
                    (unsigned long long) dec_tok, (unsigned long long) dec_miss);
            fclose(f);
        }
    }
};

struct OpArg { int li, act; float clampv; };
OpArg g_arg[1024];

Engine * engine() {
    static Engine * e = nullptr;                // never freed: its reader threads must not be joined while the DLL unloads
    static bool tried = false;
    if (!tried) { const std::string p = env("HX_INDEX"); if (!p.empty()) e = new Engine(p); tried = true; }
    return e;
}

void op_route(ggml_tensor * dst, int ith, int, void * u) { if (ith == 0) engine()->route(dst, ((OpArg *) u)->li); }
void op_trace(ggml_tensor * dst, int ith, int, void * u) { if (ith == 0) { engine()->saliency(dst, ((OpArg *) u)->li); *(float *) dst->data = 0; } }
void op_experts(ggml_tensor * dst, int ith, int nth, void * u) { auto * a = (OpArg *) u; engine()->run(dst, ith, nth, a->li, a->act, a->clampv); }

} // namespace

bool hx_layer(int il, int64_t n_expert, int64_t n_embd) {
    Engine * e = engine();
    if (!e || !e->ix.by_il.count(il)) return false;
    return n_expert == e->ne && n_embd == e->ix.n_embd;
}
bool hx_routes() { Engine * e = engine(); return e && (e->keep_share > 0 || e->tau || e->f_ids); }
bool hx_stores() { Engine * e = engine(); return e && e->mode != OFF; }
bool hx_traces() { Engine * e = engine(); return e && e->f_keep; }
int  hx_n_used(int n_expert_used, int n_expert, int real) { return n_expert_used == n_expert ? real : n_expert_used; }

ggml_tensor * hx_route(ggml_context * ctx, ggml_tensor * scores, int k, int il) {
    Engine * e = engine(); const int li = e->ix.by_il[il];
    g_arg[li].li = li;
    ggml_tensor * a[] = { scores };
    return ggml_custom_4d(ctx, GGML_TYPE_I32, k, scores->ne[1], 1, 1, a, 1, op_route, 1, &g_arg[li]);
}

ggml_tensor * hx_experts(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * weights,
                         int act, float clampv, bool has_gate, int64_t n_embd, int il) {
    Engine * e = engine(); const int li = e->ix.by_il[il];
    const Layer & L = e->ix.layers[li];
    if (act < 0 || has_gate != (L.parts[1].rows > 0) || L.parts[2].rows != n_embd) fail("this model's experts are of a kind hx does not run");
    g_arg[li] = { li, act, clampv };
    ggml_tensor * a[] = { cur, ids, weights };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, n_embd, ids->ne[0], ids->ne[1], 1, a, 3, op_experts, GGML_N_TASKS_MAX, &g_arg[li]);
}

ggml_tensor * hx_trace(ggml_context * ctx, ggml_tensor * weighted, ggml_tensor * ids, int il) {
    Engine * e = engine(); const int li = e->ix.by_il[il];
    g_arg[li].li = li;
    ggml_tensor * a[] = { weighted, ids };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1, a, 2, op_trace, 1, &g_arg[li]);
}

void hx_begin(const llama_ubatch & u) { if (Engine * e = engine()) e->begin(u); }
void hx_end() { if (Engine * e = engine()) e->flush(); }
