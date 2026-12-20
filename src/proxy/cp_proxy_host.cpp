// `proxy` backend: CPPminer keeps the pool, remote workers scan (docs/proxy-protocol.md).
//
// Each attempt is one random row of signal A (8-byte seed for pearl_fill_random_a_row, the rest of
// A zero) and zero B^T, as the CPU / NPU zero-B backends mine. The host computes the attempt's
// commitment and noise seeds, keeps the seed, and hands out tile ranges. By default a worker gets a
// whole attempt of its own, so workers never wait on each other; --proxy-chunk or a worker's
// max_units split attempts into ranges. cp_proxy_host_mine_attempt returns to the miner loop when a
// hit arrives (it writes that attempt's signal row into h_A_sig for the proof) or when an attempt's
// worth of tiles has been confirmed.
//
// Shapes: a worker may ask for its own attempt size (m, n) in hello; otherwise it gets the host's
// --m x --n. The host keeps one signal / commitment state per shape (A's hash depends on m, the zero
// B^T's noise seed on n), so workers of different sizes mine the same pool job side by side, and a
// hit is proven at the shape of the attempt it came from.
//
// Events: a new pool job (begin_job, or cp_job_should_cancel while waiting) and the end of a job
// (end_job: fee switch, reconnect, stop) cancel every live assignment at once, so no worker keeps
// scanning work that can no longer be submitted. Every 10 s the host prints each worker's rate.
#include "cp_proxy.h"

#include "cp_config.h"
#include "cp_fee.h"
#include "cp_job_ctrl.h"
#include "cp_noise.h"
#include "cp_platform.h"
#include "cp_util.h"
#include "cp_state.h"
#include "cp_proxy_wire.hpp"

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#ifndef _WIN32
#include <netinet/tcp.h>
#include <sys/socket.h>
#endif

using namespace cp_proxy;

namespace {

constexpr int kTile = 16;
constexpr int kShapeAlign = 128;      // CPU / proxy Pearl INT8 alignment (cp_backend_setup)
constexpr int kDefaultMaxM = 16384;   // default --proxy-max-m floor: 64 MiB of signal A

// Per-shape signal state for the current job. sparse1: A is all zero except the current attempt's
// row, B^T zero. const64: A is 64 in its m scanned rows plus the current attempt's dummy row m, B^T
// is 64.
struct Shape {
    int m = 0, n = 0;
    bool c64 = false;
    uint32_t units = 0;            // (m/16) * (n/16)
    uint8_t b_noise[32]{};         // this job, this n, this B^T
    std::vector<int8_t> sig;       // signal A for the commitment: m x K, or (m + 1) x K for const64
    int sig_row = -1;
    std::vector<int8_t> bt64;      // const64: n x K of 64 (commitment and every proof of this shape)
    PearlMatrixHash* hash = nullptr;
};

struct Attempt {
    uint64_t id = 0;
    Shape* shape = nullptr;
    std::string id_hex;
    uint8_t seed[8]{};
    int row = -1;
    uint8_t a_noise[32]{};
    std::deque<std::pair<uint32_t, uint32_t>> pending; // [first, count) ranges not yet assigned
    int outstanding = 0;                                // live assignments
};

struct Work {
    std::string id;
    uint64_t job = 0;
    std::shared_ptr<Attempt> attempt;
    uint32_t first = 0, count = 0;
    bool cancelled = false;
    double sent_at = 0.0;
};

struct Conn {
    uint64_t id = 0;
    cp_sock_t sock = CP_INVALID_SOCK;
    std::string peer;
    std::string agent;
    bool welcomed = false;
    bool closed = false;
    bool disabled = false;      // stopped assigning (repeated failures / unsupported at 1 unit)
    uint32_t max_units = 0;     // 0 = no limit
    int m = 0, n = 0;           // attempt shape for this worker (set at hello)
    bool c64 = false;           // profile chosen at hello: const64 (else sparse1)
    int failures = 0;
    std::unique_ptr<Work> work; // the one live assignment
    uint64_t tiles_done = 0;
    uint64_t hits = 0;
    double t_welcome = 0.0;
    std::deque<std::pair<double, uint64_t>> samples; // (time, tiles_done) at each confirmation
    std::mutex send_mu;
};

struct Hit {
    uint64_t job;
    std::shared_ptr<Attempt> attempt;
    uint32_t unit;
    std::string from;
};

std::mutex g_mu;
std::condition_variable g_cv;

std::string g_listen_addr = "0.0.0.0";
int g_listen_port = CP_PROXY_DEFAULT_PORT;
uint32_t g_chunk = 0;
int g_max_m = 0;          // --proxy-max-m (0 = default)
int g_hit_m = 0, g_hit_n = 0;
const int8_t* g_hit_bt = nullptr; // const64 hit: its shape's all-64 B^T
cp_sock_t g_listen = CP_INVALID_SOCK;
std::atomic<bool> g_running{false};
bool g_ready = false;
std::string g_session; // 16 hex: random per process, prefixes every id

uint64_t g_next_id = 1;
std::map<uint64_t, std::shared_ptr<Conn>> g_conns;

// Job context (begin_job + the first mine_attempt's target arm it).
struct Job {
    uint8_t key[32]{};
    int m = 0, n = 0;
    uint32_t cert = 0;
    bool have_key = false;
    bool armed = false;
    uint64_t id = 0;
    std::string id_hex;
    uint32_t pool_tgt[8]{};
    std::string bound_be;
} g_job;

// (m, n, const64). Never erased before shutdown: proofs in flight read a shape's bt64.
std::map<std::tuple<int, int, bool>, std::unique_ptr<Shape>> g_shapes;
std::deque<std::shared_ptr<Attempt>> g_attempts; // attempts with pending ranges or live work
std::deque<Hit> g_hits;
std::set<std::tuple<uint64_t, uint64_t, uint32_t>> g_seen; // (job, attempt, unit)
uint64_t g_tiles_confirmed = 0;                            // current job, since last return
double g_last_waiting_log = 0.0;

// Signal buffer the miner proves from: which row we last wrote there.
const int8_t* g_out_ptr = nullptr;
int g_out_row = -1;

std::string make_id() {
    char b[17];
    snprintf(b, sizeof(b), "%016llx", (unsigned long long)g_next_id++);
    return g_session + b;
}

void log_line(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    printf("[proxy] ");
    vprintf(fmt, ap);
    printf("\n");
    fflush(stdout);
    va_end(ap);
}

bool send_to(Conn& c, const std::string& json) {
    std::lock_guard<std::mutex> lk(c.send_mu);
    if(c.sock == CP_INVALID_SOCK) return false;
    return send_line(c.sock, json);
}

int max_m() { return g_max_m > 0 ? g_max_m : (std::max)(g_m_active, kDefaultMaxM); }

// const64 dummy row: K values in [-64, 63] from the attempt seed (pearl_fill_random_a_row on a
// one-row matrix, so the values do not depend on m).
int fill_dummy_row(const uint8_t seed[8], int8_t* row) {
    int r = -1;
    return pearl_fill_random_a_row(seed, 8, 1, K_DIM, row, &r);
}

// Requires g_mu. Reset a shape for the current job key: initial signal A (zero, or 64 with a zero
// dummy row), new B^T noise seed.
void reset_shape_locked(Shape& s) {
    if(s.c64) {
        s.sig.assign((size_t)(s.m + 1) * K_DIM, 64);
        memset(s.sig.data() + (size_t)s.m * K_DIM, 0, K_DIM);
        if(s.bt64.empty()) s.bt64.assign((size_t)s.n * K_DIM, 64);
    } else {
        s.sig.assign((size_t)s.m * K_DIM, 0);
    }
    s.sig_row = -1;
    if(s.hash) pearl_matrix_hash_invalidate(s.hash);
    pearl_b_noise_seed_from_bt(g_job.key, s.c64 ? s.bt64.data() : NULL, s.n, K_DIM,
                               g_job.cert >= 3 ? 1 : 0, s.b_noise);
}

// Requires g_mu and a job key. The state for one worker shape and profile, created on first use.
Shape& shape_locked(int m, int n, bool c64) {
    auto& p = g_shapes[std::make_tuple(m, n, c64)];
    if(!p) {
        p.reset(new Shape());
        p->m = m;
        p->n = n;
        p->c64 = c64;
        p->units = (uint32_t)((uint64_t)(m / kTile) * (uint64_t)(n / kTile));
        reset_shape_locked(*p);
    }
    return *p;
}

// Requires g_mu. A fresh attempt: zero the previous row, write a new one, rehash the touched chunks.
// const64 overwrites its dummy row m instead.
std::shared_ptr<Attempt> new_attempt_locked(Shape& s) {
    const int m = s.m;
    const int rows = s.c64 ? m + 1 : m; // rows of the committed A
    const size_t sz = (size_t)rows * K_DIM;
    if(!s.hash) s.hash = pearl_matrix_hash_create();
    auto a = std::make_shared<Attempt>();
    a->shape = &s;
    a->id = g_next_id;
    a->id_hex = make_id();
    if(cp_random_bytes(a->seed, sizeof(a->seed)) != 0) return nullptr;

    std::vector<uint64_t> dirty;
    auto mark_row = [&](int row) {
        const uint64_t base = (uint64_t)row * K_DIM;
        for(uint64_t off = 0; off < (uint64_t)K_DIM; off += 1024) dirty.push_back(base + off);
        dirty.push_back(base + K_DIM - 1);
    };
    int row = -1;
    if(s.c64) {
        if(fill_dummy_row(a->seed, s.sig.data() + (size_t)m * K_DIM) != 0) return nullptr;
        row = m;
    } else {
        if(s.sig_row >= 0) {
            memset(s.sig.data() + (size_t)s.sig_row * K_DIM, 0, K_DIM);
            mark_row(s.sig_row);
        }
        if(pearl_fill_random_a_row(a->seed, (int)sizeof(a->seed), m, K_DIM, s.sig.data(), &row) != 0)
            return nullptr;
    }
    a->row = row;
    s.sig_row = row;
    mark_row(row);
    uint8_t hash_a[32];
    size_t rehashed = 0;
    if(!s.hash || pearl_matrix_hash_digest(s.hash, s.sig.data(), sz, g_job.key, dirty.data(),
                                           dirty.size(), hash_a, &rehashed) != 0) {
        if(s.hash) pearl_matrix_hash_invalidate(s.hash);
        pearl_keyed_digest_int8(s.sig.data(), sz, g_job.key, hash_a);
    }
    pearl_a_noise_seed_from_hash(s.b_noise, hash_a, (uint32_t)rows, g_job.cert >= 3 ? 1 : 0,
                                 a->a_noise);
    a->pending.emplace_back(0u, s.units);
    return a;
}

std::string work_frame(const Work& w) {
    const Attempt& a = *w.attempt;
    const Shape& sh = *a.shape;
    std::string s = "{\"type\":\"work\"," + jstr("job", g_job.id_hex) + "," + jstr("attempt", a.id_hex) +
                    "," + jstr("work", w.id) + "," + jnum("first", w.first) + "," +
                    jnum("count", w.count) + ",\"params\":{" + jnum("m", (uint64_t)sh.m) + "," +
                    jnum("n", (uint64_t)sh.n) + "," + jnum("cert", g_job.cert) + "," +
                    // const64 workers scan a constant signal: the seed only feeds the host's dummy row
                    (sh.c64 ? std::string() : jstr("signal_seed", bytes_to_hex(a.seed, 8)) + ",") +
                    jstr("a_noise", bytes_to_hex(a.a_noise, 32)) + "," +
                    jstr("b_noise", bytes_to_hex(sh.b_noise, 32)) + "," +
                    jstr("bound_be", g_job.bound_be) + "}}";
    return s;
}

// Requires g_mu. Give every idle, welcomed connection something to do.
void dispatch_locked() {
    if(!g_job.armed) return;
    for(auto& kv : g_conns) {
        Conn& c = *kv.second;
        if(!c.welcomed || c.closed || c.disabled || c.work) continue;
        // Oldest attempt of this worker's shape with unassigned tiles first, so attempts finish in
        // order.
        Shape& sh = shape_locked(c.m, c.n, c.c64);
        std::shared_ptr<Attempt> a;
        for(auto& cand : g_attempts)
            if(cand->shape == &sh && !cand->pending.empty()) { a = cand; break; }
        if(!a) {
            a = new_attempt_locked(sh);
            if(!a) { log_line("attempt preparation failed"); return; }
            g_attempts.push_back(a);
        }
        auto& r = a->pending.front();
        uint32_t take = r.second;
        if(c.max_units && take > c.max_units) take = c.max_units;
        if(g_chunk && take > g_chunk) take = g_chunk;
        auto w = std::make_unique<Work>();
        w->id = make_id();
        w->job = g_job.id;
        w->attempt = a;
        w->first = r.first;
        w->count = take;
        w->sent_at = cp_now_sec();
        r.first += take;
        r.second -= take;
        if(r.second == 0) a->pending.pop_front();
        a->outstanding++;
        const std::string frame = work_frame(*w);
        c.work = std::move(w);
        if(!send_to(c, frame)) c.closed = true; // the reader thread cleans up
    }
}

// Requires g_mu. Assignment over: release its attempt, give back the unconfirmed part.
void retire_work_locked(Conn& c, uint32_t prefix, bool requeue) {
    if(!c.work) return;
    Work& w = *c.work;
    Attempt& a = *w.attempt;
    a.outstanding--;
    if(w.job == g_job.id && g_job.armed) {
        g_tiles_confirmed += prefix;
        c.tiles_done += prefix;
        if(prefix) c.samples.emplace_back(cp_now_sec(), c.tiles_done);
        if(requeue && prefix < w.count) a.pending.emplace_front(w.first + prefix, w.count - prefix);
    }
    c.work.reset();
    // Drop finished attempts (and every attempt of an old job once its work is gone).
    while(!g_attempts.empty()) {
        auto& f = g_attempts.front();
        if(f->outstanding == 0 && (f->pending.empty() || !g_job.armed)) g_attempts.pop_front();
        else break;
    }
}

// Requires g_mu. Job over or replaced: cancel everything in flight, forget attempts and hits.
void disarm_locked(const char* why) {
    const bool was_armed = g_job.armed;
    g_job.armed = false;
    int n_cancel = 0;
    for(auto& kv : g_conns) {
        Conn& c = *kv.second;
        if(c.work && !c.work->cancelled) {
            c.work->cancelled = true;
            const std::string f = "{\"type\":\"cancel\"," + jstr("work", c.work->id) + "}";
            send_to(c, f);
            n_cancel++;
        }
    }
    if(was_armed && why)
        log_line("%s: cancelled %d live assignment%s", why, n_cancel, n_cancel == 1 ? "" : "s");
    for(auto& a : g_attempts) a->pending.clear();
    g_hits.clear();
    g_seen.clear();
    g_tiles_confirmed = 0;
}

void protocol_error(Conn& c, const char* code, const char* detail) {
    send_to(c, error_frame(code, detail));
    log_line("worker %s: %s (%s); closing", c.peer.c_str(), code, detail);
}

// Requires g_mu. Tiles/s over the last `window` seconds (or since the worker connected).
double conn_rate_locked(Conn& c, double now, double window) {
    // Keep at most one sample older than the window: it is the baseline.
    while(c.samples.size() > 1 && c.samples[1].first <= now - window) c.samples.pop_front();
    double t_base = c.t_welcome;
    uint64_t base = 0;
    if(!c.samples.empty() && c.samples.front().first <= now - window) {
        t_base = c.samples.front().first;
        base = c.samples.front().second;
    }
    const double dt = now - t_base;
    return dt < 1e-3 ? 0.0 : (double)(c.tiles_done - base) / dt;
}

void stats_thread() {
    const double window = 30.0;
    const double mac_per_tile = (double)kTile * kTile * K_DIM;
    double next = cp_now_sec() + 10.0;
    while(g_running.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        const double now = cp_now_sec();
        if(now < next) continue;
        next = now + 10.0;
        std::lock_guard<std::mutex> lk(g_mu);
        std::vector<std::string> rows;
        double total = 0.0;
        for(auto& kv : g_conns) {
            Conn& c = *kv.second;
            if(!c.welcomed || c.closed) continue;
            const double r = conn_rate_locked(c, now, window) * mac_per_tile;
            total += r;
            char rate[32];
            cp_pp_fmt_mac_rate(r, rate, sizeof(rate));
            const char* st = c.disabled ? "disabled" : c.work ? "scanning" : "idle";
            char shape[32];
            snprintf(shape, sizeof(shape), "%dx%d%s", c.m, c.n, c.c64 ? " c64" : "");
            char b[256];
            snprintf(b, sizeof(b), "  %-21s %-20s %-15s %12s  tiles=%llu hits=%llu %s", c.peer.c_str(),
                     c.agent.empty() ? "-" : c.agent.substr(0, 20).c_str(), shape, rate,
                     (unsigned long long)c.tiles_done, (unsigned long long)c.hits, st);
            rows.push_back(b);
        }
        if(rows.empty()) continue;
        char tr[32];
        cp_pp_fmt_mac_rate(total, tr, sizeof(tr));
        const char* job = !g_job.armed ? "no job" : cp_fee_session_is_dev() ? "dev fee job" : "user job";
        log_line("%zu worker%s, %s total (%.0f s window), %s", rows.size(), rows.size() == 1 ? "" : "s",
                 tr, window, job);
        for(auto& r : rows) printf("[proxy] %s\n", r.c_str());
        fflush(stdout);
    }
}

// One frame from a worker. Returns false to close the connection.
bool handle_frame(Conn& c, const std::string& line) {
    JValue v;
    if(!parse_json(line, v)) { protocol_error(c, "bad_frame", "malformed JSON"); return false; }
    const JValue* t = v.get("type");
    if(!t || t->kind != JValue::Str) { protocol_error(c, "bad_frame", "missing type"); return false; }
    const std::string& type = t->s;

    std::unique_lock<std::mutex> lk(g_mu);
    if(type == "hello") {
        if(c.welcomed) { lk.unlock(); protocol_error(c, "bad_state", "second hello"); return false; }
        const JValue* vers = v.get("versions");
        const JValue* profs = v.get("profiles");
        if(!vers || vers->kind != JValue::Arr || !profs || profs->kind != JValue::Arr) {
            lk.unlock();
            protocol_error(c, "bad_frame", "hello needs versions and profiles");
            return false;
        }
        bool v1 = false, prof = false;
        for(auto& x : vers->arr) if(x.is_u32() && x.u == 1) v1 = true;
        // The worker's first listed profile that this host accepts (--proxy-profile).
        const int accept = cp_proxy_profiles();
        for(auto& x : profs->arr) {
            if(x.kind != JValue::Str) continue;
            if((accept & CP_PROXY_PROF_SPARSE1) && x.s == CP_PROXY_PROFILE_INT8) { prof = true; c.c64 = false; break; }
            if((accept & CP_PROXY_PROF_CONST64) && x.s == CP_PROXY_PROFILE_C64) { prof = true; c.c64 = true; break; }
        }
        if(!v1 || !prof) {
            const std::string offer = std::string("host speaks v1 / ") +
                                      ((accept & CP_PROXY_PROF_CONST64) ? CP_PROXY_PROFILE_C64 : "") +
                                      (accept == (CP_PROXY_PROF_SPARSE1 | CP_PROXY_PROF_CONST64) ? ", " : "") +
                                      ((accept & CP_PROXY_PROF_SPARSE1) ? CP_PROXY_PROFILE_INT8 : "");
            lk.unlock();
            protocol_error(c, "no_match", offer.c_str());
            return false;
        }
        if(const JValue* mu = v.get("max_units")) {
            if(!mu->is_u32() || mu->u == 0) { lk.unlock(); protocol_error(c, "bad_frame", "max_units"); return false; }
            c.max_units = (uint32_t)mu->u;
        }
        if(const JValue* ag = v.get("agent"))
            if(ag->kind == JValue::Str) c.agent = ag->s.substr(0, 64);
        // Optional attempt shape: both m and n, or neither (host default --m x --n).
        const JValue* jm = v.get("m");
        const JValue* jn = v.get("n");
        c.m = g_m_active;
        c.n = g_n_active;
        if(jm || jn) {
            char why[160];
            why[0] = 0;
            if(!jm || !jn || !jm->is_u32() || !jn->is_u32() || jm->u == 0 || jn->u == 0) {
                snprintf(why, sizeof(why), "m and n must both be positive integers");
            } else if(jm->u % kShapeAlign || jn->u % kShapeAlign) {
                snprintf(why, sizeof(why), "m and n must be multiples of %d", kShapeAlign);
            } else if(jm->u > (uint64_t)max_m()) {
                snprintf(why, sizeof(why), "m=%llu over this host's limit %d (--proxy-max-m)",
                         (unsigned long long)jm->u, max_m());
            } else if(jn->u > (uint64_t)CP_MATRIX_DIM_MAX ||
                      (long long)jm->u * (long long)jn->u > CP_MATRIX_AREA_MAX) {
                snprintf(why, sizeof(why), "%llux%llu is over the miner's matrix limits",
                         (unsigned long long)jm->u, (unsigned long long)jn->u);
            }
            if(why[0]) {
                lk.unlock();
                protocol_error(c, "bad_shape", why);
                return false;
            }
            c.m = (int)jm->u;
            c.n = (int)jn->u;
        }
        c.welcomed = true;
        c.t_welcome = cp_now_sec();
        const char* profile = c.c64 ? CP_PROXY_PROFILE_C64 : CP_PROXY_PROFILE_INT8;
        send_to(c, std::string("{\"type\":\"welcome\",\"version\":1,") + jstr("profile", profile) +
                       "," + jnum("m", (uint64_t)c.m) + "," + jnum("n", (uint64_t)c.n) + "}");
        log_line("worker %s connected%s%s%s (%dx%d%s, %s, max_units=%u)", c.peer.c_str(),
                 c.agent.empty() ? "" : " [", c.agent.c_str(), c.agent.empty() ? "" : "]", c.m, c.n,
                 jm ? " asked" : " host default", c.c64 ? "const64" : "sparse1", c.max_units);
        dispatch_locked();
        g_cv.notify_all();
        return true;
    }
    if(!c.welcomed) { lk.unlock(); protocol_error(c, "bad_state", "hello first"); return false; }
    if(type == "hit") {
        const JValue* wid = v.get("work");
        const JValue* unit = v.get("unit");
        if(!is_id(wid) || !unit || !unit->is_u32()) { lk.unlock(); protocol_error(c, "bad_frame", "hit fields"); return false; }
        if(!c.work || c.work->id != wid->s) return true; // retired work: drop
        Work& w = *c.work;
        const uint32_t u = (uint32_t)unit->u;
        if((uint64_t)u < w.first || (uint64_t)u >= (uint64_t)w.first + w.count) {
            lk.unlock();
            protocol_error(c, "bad_frame", "hit outside the assignment");
            return false;
        }
        if(w.job != g_job.id || !g_job.armed) return true; // obsolete job
        if(!g_seen.emplace(w.job, w.attempt->id, u).second) return true; // duplicate
        c.hits++;
        g_hits.push_back(Hit{w.job, w.attempt, u, c.peer});
        g_cv.notify_all();
        return true;
    }
    if(type == "done") {
        const JValue* wid = v.get("work");
        const JValue* st = v.get("status");
        const JValue* pre = v.get("prefix");
        if(!is_id(wid) || !st || st->kind != JValue::Str || !pre || !pre->is_u32()) {
            lk.unlock();
            protocol_error(c, "bad_frame", "done fields");
            return false;
        }
        if(!c.work || c.work->id != wid->s) return true; // already retired
        const uint32_t prefix = (uint32_t)pre->u;
        if(prefix > c.work->count) { lk.unlock(); protocol_error(c, "bad_frame", "prefix > count"); return false; }
        const std::string& s = st->s;
        if(s == "complete") {
            if(prefix != c.work->count) { lk.unlock(); protocol_error(c, "bad_frame", "complete with short prefix"); return false; }
            c.failures = 0;
            retire_work_locked(c, prefix, false);
        } else if(s == "cancelled") {
            retire_work_locked(c, prefix, true);
        } else if(s == "unsupported") {
            const uint32_t count = c.work->count;
            retire_work_locked(c, prefix, true);
            if(count <= 1) {
                c.disabled = true;
                log_line("worker %s cannot scan even one tile of %dx%d; not using it", c.peer.c_str(),
                         c.m, c.n);
            } else {
                c.max_units = std::max<uint32_t>(1, count / 2);
                log_line("worker %s: %u tiles unsupported, retrying with %u", c.peer.c_str(), count,
                         c.max_units);
            }
        } else if(s == "failed") {
            retire_work_locked(c, prefix, true);
            if(++c.failures >= 3) {
                c.disabled = true;
                log_line("worker %s failed 3 assignments in a row; not using it", c.peer.c_str());
            }
            const JValue* d = v.get("detail");
            log_line("worker %s: assignment failed%s%s", c.peer.c_str(), d && d->kind == JValue::Str ? ": " : "",
                     d && d->kind == JValue::Str ? d->s.c_str() : "");
        } else {
            lk.unlock();
            protocol_error(c, "bad_frame", "unknown status");
            return false;
        }
        dispatch_locked();
        g_cv.notify_all();
        return true;
    }
    if(type == "error") {
        const JValue* code = v.get("code");
        log_line("worker %s sent error %s", c.peer.c_str(),
                 code && code->kind == JValue::Str ? code->s.c_str() : "?");
        return false;
    }
    lk.unlock();
    protocol_error(c, "bad_frame", "unknown message type");
    return false;
}

void conn_thread(std::shared_ptr<Conn> c) {
    LineReader rd;
    std::string line;
    bool ok = true;
    while(ok && g_running.load()) {
        int r;
        while((r = rd.next(line)) == 1) {
            if(!handle_frame(*c, line)) { ok = false; break; }
        }
        if(!ok) break;
        if(r < 0) { protocol_error(*c, "bad_frame", "line over 16 KiB"); break; }
        if(rd.fill(c->sock) <= 0) break;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    c->closed = true;
    if(c->work) retire_work_locked(*c, 0, true); // unconfirmed range goes back to the queue
    {
        std::lock_guard<std::mutex> sl(c->send_mu);
        if(c->sock != CP_INVALID_SOCK) CP_SOCK_CLOSE(c->sock);
        c->sock = CP_INVALID_SOCK;
    }
    if(c->welcomed)
        log_line("worker %s disconnected (%llu tiles, %llu hits)", c->peer.c_str(),
                 (unsigned long long)c->tiles_done, (unsigned long long)c->hits);
    g_conns.erase(c->id);
    dispatch_locked();
    g_cv.notify_all();
}

void accept_thread(cp_sock_t ls) {
    while(g_running.load()) {
        sockaddr_storage sa;
        socklen_t len = sizeof(sa);
        cp_sock_t s = accept(ls, (sockaddr*)&sa, &len);
        if(s == CP_INVALID_SOCK) {
            if(!g_running.load()) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            continue;
        }
        int one = 1;
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof(one));
        char host[INET6_ADDRSTRLEN] = "?";
        int port = 0;
        if(sa.ss_family == AF_INET) {
            auto* in = (sockaddr_in*)&sa;
            inet_ntop(AF_INET, &in->sin_addr, host, sizeof(host));
            port = ntohs(in->sin_port);
        }
        auto c = std::make_shared<Conn>();
        c->sock = s;
        c->peer = std::string(host) + ":" + std::to_string(port);
        {
            std::lock_guard<std::mutex> lk(g_mu);
            c->id = g_next_id++;
            g_conns[c->id] = c;
        }
        std::thread(conn_thread, c).detach();
    }
}

} // namespace

extern "C" int cp_proxy_parse_endpoint(const char* spec, char* host, size_t host_len, int* port,
                                       int default_port) {
    return parse_endpoint(spec, host, host_len, port, default_port);
}

extern "C" int cp_proxy_be_hex_to_le_words(const char* hex, uint32_t out[8]) {
    return be_hex_to_le_words(hex, out);
}

extern "C" int cp_proxy_host_set_listen(const char* spec) {
    char host[128];
    int port = 0;
    if(cp_proxy_parse_endpoint(spec, host, sizeof(host), &port, CP_PROXY_DEFAULT_PORT) != 0) return -1;
    g_listen_addr = host[0] ? host : "0.0.0.0";
    g_listen_port = port;
    return 0;
}

extern "C" void cp_proxy_host_set_chunk(uint32_t tiles) { g_chunk = tiles; }

extern "C" void cp_proxy_host_set_max_m(int m) { g_max_m = m; }

// + 1: a const64 attempt's proof covers its dummy row past the m scanned rows.
extern "C" int cp_proxy_host_signal_rows(int m) { return (std::max)(m, max_m()) + 1; }

extern "C" void cp_proxy_host_last_hit_shape(int* m, int* n) {
    std::lock_guard<std::mutex> lk(g_mu);
    if(g_hit_m > 0 && m) *m = g_hit_m;
    if(g_hit_n > 0 && n) *n = g_hit_n;
}

extern "C" const int8_t* cp_proxy_host_last_hit_bt(void) {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_hit_bt;
}

static int g_profiles = CP_PROXY_PROF_SPARSE1 | CP_PROXY_PROF_CONST64;

extern "C" int cp_proxy_set_profiles(const char* spec) {
    if(!spec) return -1;
    if(!strcmp(spec, "any")) g_profiles = CP_PROXY_PROF_SPARSE1 | CP_PROXY_PROF_CONST64;
    else if(!strcmp(spec, "sparse1")) g_profiles = CP_PROXY_PROF_SPARSE1;
    else if(!strcmp(spec, "const64")) g_profiles = CP_PROXY_PROF_CONST64;
    else return -1;
    return 0;
}

extern "C" int cp_proxy_profiles(void) { return g_profiles; }

extern "C" void cp_proxy_host_init(void) {
    cp_net_init();
    uint8_t r[8];
    cp_random_bytes(r, sizeof(r));
    g_session = bytes_to_hex(r, 8);
    cp_sock_t ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if(ls == CP_INVALID_SOCK) {
        fprintf(stderr, "[proxy] socket() failed\n");
        return;
    }
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, (const char*)&one, sizeof(one));
    sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((unsigned short)g_listen_port);
    if(inet_pton(AF_INET, g_listen_addr.c_str(), &sa.sin_addr) != 1) {
        fprintf(stderr, "[proxy] bad --proxy-listen address %s (IPv4 expected)\n", g_listen_addr.c_str());
        CP_SOCK_CLOSE(ls);
        return;
    }
    if(bind(ls, (sockaddr*)&sa, sizeof(sa)) != 0 || listen(ls, 16) != 0) {
        fprintf(stderr, "[proxy] cannot listen on %s:%d (port in use?)\n", g_listen_addr.c_str(),
                g_listen_port);
        CP_SOCK_CLOSE(ls);
        return;
    }
    g_listen = ls;
    g_running = true;
    g_ready = true;
    std::thread(accept_thread, ls).detach();
    std::thread(stats_thread).detach();
    const int prof = cp_proxy_profiles();
    log_line("listening for workers on %s:%d (protocol v1, profiles %s%s%s%s)", g_listen_addr.c_str(),
             g_listen_port, (prof & CP_PROXY_PROF_SPARSE1) ? CP_PROXY_PROFILE_INT8 : "",
             prof == (CP_PROXY_PROF_SPARSE1 | CP_PROXY_PROF_CONST64) ? " + " : "",
             (prof & CP_PROXY_PROF_CONST64) ? CP_PROXY_PROFILE_C64 : "",
             g_chunk ? "" : ", whole attempts per worker");
    if(g_chunk) log_line("assignments capped at %u tiles", g_chunk);
}

extern "C" int cp_proxy_host_is_ready(void) { return g_ready ? 1 : 0; }

extern "C" void cp_proxy_host_shutdown(void) {
    if(!g_running.exchange(false)) return;
    std::vector<std::shared_ptr<Conn>> conns;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        disarm_locked("shutting down");
        for(auto& kv : g_conns) conns.push_back(kv.second);
    }
    for(auto& c : conns) {
        std::lock_guard<std::mutex> sl(c->send_mu);
        if(c->sock != CP_INVALID_SOCK) shutdown(c->sock, 2);
    }
    if(g_listen != CP_INVALID_SOCK) {
        CP_SOCK_CLOSE(g_listen);
        g_listen = CP_INVALID_SOCK;
    }
    // Give reader threads a moment to send nothing more and close.
    for(int i = 0; i < 20; ++i) {
        {
            std::lock_guard<std::mutex> lk(g_mu);
            if(g_conns.empty()) break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    std::lock_guard<std::mutex> lk(g_mu);
    for(auto& kv : g_shapes) pearl_matrix_hash_free(kv.second->hash);
    g_shapes.clear();
    g_ready = false;
}

extern "C" void cp_proxy_host_begin_job(const uint8_t job_key[32], int m, int n, uint32_t cert_version) {
    std::lock_guard<std::mutex> lk(g_mu);
    disarm_locked("new job");
    memcpy(g_job.key, job_key, 32);
    g_job.m = m;
    g_job.n = n;
    g_job.cert = cert_version;
    g_job.have_key = true;
    // The commitment state belongs to the job key: every shape restarts from all-zero A.
    for(auto& kv : g_shapes) reset_shape_locked(*kv.second);
}

extern "C" void cp_proxy_host_end_job(void) {
    std::lock_guard<std::mutex> lk(g_mu);
    disarm_locked("job ended (fee switch, reconnect or stop)");
}

extern "C" int cp_proxy_host_mine_attempt(const uint32_t pool_tgt[8], int m, int n, int8_t* h_A_sig,
                                          int* out_t_rows, int* out_t_cols,
                                          uint64_t* out_tiles_scanned) {
    if(out_t_rows) *out_t_rows = -1;
    if(out_t_cols) *out_t_cols = -1;
    if(out_tiles_scanned) *out_tiles_scanned = 0;
    if(!h_A_sig) {
        fprintf(stderr, "[proxy] mine_attempt requires h_Ap_global\n");
        return -2;
    }
    if(m % kTile || n % kTile) {
        fprintf(stderr, "[proxy] m and n must be multiples of %d\n", kTile);
        return -2;
    }
    const uint64_t units = (uint64_t)(m / kTile) * (uint64_t)(n / kTile);
    if(units > 0xFFFFFFFFull) {
        fprintf(stderr, "[proxy] %dx%d has more tiles than the protocol's 32-bit units\n", m, n);
        return -2;
    }

    std::unique_lock<std::mutex> lk(g_mu);
    if(!g_job.have_key || g_job.m != m || g_job.n != n) {
        fprintf(stderr, "[proxy] mine_attempt without a matching begin_job\n");
        return -2;
    }
    if(g_job.cert < 3) {
        fprintf(stderr, "[proxy] the proxy profiles need certificate version 3 (job has %u)\n",
                g_job.cert);
        return -2;
    }
    if(!g_job.armed || memcmp(g_job.pool_tgt, pool_tgt, sizeof(g_job.pool_tgt)) != 0) {
        if(g_job.armed) disarm_locked("new share target");
        uint32_t bound[8];
        cp_pp_set_hash_tile(kTile, kTile);
        cp_scale_jackpot_target(pool_tgt, bound);
        char hex[65];
        cp_le_words_to_be_target_hex(bound, hex);
        g_job.bound_be = hex;
        memcpy(g_job.pool_tgt, pool_tgt, sizeof(g_job.pool_tgt));
        g_job.id = g_next_id;
        g_job.id_hex = make_id();
        g_job.armed = true;
        g_tiles_confirmed = 0;
        dispatch_locked();
    }

    const double t0 = cp_now_sec();
    for(;;) {
        if(cp_job_should_cancel()) {
            disarm_locked("pool sent a new job");
            return -1;
        }
        if(!g_hits.empty()) {
            Hit h = g_hits.front();
            g_hits.pop_front();
            // The hit is proven at its attempt's shape (the worker's), which may not be --m x --n.
            const int hm = h.attempt->shape->m;
            const int hn = h.attempt->shape->n;
            const int cols = hn / kTile;
            const int tr = (int)(h.unit / (uint32_t)cols) * kTile;
            const int tc = (int)(h.unit % (uint32_t)cols) * kTile;
            // The proof's signal. The buffer has cp_proxy_host_signal_rows(m) >= hm + 1 rows.
            // sparse1: all-zero A except this attempt's row; the proof reads the first hm rows.
            // const64: 64 in rows [0, hm), this attempt's dummy row at hm; the proof reads hm + 1
            // rows and the shape's all-64 B^T.
            const bool c64 = h.attempt->shape->c64;
            if(c64) {
                memset(h_A_sig, 64, (size_t)hm * K_DIM);
                fill_dummy_row(h.attempt->seed, h_A_sig + (size_t)hm * K_DIM);
                g_out_ptr = nullptr; // not the zero layout: the next sparse1 hit clears it all
                g_out_row = -1;
                g_hit_m = hm + 1;
                g_hit_bt = h.attempt->shape->bt64.data();
            } else {
                if(g_out_ptr != h_A_sig) memset(h_A_sig, 0, (size_t)cp_proxy_host_signal_rows(m) * K_DIM);
                else if(g_out_row >= 0) memset(h_A_sig + (size_t)g_out_row * K_DIM, 0, K_DIM);
                int row = -1;
                pearl_fill_random_a_row(h.attempt->seed, 8, hm, K_DIM, h_A_sig, &row);
                g_out_ptr = h_A_sig;
                g_out_row = row;
                g_hit_m = hm;
                g_hit_bt = nullptr;
            }
            g_hit_n = hn;
            if(out_t_rows) *out_t_rows = tr;
            if(out_t_cols) *out_t_cols = tc;
            if(out_tiles_scanned) *out_tiles_scanned = g_tiles_confirmed;
            g_tiles_confirmed = 0;
            log_line("hit from %s: attempt %s (%dx%d%s) tile %u (row %d, col %d)", h.from.c_str(),
                     h.attempt->id_hex.c_str(), hm, hn, c64 ? " const64" : "", h.unit, tr, tc);
            return 1;
        }
        const double now = cp_now_sec();
        if(g_tiles_confirmed >= units || (g_tiles_confirmed > 0 && now - t0 >= 2.0)) {
            if(out_tiles_scanned) *out_tiles_scanned = g_tiles_confirmed;
            g_tiles_confirmed = 0;
            return 0;
        }
        bool any = false;
        for(auto& kv : g_conns) if(kv.second->welcomed && !kv.second->disabled) any = true;
        if(!any && now - g_last_waiting_log >= 10.0) {
            g_last_waiting_log = now;
            log_line("waiting for workers on %s:%d", g_listen_addr.c_str(), g_listen_port);
        }
        g_cv.wait_for(lk, std::chrono::milliseconds(50));
    }
}
