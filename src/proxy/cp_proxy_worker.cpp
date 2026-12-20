// --proxy-worker HOST[:PORT]: serve a proxy host's assignments with the local CPU engine.
#include "cp_proxy.h"

#include "cp_config.h"
#include "cp_platform.h"
#include "cp_tcp.h"
#include "cp_util.h"
#include "cp_version.h"
#include "cp_worker.h"
#include "cp_proxy_wire.hpp"

#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
#include "cp_cpu_worker.h"
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <netinet/tcp.h>
#endif

using namespace cp_proxy;

namespace {

int g_want_m = 0, g_want_n = 0; // --m / --n: shape asked for in hello (0 = host default)

struct Session {
    cp_sock_t sock = CP_INVALID_SOCK;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> frames; // non-cancel frames, in order
    bool closed = false;
    std::string active_work;        // id of the assignment being scanned
    std::atomic<bool> cancel{false};
};

int stop_cb(void* ctx) {
    Session* s = (Session*)ctx;
    return s->cancel.load(std::memory_order_relaxed) ? 1 : 0;
}

void reader(Session* s) {
    LineReader rd;
    std::string line;
    for(;;) {
        int r;
        bool bad = false;
        while((r = rd.next(line)) == 1) {
            // Cancels are acted on at once (the scanning thread is busy); everything else queues.
            JValue v;
            if(parse_json(line, v)) {
                const JValue* t = v.get("type");
                const JValue* w = v.get("work");
                if(t && t->kind == JValue::Str && t->s == "cancel") {
                    std::lock_guard<std::mutex> lk(s->mu);
                    if(is_id(w) && w->s == s->active_work) s->cancel = true;
                    continue;
                }
            }
            std::lock_guard<std::mutex> lk(s->mu);
            s->frames.push_back(line);
            s->cv.notify_all();
        }
        if(r < 0) bad = true;
        if(bad || rd.fill(s->sock) <= 0) break;
    }
    std::lock_guard<std::mutex> lk(s->mu);
    s->closed = true;
    s->cancel = true;
    s->cv.notify_all();
}

bool next_frame(Session& s, std::string& out) {
    std::unique_lock<std::mutex> lk(s.mu);
    s.cv.wait(lk, [&] { return !s.frames.empty() || s.closed; });
    if(s.frames.empty()) return false;
    out = std::move(s.frames.front());
    s.frames.pop_front();
    return true;
}

std::string done_frame(const std::string& work, const char* status, uint32_t prefix,
                       const char* detail = nullptr) {
    std::string f = "{\"type\":\"done\"," + jstr("work", work) + "," + jstr("status", status) + "," +
                    jnum("prefix", prefix);
    if(detail) f += "," + jstr("detail", detail);
    return f + "}";
}

bool get_u32(const JValue* v, uint32_t& out) {
    if(!v || !v->is_u32()) return false;
    out = (uint32_t)v->u;
    return true;
}

bool get_hex(const JValue* p, const char* key, uint8_t* out, size_t n) {
    const JValue* v = p ? p->get(key) : nullptr;
    return v && v->kind == JValue::Str && hex_to_bytes(v->s, out, n);
}

// Scans one work frame. Returns false when the session should end.
bool serve_work(Session& s, const JValue& v, bool c64, uint64_t& tiles_total, uint64_t& hits_total) {
    const JValue* wid = v.get("work");
    const JValue* params = v.get("params");
    uint32_t first = 0, count = 0, m = 0, n = 0, cert = 0;
    uint8_t seed[8] = {0}, a_noise[32], b_noise[32];
    uint32_t bound[8];
    const JValue* bound_v = params ? params->get("bound_be") : nullptr;
    if(!is_id(wid) || !is_id(v.get("job")) || !is_id(v.get("attempt")) || !get_u32(v.get("first"), first) ||
       !get_u32(v.get("count"), count) || count == 0 || !params || params->kind != JValue::Obj ||
       !get_u32(params->get("m"), m) || !get_u32(params->get("n"), n) || !get_u32(params->get("cert"), cert) ||
       (!c64 && !get_hex(params, "signal_seed", seed, 8)) || !get_hex(params, "a_noise", a_noise, 32) ||
       !get_hex(params, "b_noise", b_noise, 32) || !bound_v || bound_v->kind != JValue::Str ||
       cp_proxy_be_hex_to_le_words(bound_v->s.c_str(), bound) != 0 || m == 0 || n == 0 || m % 16 ||
       n % 16 || (uint64_t)first + count > (uint64_t)(m / 16) * (n / 16)) {
        send_line(s.sock, error_frame("bad_frame", "invalid work"));
        return false;
    }
    const std::string work = wid->s;
    if(cert != 3) return send_line(s.sock, done_frame(work, "unsupported", 0, "cert must be 3"));
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.active_work = work;
        s.cancel = false;
    }
    const double t0 = cp_now_sec();
    uint32_t hits[64];
    int n_hits = 0;
    int rc = -3;
#if defined(CP_ENABLE_CPU) && CP_ENABLE_CPU
    rc = cp_cpu_worker_scan_remote(c64 ? 1 : 0, (int)m, (int)n, c64 ? NULL : seed, a_noise, b_noise,
                                   bound, first, count, hits, 64, &n_hits, stop_cb, &s);
#endif
    const double sec = cp_now_sec() - t0;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.active_work.clear();
    }
    bool ok = true;
    for(int i = 0; i < n_hits && i < 64; ++i) {
        ok = ok && send_line(s.sock, "{\"type\":\"hit\"," + jstr("work", work) + "," + jnum("unit", hits[i]) + "}");
        printf("[proxy-worker] hit: tile %u\n", hits[i]);
    }
    hits_total += (uint64_t)n_hits;
    if(n_hits > 64) printf("[proxy-worker] %d hits, only the first 64 reported\n", n_hits);
    if(rc == 0) {
        tiles_total += count;
        // The engine computes the whole m x n attempt; report the rate of that work.
        const double macs = (double)m * n * K_DIM;
        printf("[proxy-worker] %u tiles [%u, %u) of %ux%u in %.3f s (%.1f GMAC/s full attempt)\n",
               count, first, first + count, m, n, sec, macs / (sec > 1e-9 ? sec : 1e-9) / 1e9);
        fflush(stdout);
        return ok && send_line(s.sock, done_frame(work, "complete", count));
    }
    fflush(stdout);
    if(rc == 1) return ok && send_line(s.sock, done_frame(work, "cancelled", 0));
    if(rc == -3) return ok && send_line(s.sock, done_frame(work, "unsupported", 0, "m and n must be multiples of 16"));
    return ok && send_line(s.sock, done_frame(work, "failed", 0, "local scan failed"));
}

// One connection. Returns 0 to reconnect, >0 to exit with that code.
int run_session(cp_sock_t sock, int max_assignments, int& served) {
    Session s;
    s.sock = sock;
    int one = 1;
    setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof(one));
    std::thread rd(reader, &s);
    auto finish = [&](int code) {
        shutdown(sock, 2);
        rd.join();
        CP_SOCK_CLOSE(sock);
        return code;
    };
    // --proxy-profile: what to offer, preferred first (const64, then sparse1).
    const int offer = cp_proxy_profiles();
    std::string profs;
    if(offer & CP_PROXY_PROF_CONST64) profs += std::string("\"") + CP_PROXY_PROFILE_C64 + "\"";
    if(offer & CP_PROXY_PROF_SPARSE1) profs += std::string(profs.empty() ? "" : ",") + "\"" + CP_PROXY_PROFILE_INT8 + "\"";
    std::string hello = std::string("{\"type\":\"hello\",\"versions\":[1],\"profiles\":[") + profs + "]," +
                        jstr("agent", std::string(CP_AGENT_DEFAULT " ") + cp_worker_backend_name());
    if(g_want_m > 0 && g_want_n > 0)
        hello += "," + jnum("m", (uint64_t)g_want_m) + "," + jnum("n", (uint64_t)g_want_n);
    hello += "}";
    if(!send_line(sock, hello)) return finish(0);

    std::string line;
    bool welcomed = false, c64 = false;
    const char* profile = CP_PROXY_PROFILE_INT8;
    uint64_t tiles = 0, hits = 0;
    while(next_frame(s, line)) {
        JValue v;
        if(!parse_json(line, v)) {
            send_line(sock, error_frame("bad_frame", "malformed JSON"));
            return finish(0);
        }
        const JValue* t = v.get("type");
        const std::string type = t && t->kind == JValue::Str ? t->s : "";
        if(type == "welcome") {
            const JValue* ver = v.get("version");
            const JValue* prof = v.get("profile");
            const bool is_c64 = prof && prof->kind == JValue::Str && prof->s == CP_PROXY_PROFILE_C64;
            const bool is_sp1 = prof && prof->kind == JValue::Str && prof->s == CP_PROXY_PROFILE_INT8;
            if(welcomed || !ver || !ver->is_u32() || ver->u != 1 ||
               !((is_c64 && (offer & CP_PROXY_PROF_CONST64)) || (is_sp1 && (offer & CP_PROXY_PROF_SPARSE1)))) {
                send_line(sock, error_frame("no_match", "expected v1 and an offered profile"));
                return finish(0);
            }
            c64 = is_c64;
            profile = c64 ? CP_PROXY_PROFILE_C64 : CP_PROXY_PROFILE_INT8;
            // v1 hosts without per-worker shapes send no m / n: they hand out their own --m x --n.
            const JValue* wm = v.get("m");
            const JValue* wn = v.get("n");
            const bool has_shape = wm && wn && wm->is_u32() && wn->is_u32();
            if(g_want_m > 0 && has_shape && (wm->u != (uint64_t)g_want_m || wn->u != (uint64_t)g_want_n)) {
                send_line(sock, error_frame("no_match", "host chose a different shape"));
                return finish(1);
            }
            welcomed = true;
            if(has_shape)
                printf("[proxy-worker] connected, profile %s, attempts %llux%llu%s\n", profile,
                       (unsigned long long)wm->u, (unsigned long long)wn->u,
                       g_want_m > 0 ? " (asked)" : " (host default)");
            else
                printf("[proxy-worker] connected, profile %s%s\n", profile,
                       g_want_m > 0 ? " (host ignores --m/--n: older host, it picks the shape)" : "");
            fflush(stdout);
        } else if(type == "work") {
            if(!welcomed) {
                send_line(sock, error_frame("bad_state", "work before welcome"));
                return finish(0);
            }
            if(!serve_work(s, v, c64, tiles, hits)) return finish(0);
            if(max_assignments > 0 && ++served >= max_assignments) {
                printf("[proxy-worker] %d assignments done (%llu tiles, %llu hits); exiting\n", served,
                       (unsigned long long)tiles, (unsigned long long)hits);
                fflush(stdout);
                return finish(-1);
            }
        } else if(type == "error") {
            const JValue* code = v.get("code");
            const JValue* det = v.get("detail");
            printf("[proxy-worker] host error %s%s%s\n", code && code->kind == JValue::Str ? code->s.c_str() : "?",
                   det && det->kind == JValue::Str ? ": " : "", det && det->kind == JValue::Str ? det->s.c_str() : "");
            fflush(stdout);
            // Negotiation failures do not fix themselves on reconnect.
            const bool fatal = code && code->kind == JValue::Str && (code->s == "no_match" || code->s == "bad_shape");
            return finish(fatal ? 1 : 0);
        } else {
            send_line(sock, error_frame("bad_frame", "unknown message type"));
            return finish(0);
        }
    }
    return finish(0);
}

} // namespace

extern "C" void cp_proxy_worker_set_shape(int m, int n) {
    g_want_m = m > 0 && n > 0 ? m : 0;
    g_want_n = m > 0 && n > 0 ? n : 0;
}

extern "C" int cp_proxy_worker_run(const char* host_spec, int port_unused, int max_assignments) {
    (void)port_unused;
    char host[256];
    int port = 0;
    if(cp_proxy_parse_endpoint(host_spec, host, sizeof(host), &port, CP_PROXY_DEFAULT_PORT) != 0 || !host[0]) {
        fprintf(stderr, "--proxy-worker wants HOST[:PORT]\n");
        return 1;
    }
#if !(defined(CP_ENABLE_CPU) && CP_ENABLE_CPU)
    fprintf(stderr, "[proxy-worker] this build has no CPU engine to scan with\n");
    return 1;
#else
    if(cp_worker_backend_id() != CP_BACKEND_CPU) {
        fprintf(stderr, "[proxy-worker] only --backend cpu can serve a proxy host in this build\n");
        return 1;
    }
    cp_net_init();
    int served = 0;
    for(;;) {
        cp_sock_t s = cp_tcp_connect(host, port, 5000);
        if(s == CP_INVALID_SOCK) {
            printf("[proxy-worker] cannot reach %s:%d; retrying in 5 s\n", host, port);
            fflush(stdout);
            std::this_thread::sleep_for(std::chrono::seconds(5));
            continue;
        }
        printf("[proxy-worker] connected to %s:%d\n", host, port);
        fflush(stdout);
        const int rc = run_session(s, max_assignments, served);
        if(rc < 0) return 0;
        if(rc > 0) return rc;
        printf("[proxy-worker] session ended; reconnecting in 2 s\n");
        fflush(stdout);
        std::this_thread::sleep_for(std::chrono::seconds(2));
    }
#endif
}
