// Dev fee window sizing (fake clock): the fee stays 1%, and a fast Pearl miner switches
// wallets about once per 1000 s of work instead of once per 100 matrices.
#include "cp_fee.h"

#include <cstdio>
#include <cstdlib>

static double g_t = 1000.0;
static double fake_now() { return g_t; }

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if(!(c)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            g_fail = 1;                                                       \
        }                                                                     \
    } while(0)

struct Sim {
    uint64_t user_tiles = 0, fee_tiles = 0;
    int switches = 0, cycles = 0;
    double user_sec = 0, fee_sec = 0;
};

// One wallet session per loop of the real miner: authorize, then scan matrices until a
// switch is due. Each matrix takes sec_per_matrix of fake time.
static Sim run(uint64_t t, double sec_per_matrix, double total_sec)
{
    Sim s;
    cp_fee_set_clock_for_test(fake_now);
    cp_fee_init("prl1user", 1, CP_ALGO_PEARL);
    cp_fee_set_tiles_per_matrix(t);
    const double end = g_t + total_sec;
    while(g_t < end) {
        cp_fee_prepare_matrix();
        cp_fee_on_authorized(); // (re)connect under the wanted wallet
        const int dev = cp_fee_session_is_dev();
        if(dev) s.cycles++;
        for(;;) {
            cp_fee_prepare_matrix();
            if(cp_fee_needs_switch()) { s.switches++; break; }
            g_t += sec_per_matrix;
            cp_fee_note_tiles(t);
            if(dev) { s.fee_tiles += t; s.fee_sec += sec_per_matrix; }
            else { s.user_tiles += t; s.user_sec += sec_per_matrix; }
            if(g_t >= end) break;
        }
    }
    return s;
}

int main()
{
    // Fast miner: 74 matrices/s (the CPU proxy worker that switched every ~1.1 s).
    {
        const uint64_t t = 16384;
        Sim s = run(t, 1.0 / 74.0, 20000.0);
        CHECK(cp_fee_enabled());
        const uint64_t w = cp_fee_window();
        std::printf("fast: W=%llu matrices, cycles=%d switches=%d fee=%.3f%% fee_sec/cycle=%.1f "
                    "user_sec/cycle=%.0f\n",
                    (unsigned long long)(w / t), s.cycles, s.switches,
                    100.0 * (double)s.fee_tiles / (double)(s.user_tiles + s.fee_tiles),
                    s.cycles ? s.fee_sec / s.cycles : 0.0, s.cycles ? s.user_sec / s.cycles : 0.0);
        CHECK(w % t == 0);
        CHECK(w / t >= 740 && w / t <= 741); // ceil(74 * 10), float rounding
        const double frac = (double)s.fee_tiles / (double)(s.user_tiles + s.fee_tiles);
        CHECK(frac > 0.0095 && frac < 0.0105);
        CHECK(s.cycles >= 18 && s.cycles <= 22); // ~1010 s per cycle over 20000 s
        CHECK(s.fee_sec / s.cycles >= 10.0 - 1e-9);
    }
    // Slow miner: one matrix per 20 s -> one matrix per fee window, as before.
    {
        const uint64_t t = 4096;
        Sim s = run(t, 20.0, 200000.0);
        CHECK(cp_fee_window() == t);
        const double frac = (double)s.fee_tiles / (double)(s.user_tiles + s.fee_tiles);
        std::printf("slow: W=%llu matrices, cycles=%d fee=%.3f%%\n",
                    (unsigned long long)(cp_fee_window() / t), s.cycles, 100.0 * frac);
        CHECK(frac > 0.0095 && frac < 0.0105);
        CHECK(s.cycles >= 98 && s.cycles <= 102);
    }
    // No fee cycle before CP_FEE_RATE_MIN_SEC of user work is timed, even with debt due.
    {
        cp_fee_set_clock_for_test(fake_now);
        cp_fee_init("prl1user", 1, CP_ALGO_PEARL);
        cp_fee_set_tiles_per_matrix(100);
        cp_fee_on_authorized();
        cp_fee_note_tiles(1000000); // huge debt, but not timed (first note of the session)
        cp_fee_prepare_matrix();
        CHECK(!cp_fee_next_is_dev());
        for(int i = 0; i < 6; i++) { g_t += 1.0; cp_fee_note_tiles(100); }
        cp_fee_prepare_matrix();
        CHECK(cp_fee_next_is_dev());
        CHECK(cp_fee_window() == 1000); // 100 tiles/s * 10 s
    }
    // Quantus keeps its fixed time turn.
    {
        cp_fee_set_clock_for_test(fake_now);
        cp_fee_init("qzuser", 1, CP_ALGO_QUANTUS);
        if(cp_fee_enabled()) {
            cp_fee_set_tiles_per_matrix(CP_FEE_QPOW_TURN_US);
            CHECK(cp_fee_window() == CP_FEE_QPOW_TURN_US);
        }
    }
    std::printf(g_fail ? "cp_fee_test FAILED\n" : "cp_fee_test PASSED\n");
    return g_fail;
}
