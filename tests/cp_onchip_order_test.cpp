#include "cp_onchip_order.h"
#include <algorithm>
#include <array>
#include <cstdio>

using Pairs = std::array<uint32_t, 256>;
using Order = std::array<uint8_t, 128>;

// Independent score: count pairs of distinct B rows in the same bank group,
// counting each row once even when several lanes broadcast it.
static int score(const Pairs& b, const Order& order)
{
    int cost = 0;
    for(int group = 0; group < 128; group += 8){
        for(int side = 0; side < 2; ++side){
            bool seen[128]{};
            for(int i = 0; i < 8; ++i){
                const unsigned row = b[2 * order[group + i] + side];
                if(seen[row]) continue;
                for(unsigned j = row & 7; j < 128; j += 8) cost += seen[j];
                seen[row] = true;
            }
        }
    }
    return cost;
}

int main()
{
    Order identity{}, order{}, replay{};
    for(int i = 0; i < 128; ++i) identity[i] = static_cast<uint8_t>(i);
    // Eight identical addresses broadcast without a bank collision.
    Pairs b{};
    for(int i = 0; i < 128; ++i) b[2 * i + 1] = 8;
    cp_onchip_order::make_window(b.data(), order.data());
    if(order != identity || score(b, order) != 0) return 1;

    uint32_t rng = 0x936a12ef;
    auto draw = [&](){
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return rng;
    };
    int before = 0, after = 0;
    for(int ms = 0; ms < 32; ++ms){
        std::array<int,128> a_values{}, b_values{};
        for(int i = 0; i < 128; ++i){
            b[2 * i] = draw() & 127;
            b[2 * i + 1] = draw() & 127;
            a_values[i] = static_cast<int>(draw() & 127) - 64;
            b_values[i] = int(b[2 * i]) - int(b[2 * i + 1]);
        }
        cp_onchip_order::make_window(b.data(), order.data());
        cp_onchip_order::make_window(b.data(), replay.data());
        if(replay != order) return 1;
        std::sort(replay.begin(), replay.end());
        if(replay != identity) return 1;
        int canonical = 0, reordered = 0;
        for(int i = 0; i < 128; ++i){
            canonical += a_values[i] * b_values[i];
            reordered += a_values[order[i]] * b_values[order[i]];
        }
        if(canonical != reordered) return 1;
        const int natural = score(b, identity), optimized = score(b, order);
        if(optimized > natural) return 1;
        before += natural;
        after += optimized;
    }
    std::printf("B gather bank collisions over 32 milestones: %d -> %d\n", before, after);
    return after * 4 < before ? 0 : 1;
}
