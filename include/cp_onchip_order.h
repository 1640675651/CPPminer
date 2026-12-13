#pragma once

#include <cstdint>

// One ldmatrix phase gathers eight addresses. With an odd multiple of 16 bytes
// between table rows, distinct rows congruent modulo eight conflict; repeated
// addresses broadcast. Keep multiplicities so a proposed swap costs O(1).
namespace cp_onchip_order {

constexpr int window = 128, phase_size = 8;

struct Phase {
    uint8_t copies[2][window]{};
    uint8_t distinct[2][8]{};

    int add(const uint32_t* pair)
    {
        int cost = 0;
        for(int side = 0; side < 2; ++side){
            const auto row = pair[side];
            if(copies[side][row]++ == 0) cost += distinct[side][row & 7]++;
        }
        return cost;
    }

    int change(const uint32_t* old_pair, const uint32_t* new_pair) const
    {
        int delta = 0;
        for(int side = 0; side < 2; ++side){
            const auto a = old_pair[side], b = new_pair[side];
            if(a == b) continue;
            const bool drops_row = copies[side][a] == 1;
            if(drops_row) delta -= distinct[side][a & 7] - 1;
            if(copies[side][b] == 0)
                delta += distinct[side][b & 7] - (drops_row && (a & 7) == (b & 7));
        }
        return delta;
    }

    void replace(const uint32_t* old_pair, const uint32_t* new_pair)
    {
        for(int side = 0; side < 2; ++side){
            const auto row = old_pair[side];
            if(--copies[side][row] == 0) --distinct[side][row & 7];
        }
        add(new_pair);
    }
};

// Maps each physical gather-address lane in a milestone to a logical K
// position in that same milestone. A and B use this one order; only the two
// job-stable B gathers (positive and negative) contribute to the objective.
inline void make_window(const uint32_t* pairs, uint8_t* order)
{
    Phase phases[window / phase_size]{};
    int cost = 0;
    for(int i = 0; i < window; ++i){
        order[i] = static_cast<uint8_t>(i);
        cost += phases[i / phase_size].add(pairs + 2 * i);
    }
    // Focus on addresses in conflicting bank groups. Odd strides visit every
    // position. Take an improving swap immediately, or a neutral swap to
    // escape a local minimum. Bound the search independently of the B seed.
    uint32_t rng = 0x9e3779b9;
    int budget = 8192;
    for(int sweep = 0; cost && budget && sweep < 16; ++sweep){
        for(int step = 0; cost && budget && step < window; ++step){
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            const int i = (step * 71 + sweep * 37) % window;
            const auto a = order[i];
            const uint32_t* pa = pairs + 2 * a;
            auto& left = phases[i / phase_size];
            if(left.distinct[0][pa[0] & 7] <= 1 && left.distinct[1][pa[1] & 7] <= 1) continue;
            int best = -1, delta = 1;
            for(int probe = 0; budget && probe < 64; ++probe){
                const int j = ((rng >> 16) + probe * 53) % window;
                if(i / phase_size == j / phase_size) continue;
                --budget;
                const auto* pb = pairs + 2 * order[j];
                const int change = left.change(pa, pb) + phases[j / phase_size].change(pb, pa);
                if(change < delta){
                    best = j;
                    delta = change;
                    if(change < 0) break;
                }
            }
            if(best < 0) continue;
            const auto b = order[best];
            const auto* pb = pairs + 2 * b;
            left.replace(pa, pb);
            phases[best / phase_size].replace(pb, pa);
            order[i] = b;
            order[best] = a;
            cost += delta;
        }
    }
}

} // namespace cp_onchip_order
