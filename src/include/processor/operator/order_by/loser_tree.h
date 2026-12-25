#pragma once

#include <utility>
#include <vector>

#include "common/types/types.h"

namespace lbug {
namespace processor {

// Merges sorted sources: finds the one with the smallest current value. isLess(a, b) compares the
// current values of two sources, and has to sort sources without any value last.
template<typename IS_LESS>
class LoserTree {
public:
    LoserTree(common::idx_t numSources, IS_LESS isLess)
        : isLess{std::move(isLess)}, numSources{numSources}, losers(numSources) {
        smallest = build(1);
    }

    common::idx_t getSmallest() const { return smallest; }

    // Has to be called after the smallest source has moved to its next value.
    void update() {
        for (auto node = (smallest + numSources) / 2; node > 0; node /= 2) {
            if (isLess(losers[node], smallest)) {
                std::swap(losers[node], smallest);
            }
        }
    }

private:
    // The sources are the leaves, and an inner node keeps the source that is not passed up.
    common::idx_t build(common::idx_t node) {
        if (node >= numSources) {
            return node - numSources;
        }
        auto winner = build(2 * node);
        auto loser = build(2 * node + 1);
        if (isLess(loser, winner)) {
            std::swap(winner, loser);
        }
        losers[node] = loser;
        return winner;
    }

    IS_LESS isLess;
    common::idx_t numSources;
    std::vector<common::idx_t> losers;
    common::idx_t smallest;
};

} // namespace processor
} // namespace lbug
