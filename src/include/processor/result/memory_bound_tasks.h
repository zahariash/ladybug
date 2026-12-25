#pragma once

#include <algorithm>
#include <deque>
#include <mutex>
#include <optional>
#include <vector>

#include "common/types/types.h"

namespace lbug {
namespace processor {

// Hands out tasks to threads as long as the memory they need fits beside that of the running ones.
class MemoryBoundTasks {
public:
    // Tasks that need no memory have nothing to do and are left out.
    MemoryBoundTasks(std::vector<uint64_t> neededMemory, uint64_t maxMemory)
        : neededMemory{std::move(neededMemory)}, maxMemory{maxMemory} {
        for (common::idx_t task = 0; task < this->neededMemory.size(); task++) {
            if (this->neededMemory[task] > 0) {
                waitingTasks.push_back(task);
            }
        }
        numTasks = waitingTasks.size();
    }

    // Returns nothing if no waiting task fits. The thread can stop then: a task always starts when
    // no other is running, so the last thread does the rest.
    std::optional<common::idx_t> startNext() {
        std::lock_guard lock{mtx};
        const auto next = std::ranges::find_if(waitingTasks, [&](auto task) {
            return numRunning == 0 || memoryInUse + neededMemory[task] <= maxMemory;
        });
        if (next == waitingTasks.end()) {
            return std::nullopt;
        }
        const auto task = *next;
        waitingTasks.erase(next);
        numRunning++;
        memoryInUse += neededMemory[task];
        return task;
    }

    // Returns whether this was the last task.
    bool finish(common::idx_t task) {
        std::lock_guard lock{mtx};
        numRunning--;
        memoryInUse -= neededMemory[task];
        return numRunning == 0 && waitingTasks.empty();
    }

    double getProgress() {
        std::lock_guard lock{mtx};
        return numTasks == 0 ? 1.0 : 1.0 - static_cast<double>(waitingTasks.size()) / numTasks;
    }

private:
    const std::vector<uint64_t> neededMemory;
    const uint64_t maxMemory;
    std::mutex mtx;
    std::deque<common::idx_t> waitingTasks;
    uint64_t numTasks = 0;
    uint64_t numRunning = 0;
    uint64_t memoryInUse = 0;
};

} // namespace processor
} // namespace lbug
