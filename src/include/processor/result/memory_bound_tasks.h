#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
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
        return startNextLocked();
    }
    // The same with a limit that changes, since other operators take and free memory. It counts the
    // tasks that have called finishLoading. Waits until a task fits, and returns nothing once all
    // are started.
    template<typename FUNC>
    std::optional<common::idx_t> waitForNext(FUNC&& getMaxMemory) {
        static constexpr std::chrono::milliseconds MAX_WAIT{10};
        while (true) {
            const auto currentMaxMemory = getMaxMemory();
            std::unique_lock lock{mtx};
            if (waitingTasks.empty()) {
                return std::nullopt;
            }
            maxMemory = currentMaxMemory;
            if (const auto task = startNextLocked()) {
                return task;
            }
            changed.wait_for(lock, MAX_WAIT);
        }
    }
    void finishLoading(common::idx_t task) {
        std::lock_guard lock{mtx};
        releaseMemory(task);
    }

    // Returns whether this was the last task.
    bool finish(common::idx_t task) {
        std::lock_guard lock{mtx};
        numRunning--;
        releaseMemory(task);
        changed.notify_all();
        return numRunning == 0 && waitingTasks.empty();
    }

    double getProgress() {
        std::lock_guard lock{mtx};
        return numTasks == 0 ? 1.0 : 1.0 - static_cast<double>(waitingTasks.size()) / numTasks;
    }

private:
    std::optional<common::idx_t> startNextLocked() {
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
    void releaseMemory(common::idx_t task) {
        memoryInUse -= neededMemory[task];
        neededMemory[task] = 0;
    }

    std::vector<uint64_t> neededMemory;
    uint64_t maxMemory;
    std::mutex mtx;
    std::condition_variable changed;
    std::deque<common::idx_t> waitingTasks;
    uint64_t numTasks = 0;
    uint64_t numRunning = 0;
    uint64_t memoryInUse = 0;
};

} // namespace processor
} // namespace lbug
