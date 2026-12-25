#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace lbug {
namespace processor {

// Items of work that are shared out among all threads that call run.
class SharedWork {
public:
    void reset(uint64_t numItems_) {
        numItems = numItems_;
        nextItem = 0;
        numThreads = 0;
        done = false;
        failed = false;
    }

    // Returns once all items are processed and one thread has called afterLast. Every thread calls
    // finishThread after its last item. Returns false if another thread has failed.
    template<typename ITEM_FUNC, typename THREAD_FUNC, typename LAST_FUNC>
    bool run(ITEM_FUNC&& processItem, THREAD_FUNC&& finishThread, LAST_FUNC&& afterLast) {
        {
            std::lock_guard lock{mtx};
            if (done) {
                return true;
            }
            numThreads++;
        }
        try {
            for (auto item = nextItem++; item < numItems; item = nextItem++) {
                processItem(item);
            }
            finishThread();
        } catch (...) {
            fail();
            throw;
        }
        std::unique_lock lock{mtx};
        // All items are taken, so the last thread to get here knows that they are processed.
        if (--numThreads == 0 && !done && !failed) {
            try {
                afterLast();
            } catch (...) {
                lock.unlock();
                fail();
                throw;
            }
            done = true;
            changed.notify_all();
        }
        changed.wait(lock, [&] { return done || failed; });
        return done;
    }

private:
    void fail() {
        std::lock_guard lock{mtx};
        failed = true;
        changed.notify_all();
    }

    uint64_t numItems = 0;
    std::atomic<uint64_t> nextItem = 0;
    std::mutex mtx;
    std::condition_variable changed;
    uint64_t numThreads = 0;
    bool done = false;
    bool failed = false;
};

} // namespace processor
} // namespace lbug
