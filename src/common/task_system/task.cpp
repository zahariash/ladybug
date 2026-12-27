#include "common/task_system/task.h"

namespace lbug {
namespace common {

bool Task::registerThread() {
    lock_t lck{taskMtx};
    if (!hasExceptionNoLock() && canRegisterNoLock()) {
        numThreadsRegistered++;
        return true;
    }
    return false;
}

bool Task::deRegisterThread() {
    lock_t lck{taskMtx};
    ++numThreadsFinished;
    if (!isCompletedNoLock()) {
        return false;
    }
    // Count the finalizer as one more registered thread: without it the task would already be
    // completed, and the waiting thread could free what finalize() uses. No other thread can
    // register any more, because numThreadsFinished > 0.
    ++numThreadsRegistered;
    return true;
}

void Task::runFinalize() {
    if (hasException()) {
        return;
    }
    try {
        finalize();
    } catch (std::exception& e) {
        setException(std::current_exception());
    }
}

void Task::complete() {
    {
        lock_t lck{taskMtx};
        ++numThreadsFinished;
    }
    cv.notify_all();
}

void Task::deRegisterThreadAndFinalizeTask() {
    if (deRegisterThread()) {
        runFinalize();
        complete();
    }
}

} // namespace common
} // namespace lbug
