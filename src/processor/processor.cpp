#include "processor/processor.h"

#include <unordered_set>
#include <vector>

#include "common/task_system/progress_bar.h"
#include "common/usdt.h"
#include "main/client_context.h"
#include "main/query_result.h"
#include "processor/operator/sink.h"
#include "processor/physical_plan.h"
#include "processor/processor_task.h"
#include "processor/result/result_set.h"

using namespace lbug::common;
using namespace lbug::storage;

namespace lbug {
namespace processor {

namespace {

void narrowSingleMorselScan(Task* task) {
    if (auto* processorTask = dynamic_cast<ProcessorTask*>(task)) {
        processorTask->narrowToSingleMorselSource();
    }
}

// ~ResultSetPool takes mtx, so a pool found in this set while holding mtx stays alive, and so
// does its database's MemoryManager, which is destroyed after the pool. Lock order: mtx, then
// ResultSetPool::mtx and the MemoryManager locks taken when a ResultSet is freed; nothing takes
// mtx while holding those. Never destroyed, because threads can exit after static destructors
// have run.
struct OpenPools {
    std::mutex mtx;
    std::unordered_set<ResultSetPool*> pools;
};

OpenPools& openPools() {
    static auto* instance = new OpenPools();
    return *instance;
}

// Trivially destructible, so it can still be read after threadExitHook is destroyed: a query that
// runs later on the exiting thread keeps its entry until the database closes.
thread_local bool threadExitHookDone = false;

// A closed pool's address can belong to a newer pool by the time the thread exits. Releasing the
// exiting thread's entry there is still correct, since no live thread shares its id.
struct ThreadExitHook {
    std::vector<ResultSetPool*> pools;

    ~ThreadExitHook() {
        threadExitHookDone = true;
        if (pools.empty()) {
            return;
        }
        auto& open = openPools();
        std::lock_guard lock{open.mtx};
        for (auto* pool : pools) {
            if (open.pools.contains(pool)) {
                pool->releaseThread(std::this_thread::get_id());
            }
        }
    }
};

thread_local ThreadExitHook threadExitHook;

void releaseOnThreadExit(ResultSetPool* pool) {
    if (threadExitHookDone) {
        return;
    }
    auto& open = openPools();
    std::lock_guard lock{open.mtx};
    std::erase_if(threadExitHook.pools,
        [&](auto* other) { return other == pool || !open.pools.contains(other); });
    threadExitHook.pools.push_back(pool);
}

} // namespace

ResultSetPool::ResultSetPool() {
    auto& open = openPools();
    std::lock_guard lock{open.mtx};
    open.pools.insert(this);
}

ResultSetPool::~ResultSetPool() {
    auto& open = openPools();
    std::lock_guard lock{open.mtx};
    open.pools.erase(this);
}

void ResultSetPool::releaseThread(std::thread::id threadID) {
    // Declared before the lock, so the ResultSet is freed after unlocking.
    decltype(entries)::node_type released;
    std::lock_guard lock{mtx};
    released = entries.extract(threadID);
}

std::shared_ptr<ResultSet> ResultSetPool::getOrCreate(ResultSetDescriptor* descriptor,
    MemoryManager* memoryManager) {
    const auto threadID = std::this_thread::get_id();
    std::shared_ptr<ResultSet> reusable;
    bool firstOnThread = false;
    {
        std::lock_guard lock{mtx};
        auto it = entries.find(threadID);
        if (it == entries.end()) {
            firstOnThread = true;
        } else if (it->second.descriptorID == descriptor->id) {
            reusable = it->second.resultSet;
        }
    }
    if (reusable) {
        // Same prepared statement on this thread: reuse the allocation. Only this thread touches
        // its slot's ResultSet, so the reset happens after the lock is released.
        reusable->resetForReuse();
        return reusable;
    }
    // Registered before the entry is added, so a failed registration leaves no entry behind. Only
    // this thread adds or removes its own entry, so none can appear in between.
    if (firstOnThread) {
        releaseOnThreadExit(this);
    }
    // First time on this thread, or a different prepared statement: allocate fresh outside the
    // lock, then swap it in and release the previous ResultSet after unlocking.
    auto resultSet = std::make_shared<ResultSet>(descriptor, memoryManager);
    std::shared_ptr<ResultSet> previous;
    {
        std::lock_guard lock{mtx};
        auto& entry = entries[threadID];
        previous = std::move(entry.resultSet);
        entry.resultSet = resultSet;
        entry.descriptorID = descriptor->id;
    }
    return resultSet;
}

#if defined(__APPLE__)
QueryProcessor::QueryProcessor(uint64_t numThreads, uint32_t threadQos) {
    taskScheduler = std::make_unique<TaskScheduler>(numThreads, threadQos);
}
#else
QueryProcessor::QueryProcessor(uint64_t numThreads) {
    taskScheduler = std::make_unique<TaskScheduler>(numThreads);
}
#endif

std::unique_ptr<main::QueryResult> QueryProcessor::execute(PhysicalPlan* physicalPlan,
    ExecutionContext* context) {
    context->clientContext->registerQueryStart();
    struct Guard {
        main::ClientContext* ctx;
        ~Guard() { ctx->registerQueryEnd(); }
    } guard{context->clientContext};
    // USDT query_start/query_end bracket whole-query execution, mirroring the
    // WallClockTime span PROFILE reports on the root operator. RAII so the end
    // probe still fires if execution throws.
    struct USDTQueryGuard {
        uint64_t queryID;
        explicit USDTQueryGuard(uint64_t queryID) : queryID{queryID} {
            LBUG_USDT_QUERY_START(queryID);
        }
        ~USDTQueryGuard() { LBUG_USDT_QUERY_END(queryID); }
    } usdtGuard{context->queryID};
    auto lastOperator = physicalPlan->lastOperator.get();
    // The root pipeline(task) consists of operators and its prevOperator only, because we
    // expect to have linear plans. For binary operators, e.g., HashJoin, we  keep probe and its
    // prevOperator in the same pipeline, and decompose build and its prevOperator into another
    // one.
    auto sink = lastOperator->ptrCast<Sink>();
    auto task = std::make_shared<ProcessorTask>(sink, context);
    for (auto i = (int64_t)sink->getNumChildren() - 1; i >= 0; --i) {
        decomposePlanIntoTask(sink->getChild(i), task.get(), context);
    }
    initTask(task.get());
    auto progressBar = ProgressBar::Get(*context->clientContext);
    progressBar->startProgress(context->queryID);
    taskScheduler->scheduleTaskAndWaitOrError(task, context, false, narrowSingleMorselScan);
    progressBar->endProgress(context->queryID);
    return sink->getQueryResult();
}

void QueryProcessor::decomposePlanIntoTask(PhysicalOperator* op, Task* task,
    ExecutionContext* context) {
    if (op->isSource()) {
        ProgressBar::Get(*context->clientContext)->addPipeline();
    }
    if (op->isSink()) {
        auto childTask = std::make_unique<ProcessorTask>(dynamic_cast_checked<Sink*>(op), context);
        for (auto i = (int64_t)op->getNumChildren() - 1; i >= 0; --i) {
            decomposePlanIntoTask(op->getChild(i), childTask.get(), context);
        }
        task->addChildTask(std::move(childTask));
    } else {
        // Schedule the right most side (e.g., build side of the hash join) first.
        for (auto i = (int64_t)op->getNumChildren() - 1; i >= 0; --i) {
            decomposePlanIntoTask(op->getChild(i), task, context);
        }
    }
}

void QueryProcessor::initTask(Task* task) {
    auto processorTask = dynamic_cast_checked<ProcessorTask*>(task);
    PhysicalOperator* op = processorTask->sink;
    while (!op->isSource()) {
        if (!op->isParallel()) {
            task->setSingleThreadedTask();
        }
        op = op->getChild(0);
    }
    if (!op->isParallel()) {
        task->setSingleThreadedTask();
    }
    for (auto& child : task->children) {
        initTask(child.get());
    }
}

} // namespace processor
} // namespace lbug
