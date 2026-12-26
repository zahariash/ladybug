#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "function/aggregate_function.h"
#include "processor/result/factorized_table_schema.h"
#include "processor/result/memory_bound_tasks.h"
#include "processor/result/spilled_tuples.h"
#include "storage/stats/hyperloglog.h"

namespace lbug {
namespace main {
class ClientContext;
struct DBConfig;
} // namespace main

namespace processor {
class FactorizedTable;

// Keeps an aggregate within the buffer pool. The queued tuples are merged early when many of them
// are duplicates, and all tuples are moved to disk if that is not enough. Shares out the work on
// both among the threads.
class AggregateSpiller {
public:
    // Memory for the hash slots of a tuple: a table grows by 1.5 when it has less than 1.5 slots of
    // 8 bytes for each.
    static constexpr uint64_t MAX_SLOT_BYTES_PER_TUPLE = 18;

    // Tuples of one kind, which are in the same file. The last column is the hash.
    struct Table {
        FactorizedTableSchema schema;
        std::vector<SpilledTuples::OverflowColumn> overflowColumns;
        // The aggregate states have overflow, e.g. lists. Merging tuples does not free it, and
        // it is needed twice while merging or the next operator copies it.
        bool keepsStateOverflow = false;
        // What the final aggregate states take for each tuple outside of their row, e.g. in lists.
        // The overflow of the tuple itself comes on top.
        uint64_t numStateBytesPerTuple = 0;
    };
    // For Table::numStateBytesPerTuple of the distinct values of a function.
    static uint64_t getNumStateBytesPerValue(const function::AggregateFunction& function,
        const common::LogicalType& valueType);

    struct Task {
        common::idx_t tableIdx;
        uint64_t partitionIdx;
        common::idx_t taskIdx;
    };

    // An aggregate without tables is neither merged early nor spilled. A table can be unset, so
    // that the indexes of the others match those of the aggregate functions.
    AggregateSpiller(main::ClientContext* context, std::vector<std::optional<Table>> tables);

    bool isSpilled() const { return spilled; }
    // The overflow that a table of a thread can have before it should be appended.
    uint64_t getMaxOverflowOfTable() const;

    struct MergedTuples {
        uint64_t numTuples = 0;
        uint64_t numBytes = 0;
        uint64_t numDuplicates = 0;
        uint64_t numBytesOfDuplicates = 0;
    };
    // Lets the calling threads merge the queued tuples if memory runs short. Tuples can be appended
    // meanwhile.
    void mergeQueuesIfNecessary(uint64_t numQueues,
        const std::function<MergedTuples(uint64_t)>& mergeQueue);

    // Writes the tuples to disk if the aggregate is spilled or has to be from now on. Returns false
    // if the caller has to keep them.
    bool append(common::idx_t tableIdx, const FactorizedTable& table);

    // Has to be called once all tuples are appended. Decides whether tuples in memory can stay.
    void prepareFinalize();

    // Lets every thread write queues with tuples in memory to disk. Returns when all are written
    // and one thread has called afterLastQueue. Returns false if another thread has failed.
    bool spillQueues(uint64_t numQueues, const std::function<void(uint64_t)>& spillQueue,
        const std::function<void()>& afterLastQueue);

    // Creates a task for each partition of the tables in [beginTable, endTable).
    void createTasks(common::idx_t beginTable, common::idx_t endTable,
        uint64_t extraMemoryPerTuple);
    // Returns nothing if the thread should stop, see MemoryBoundTasks.
    std::optional<Task> startNextTask();
    // Frees the disk space of the tables after the last task.
    void finishTask(const Task& task);
    // Frees the disk space. A cached plan keeps this object after the query.
    void close();
    double getProgress() const { return tasks->getProgress(); }

    SpilledTuples& getTuples(common::idx_t tableIdx) { return *spilledTables[tableIdx]; }

    void reset();

private:
    void startIf(uint64_t expectedMemory, uint64_t maxMemory);
    uint64_t getMaxMemoryWhileAppending() const;
    uint64_t getMemoryToMergeQueues();
    void countDistinct(common::idx_t tableIdx, const FactorizedTable& table);
    // An estimate for the number of tuples if all duplicates were merged.
    uint64_t getNumDistinctTuples();
    bool shouldMergeQueues();

private:
    static constexpr uint64_t NO_QUEUE = UINT64_MAX / 2;

    storage::MemoryManager* memoryManager;
    common::VirtualFileSystem* vfs;
    const main::DBConfig* dbConfig;
    std::string databasePath;
    std::vector<std::optional<Table>> tables;
    const uint64_t numThreads;
    // Without those that are unset.
    const uint64_t numTables;
    const bool keepsStateOverflow;

    const bool isSpillable;
    std::atomic<bool> canSpill;
    std::atomic<bool> spilled = false;
    std::atomic<uint64_t> numQueuedTuples = 0;
    std::atomic<uint64_t> numQueuedBytes = 0;
    std::atomic<uint64_t> numBytesInMemory = 0;
    std::atomic<uint64_t> numBytesOfFinalStates = 0;
    std::atomic<uint64_t> maxBytesPerAppend = 0;
    std::mutex mtx;
    std::vector<std::unique_ptr<SpilledTuples>> spilledTables;

    std::vector<storage::HyperLogLog> distinctTuples;
    std::atomic<uint64_t> numMergedTuples = 0;
    std::atomic<uint64_t> nextQueueToMerge = NO_QUEUE;
    std::atomic<uint64_t> numRunningMerges = 0;

    std::atomic<uint64_t> nextQueue = 0;
    uint64_t numSpilledQueues = 0;
    bool allQueuesSpilled = false;
    bool hasFailedQueue = false;
    std::condition_variable queueSpilled;

    std::unique_ptr<MemoryBoundTasks> tasks;
    common::idx_t firstTableOfTasks = 0;
    common::idx_t endTableOfTasks = 0;
};

} // namespace processor
} // namespace lbug
