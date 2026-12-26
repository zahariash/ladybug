#include "processor/operator/aggregate/aggregate_spiller.h"

#include <algorithm>
#include <cstring>

#include "common/file_system/virtual_file_system.h"
#include "main/client_context.h"
#include "main/db_config.h"
#include "processor/result/factorized_table.h"
#include "storage/buffer_manager/buffer_manager.h"
#include "storage/buffer_manager/memory_manager.h"

using namespace lbug::common;
using namespace lbug::storage;

namespace lbug {
namespace processor {

static ft_col_offset_t getHashOffset(const FactorizedTableSchema& schema) {
    return schema.getColOffset(schema.getNumColumns() - 1);
}

AggregateSpiller::AggregateSpiller(main::ClientContext* context,
    std::vector<std::optional<Table>> tables)
    : memoryManager{MemoryManager::Get(*context)}, vfs{VirtualFileSystem::GetUnsafe(*context)},
      dbConfig{context->getDBConfig()}, databasePath{context->getDatabasePath()},
      tables{std::move(tables)}, numThreads{context->getMaxNumThreadForExec()},
      numTables{static_cast<uint64_t>(std::ranges::count_if(this->tables,
          [](const auto& table) { return table.has_value(); }))},
      keepsStateOverflow{std::ranges::any_of(this->tables,
          [](const auto& table) { return table && table->keepsStateOverflow; })},
      isSpillable{!context->isInMemory() && numTables > 0}, canSpill{isSpillable},
      distinctTuples(this->tables.size()) {}

uint64_t AggregateSpiller::getNumStateBytesPerValue(const function::AggregateFunction& function,
    const LogicalType& valueType) {
    if (function.stateOverflow && !function.stateOverflow->write) {
        return 0;
    }
    // A list has an element with a pointer to the next one for each value.
    return sizeof(uint8_t*) + LogicalTypeUtils::getRowLayoutSize(valueType);
}

void AggregateSpiller::reset() {
    spilled = false;
    canSpill = isSpillable;
    numQueuedTuples = 0;
    numQueuedBytes = 0;
    numBytesInMemory = 0;
    numBytesOfFinalStates = 0;
    maxBytesPerAppend = 0;
    spilledTables.clear();
    distinctTuples.assign(tables.size(), HyperLogLog{});
    numMergedTuples = 0;
    nextQueueToMerge = NO_QUEUE;
    numRunningMerges = 0;
    nextQueue = 0;
    numSpilledQueues = 0;
    allQueuesSpilled = false;
    hasFailedQueue = false;
    tasks.reset();
}

uint64_t AggregateSpiller::getMaxOverflowOfTable() const {
    if (!isSpillable) {
        return UINT64_MAX;
    }
    const auto poolSize = memoryManager->getBufferManager()->getMemoryLimit();
    return std::max<uint64_t>(poolSize / 8 / numThreads / numTables, 4 * TEMP_PAGE_SIZE);
}

// For the operators that produce the tuples, for example to decompress a column of a Parquet file.
static constexpr uint64_t MEMORY_FOR_INPUT_PER_THREAD = 8 * 1024 * 1024;

// The rest of the pool has to stay free: every thread can fill its tables until it appends them, a
// spill file has buffers, and the operators that produce the tuples need memory too.
uint64_t AggregateSpiller::getMaxMemoryWhileAppending() const {
    const auto poolSize = memoryManager->getBufferManager()->getMemoryLimit();
    const auto reserved = poolSize / 16 + numThreads * MEMORY_FOR_INPUT_PER_THREAD +
                          numTables * numThreads * maxBytesPerAppend +
                          numTables * SpilledTuples::getMemoryForBuffers(*memoryManager);
    return std::max(poolSize - std::min(poolSize, reserved), poolSize / 2);
}

// The memory that merging the queues takes on top of the queued tuples.
uint64_t AggregateSpiller::getMemoryToMergeQueues() {
    // The estimate can be too low by about 30%.
    const auto maxNumDistinctTuples = getNumDistinctTuples() * 13 / 10;
    return std::min(numQueuedTuples.load(), maxNumDistinctTuples) * MAX_SLOT_BYTES_PER_TUPLE +
           numTables * numThreads * 2 * TEMP_PAGE_SIZE + numBytesOfFinalStates;
}

void AggregateSpiller::startIf(uint64_t expectedMemory, uint64_t maxMemory) {
    // Spilling a small aggregate would not help when something else fills the pool.
    if (expectedMemory < maxMemory ||
        numBytesInMemory < memoryManager->getBufferManager()->getMemoryLimit() / 16 ||
        !dbConfig->enableSpillingToDisk) {
        return;
    }
    std::lock_guard lock{mtx};
    if (!canSpill || spilled) {
        return;
    }
    for (const auto& table : tables) {
        spilledTables.push_back(!table ? nullptr :
                                         SpilledTuples::tryCreate(*memoryManager, *vfs,
                                             databasePath, table->schema, table->overflowColumns));
        if (table && !spilledTables.back()) {
            spilledTables.clear();
            canSpill = false;
            return;
        }
    }
    spilled = true;
}

void AggregateSpiller::countDistinct(idx_t tableIdx, const FactorizedTable& table) {
    const auto hashOffset = getHashOffset(*table.getTableSchema());
    HyperLogLog counter;
    for (uint64_t i = 0; i < table.getNumTuples(); i++) {
        hash_t hash = 0;
        memcpy(&hash, table.getTuple(i) + hashOffset, sizeof(hash));
        counter.insertElement(hash);
    }
    std::lock_guard lock{mtx};
    distinctTuples[tableIdx].merge(counter);
}

uint64_t AggregateSpiller::getNumDistinctTuples() {
    std::lock_guard lock{mtx};
    uint64_t numTuples = 0;
    for (const auto& counter : distinctTuples) {
        numTuples += counter.count();
    }
    return numTuples;
}

bool AggregateSpiller::shouldMergeQueues() {
    const auto poolSize = memoryManager->getBufferManager()->getMemoryLimit();
    // Few tuples are not worth the overhead, and the merged ones may take most of the memory.
    if (spilled || keepsStateOverflow || numRunningMerges > 0 || numQueuedBytes < poolSize / 8 ||
        memoryManager->getMemoryInUse() < poolSize / 2) {
        return false;
    }
    // Merged tuples need slots, so that it only frees memory if there are many duplicates.
    return numMergedTuples + numQueuedTuples / 2 > getNumDistinctTuples();
}

void AggregateSpiller::mergeQueuesIfNecessary(uint64_t numQueues,
    const std::function<MergedTuples(uint64_t)>& mergeQueue) {
    if (shouldMergeQueues()) {
        nextQueueToMerge = 0;
    }
    while (nextQueueToMerge < numQueues) {
        numRunningMerges++;
        const auto queueIdx = nextQueueToMerge++;
        if (queueIdx < numQueues) {
            const auto merged = mergeQueue(queueIdx);
            numQueuedTuples -= merged.numTuples;
            numQueuedBytes -= merged.numBytes;
            numBytesInMemory -= merged.numBytesOfDuplicates;
            numMergedTuples += merged.numTuples - merged.numDuplicates;
        }
        numRunningMerges--;
    }
}

bool AggregateSpiller::append(idx_t tableIdx, const FactorizedTable& table) {
    if (tables.empty()) {
        return false;
    }
    const auto numBytes = table.getNumTuples() * table.getTableSchema()->getNumBytesPerTuple();
    const auto overflowBytes = table.getInMemOverflowBuffer()->getMemoryUsage();
    if (numBytes + overflowBytes > maxBytesPerAppend) {
        maxBytesPerAppend = numBytes + overflowBytes;
    }
    if (canSpill && !spilled) {
        startIf(memoryManager->getMemoryInUse(), getMaxMemoryWhileAppending());
    }
    if (spilled) {
        spilledTables[tableIdx]->append(table, table.getNumTuples(),
            getHashOffset(*table.getTableSchema()));
        return true;
    }
    countDistinct(tableIdx, table);
    numQueuedTuples += table.getNumTuples();
    numQueuedBytes += numBytes;
    numBytesInMemory += numBytes + overflowBytes;
    const auto& info = tables[tableIdx];
    if (info && (info->numStateBytesPerTuple > 0 || info->keepsStateOverflow)) {
        numBytesOfFinalStates += table.getNumTuples() * info->numStateBytesPerTuple + overflowBytes;
    }
    return false;
}

void AggregateSpiller::prepareFinalize() {
    if (canSpill && !spilled) {
        const auto poolSize = memoryManager->getBufferManager()->getMemoryLimit();
        startIf(memoryManager->getMemoryInUse() + getMemoryToMergeQueues(),
            poolSize - poolSize / 32);
    }
    for (const auto& table : spilledTables) {
        if (table) {
            // The tuples in memory were appended before spilling started.
            table->beginEarlierTuples();
        }
    }
}

bool AggregateSpiller::spillQueues(uint64_t numQueues,
    const std::function<void(uint64_t)>& spillQueue, const std::function<void()>& afterLastQueue) {
    try {
        for (auto queueIdx = nextQueue++; queueIdx < numQueues; queueIdx = nextQueue++) {
            spillQueue(queueIdx);
            std::lock_guard lock{mtx};
            if (++numSpilledQueues == numQueues) {
                for (const auto& table : spilledTables) {
                    if (table) {
                        table->endEarlierTuples();
                    }
                }
                afterLastQueue();
                allQueuesSpilled = true;
                queueSpilled.notify_all();
            }
        }
    } catch (...) {
        std::lock_guard lock{mtx};
        hasFailedQueue = true;
        queueSpilled.notify_all();
        throw;
    }
    std::unique_lock lock{mtx};
    queueSpilled.wait(lock, [&] { return allQueuesSpilled || hasFailedQueue; });
    return allQueuesSpilled;
}

void AggregateSpiller::createTasks(idx_t beginTable, idx_t endTable, uint64_t extraMemoryPerTuple) {
    std::vector<uint64_t> neededMemory;
    // Even a small partition needs blocks for its slots, tuples and overflow.
    const auto minMemory = numTables * 3 * TEMP_PAGE_SIZE;
    for (auto tableIdx = beginTable; tableIdx < endTable; tableIdx++) {
        const auto* table = spilledTables[tableIdx].get();
        const auto& info = tables[tableIdx];
        const auto memoryPerTuple = MAX_SLOT_BYTES_PER_TUPLE + extraMemoryPerTuple +
                                    (info ? info->numStateBytesPerTuple : 0);
        for (uint64_t i = 0; i < SpilledTuples::NUM_PARTITIONS; i++) {
            const auto numTuples = table ? table->getNumTuples(i) : 0;
            neededMemory.push_back(
                numTuples == 0 ? 0 :
                                 minMemory + table->getNumBytes(i) + numTuples * memoryPerTuple);
        }
    }
    firstTableOfTasks = beginTable;
    endTableOfTasks = endTable;
    // The other half is left to the operators that read the groups.
    const auto poolSize = memoryManager->getBufferManager()->getMemoryLimit();
    const auto freeMemory = poolSize - std::min(poolSize, memoryManager->getMemoryInUse());
    tasks = std::make_unique<MemoryBoundTasks>(std::move(neededMemory), freeMemory / 2);
}

std::optional<AggregateSpiller::Task> AggregateSpiller::startNextTask() {
    const auto taskIdx = tasks->startNext();
    if (!taskIdx) {
        return std::nullopt;
    }
    return Task{static_cast<idx_t>(firstTableOfTasks + *taskIdx / SpilledTuples::NUM_PARTITIONS),
        *taskIdx % SpilledTuples::NUM_PARTITIONS, *taskIdx};
}

void AggregateSpiller::finishTask(const Task& task) {
    if (!tasks->finish(task.taskIdx)) {
        return;
    }
    for (auto tableIdx = firstTableOfTasks; tableIdx < endTableOfTasks; tableIdx++) {
        if (spilledTables[tableIdx]) {
            spilledTables[tableIdx]->close();
        }
    }
}

void AggregateSpiller::close() {
    for (const auto& table : spilledTables) {
        if (table) {
            table->close();
        }
    }
}

} // namespace processor
} // namespace lbug
