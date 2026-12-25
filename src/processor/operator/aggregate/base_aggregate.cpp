#include "processor/operator/aggregate/base_aggregate.h"

#include <thread>

#include "main/client_context.h"
#include "processor/operator/aggregate/aggregate_hash_table.h"
#include "processor/result/spilled_tuples.h"
#include <bit>

using namespace lbug::function;

namespace lbug {
namespace processor {

size_t getNumPartitionsForParallelism(main::ClientContext* context) {
    return context->getMaxNumThreadForExec();
}

BaseAggregateSharedState::BaseAggregateSharedState(
    const std::vector<AggregateFunction>& aggregateFunctions, size_t numPartitions)
    : currentOffset{0}, aggregateFunctions{copyVector(aggregateFunctions)}, numThreads{0},
      // numPartitions - 1 since we want the bit width of the largest value that
      // could be used to index the partitions
      shiftForPartitioning{
          static_cast<uint8_t>(sizeof(common::hash_t) * 8 - std::bit_width(numPartitions - 1))},
      readyForFinalization{false} {}

void BaseAggregate::initLocalStateInternal(ResultSet* resultSet, ExecutionContext* /*context*/) {
    aggInputs.clear();
    for (auto& info : aggInfos) {
        auto aggregateInput = AggregateInput();
        if (info.aggVectorPos.dataChunkPos == INVALID_DATA_CHUNK_POS) {
            aggregateInput.aggregateVector = nullptr;
        } else {
            aggregateInput.aggregateVector = resultSet->getValueVector(info.aggVectorPos).get();
        }
        for (auto dataChunkPos : info.multiplicityChunksPos) {
            aggregateInput.multiplicityChunks.push_back(
                resultSet->getDataChunk(dataChunkPos).get());
        }
        aggInputs.push_back(std::move(aggregateInput));
    }
}

void BaseAggregateSharedState::HashTableQueue::clear() {
    mergedBlocks.clear();
    delete headBlock.exchange(nullptr);
    TupleBlock* block = nullptr;
    while (queuedTuples.pop(block)) {
        delete block;
    }
}

void BaseAggregateSharedState::HashTableQueue::appendTuple(std::span<uint8_t> tuple) {
    DASSERT(tuple.size() == tableSchema.getNumBytesPerTuple());
    while (true) {
        auto* block = headBlock.load();
        if (block == nullptr) {
            std::lock_guard lock{firstBlockMtx};
            if (headBlock.load() == nullptr) {
                headBlock.store(new TupleBlock(memoryManager, tableSchema.copy()));
            }
            continue;
        }
        auto posToWrite = block->numTuplesReserved++;
        if (posToWrite < block->capacity) {
            memcpy(block->table->getTuple(posToWrite), tuple.data(), tuple.size());
            block->numTuplesWritten++;
            return;
        }
        // No more space in the block, allocate and replace it
        auto* newBlock = new TupleBlock(memoryManager, tableSchema.copy());
        if (headBlock.compare_exchange_strong(block, newBlock)) {
            // TODO(bmwinger): if the queuedTuples has at least a certain size (benchmark to see
            // if there's a benefit to waiting for multiple blocks) then cycle through the queue
            // and flush any blocks which have been fully written
            queuedTuples.push(block);
        } else {
            // If the block was replaced by another thread, discard the block we created and try
            // again with the block allocated by the other thread
            delete newBlock;
        }
    }
}

void BaseAggregateSharedState::HashTableQueue::mergeFullBlocksInto(AggregateHashTable& hashTable,
    AggregateSpiller::MergedTuples& merged) {
    const auto numGroups = hashTable.getNumEntries();
    const auto numBytesPerTuple = tableSchema.getNumBytesPerTuple();
    uint64_t numTuples = 0;
    TupleBlock* block = nullptr;
    // Other threads can add blocks faster than this one merges them.
    for (auto i = queuedTuples.approxSize(); i > 0 && queuedTuples.pop(block); i--) {
        mergedBlocks.emplace_back(block);
        while (block->numTuplesWritten < block->capacity) {
            std::this_thread::yield();
        }
        numTuples += block->capacity;
        hashTable.merge(std::move(*block->table));
        block->table.reset();
    }
    const auto numDuplicates = numTuples - (hashTable.getNumEntries() - numGroups);
    merged.numTuples += numTuples;
    merged.numBytes += numTuples * numBytesPerTuple;
    merged.numDuplicates += numDuplicates;
    merged.numBytesOfDuplicates += numDuplicates * numBytesPerTuple;
}

void BaseAggregateSharedState::HashTableQueue::mergeInto(AggregateHashTable& hashTable) {
    mergedBlocks.clear();
    TupleBlock* partitionToMerge = nullptr;
    auto headBlock = this->headBlock.load();
    while (queuedTuples.pop(partitionToMerge)) {
        DASSERT(partitionToMerge->numTuplesWritten == partitionToMerge->capacity);
        hashTable.merge(std::move(*partitionToMerge->table));
        delete partitionToMerge;
    }
    if (headBlock != nullptr && headBlock->numTuplesWritten > 0) {
        headBlock->table->resize(headBlock->numTuplesWritten);
        hashTable.merge(std::move(*headBlock->table));
    }
    delete headBlock;
    this->headBlock = nullptr;
}

void BaseAggregateSharedState::HashTableQueue::spillInto(SpilledTuples& spilledTuples,
    const AggregateHashTable* mergedTuples) {
    mergedBlocks.clear();
    const auto hashOffset = tableSchema.getColOffset(tableSchema.getNumColumns() - 1);
    if (mergedTuples) {
        const auto& table = *mergedTuples->getFactorizedTable();
        spilledTuples.append(table, table.getNumTuples(), hashOffset);
    }
    TupleBlock* block = nullptr;
    while (queuedTuples.pop(block)) {
        const std::unique_ptr<TupleBlock> owner{block};
        spilledTuples.append(*block->table, block->numTuplesWritten, hashOffset);
    }
    const std::unique_ptr<TupleBlock> head{headBlock.exchange(nullptr)};
    if (head) {
        spilledTuples.append(*head->table, head->numTuplesWritten, hashOffset);
    }
}

} // namespace processor
} // namespace lbug
