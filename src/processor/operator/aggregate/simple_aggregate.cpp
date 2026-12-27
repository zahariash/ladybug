#include "processor/operator/aggregate/simple_aggregate.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "binder/expression/expression_util.h"
#include "common/data_chunk/data_chunk_state.h"
#include "common/exception/interrupt.h"
#include "common/in_mem_overflow_buffer.h"
#include "common/system_config.h"
#include "common/types/types.h"
#include "common/vector/row_overflow.h"
#include "common/vector/value_vector.h"
#include "function/aggregate_function.h"
#include "main/client_context.h"
#include "processor/execution_context.h"
#include "processor/operator/aggregate/aggregate_hash_table.h"
#include "processor/operator/aggregate/aggregate_input.h"
#include "processor/operator/aggregate/base_aggregate.h"
#include "processor/result/factorized_table.h"
#include "processor/result/factorized_table_schema.h"
#include "storage/buffer_manager/memory_manager.h"

using namespace lbug::common;
using namespace lbug::function;

namespace lbug {
namespace processor {

std::string SimpleAggregatePrintInfo::toString() const {
    std::string result = "";
    result += "Aggregate: ";
    result += binder::ExpressionUtil::toString(aggregates);
    return result;
}

static bool isAnyFunctionDistinct(const std::vector<AggregateFunction>& functions) {
    return std::any_of(functions.begin(), functions.end(),
        [&](auto& func) { return func.isDistinct; });
}

// The distinct values of each function. Empty if they cannot be spilled.
static std::vector<std::optional<AggregateSpiller::Table>> getTablesToSpill(
    const std::vector<AggregateFunction>& functions, const std::vector<AggregateInfo>& aggInfos) {
    std::vector<std::optional<AggregateSpiller::Table>> tables;
    for (auto i = 0u; i < functions.size(); i++) {
        if (!functions[i].isDistinct) {
            tables.emplace_back();
            continue;
        }
        if (!RowOverflow::isSupported(aggInfos[i].inputType)) {
            return {};
        }
        std::vector<LogicalType> columnTypes;
        columnTypes.push_back(aggInfos[i].inputType.copy());
        AggregateSpiller::Table table{AggregateHashTableUtils::getTableSchemaForKeys(
                                          std::vector<LogicalType>{}, aggInfos[i].inputType),
            {}};
        table.numStateBytesPerTuple =
            AggregateSpiller::getNumStateBytesPerValue(functions[i], aggInfos[i].inputType);
        SpilledTuples::addOverflowColumns(table.schema, columnTypes, table.overflowColumns);
        tables.push_back(std::move(table));
    }
    return tables;
}

SimpleAggregateSharedState::SimpleAggregateSharedState(main::ClientContext* context,
    const std::vector<AggregateFunction>& aggregateFunctions,
    const std::vector<AggregateInfo>& aggInfos)
    : BaseAggregateSharedState{aggregateFunctions,
          // Only distinct functions need partitioning
          getNumPartitionsForParallelism(context)},
      memoryManager{storage::MemoryManager::Get(*context)},
      hasDistinct{isAnyFunctionDistinct(aggregateFunctions)},
      globalPartitions{hasDistinct ? getNumPartitionsForParallelism(context) : 0},
      spiller{context, hasDistinct ? getTablesToSpill(aggregateFunctions, aggInfos) :
                                     std::vector<std::optional<AggregateSpiller::Table>>{}},
      aggregateOverflowBuffer{storage::MemoryManager::Get(*context)} {
    for (const auto& info : aggInfos) {
        inputTypes.push_back(info.inputType.copy());
    }
    for (size_t funcIdx = 0; funcIdx < this->aggregateFunctions.size(); funcIdx++) {
        auto& aggregateFunction = this->aggregateFunctions[funcIdx];
        globalAggregateStates.push_back(aggregateFunction.createInitialNullAggregateState());
        partitioningData.emplace_back(this, funcIdx);
        if (aggregateFunction.isDistinct) {
            auto schema = AggregateHashTableUtils::getTableSchemaForKeys(std::vector<LogicalType>{},
                aggInfos[funcIdx].inputType);
            for (auto& partition : globalPartitions) {
                partition.distinctTables.emplace_back(Partition::DistinctData{
                    std::make_unique<HashTableQueue>(memoryManager, schema.copy()),
                    aggregateFunction.createInitialNullAggregateState(), nullptr /*values*/});
            }
        } else {
            for (auto& partition : globalPartitions) {
                partition.distinctTables.emplace_back();
            }
        }
    }
}

void SimpleAggregateSharedState::combineAggregateStates(
    const std::vector<std::unique_ptr<AggregateState>>& localAggregateStates,
    common::InMemOverflowBuffer&& localOverflowBuffer) {
    DASSERT(localAggregateStates.size() == globalAggregateStates.size());
    std::unique_lock lck{mtx};
    for (auto i = 0u; i < aggregateFunctions.size(); ++i) {
        // Distinct functions will be combined accross the partitions in
        // finalizeAggregateStates
        aggregateOverflowBuffer.merge(localOverflowBuffer);
        if (!aggregateFunctions[i].isDistinct) {
            aggregateFunctions[i].combineState(
                reinterpret_cast<uint8_t*>(globalAggregateStates[i].get()),
                reinterpret_cast<uint8_t*>(localAggregateStates[i].get()),
                &aggregateOverflowBuffer);
        }
    }
}

void SimpleAggregateSharedState::finalizeAggregateStates() {
    std::unique_lock lck{mtx};
    for (auto i = 0u; i < aggregateFunctions.size(); ++i) {
        if (aggregateFunctions[i].isDistinct) {
            for (auto& partition : globalPartitions) {
                aggregateFunctions[i].combineState(reinterpret_cast<uint8_t*>(getAggregateState(i)),
                    reinterpret_cast<uint8_t*>(partition.distinctTables[i].state.get()),
                    &aggregateOverflowBuffer);
            }
        }
        aggregateFunctions[i].finalizeState(
            reinterpret_cast<uint8_t*>(globalAggregateStates[i].get()));
    }
}

void SimpleAggregateSharedState::resetForReuse() {
    // A cached physical plan aliases this state across executions of the operator tree, so the
    // scan cursor and the accumulated aggregate states must be re-armed before each execution.
    std::unique_lock lck{mtx};
    currentOffset.store(0);
    readyForFinalization = false;
    clearOverflow();
    aggregateOverflowBuffer.resetBuffer();
    spiller.reset();
    for (size_t i = 0; i < aggregateFunctions.size(); ++i) {
        globalAggregateStates[i] = aggregateFunctions[i].createInitialNullAggregateState();
    }
    if (!hasDistinct) {
        return;
    }
    // finalizePartitions folded the previous execution's distinct values into the partition
    // states; start them again from the initial state, and drop tuples left by an execution that
    // stopped before finalizing.
    for (auto& partition : globalPartitions) {
        for (size_t funcIdx = 0; funcIdx < aggregateFunctions.size(); funcIdx++) {
            auto& aggregateFunction = aggregateFunctions[funcIdx];
            if (!aggregateFunction.isDistinct) {
                continue;
            }
            auto& distinctData = partition.distinctTables[funcIdx];
            distinctData.queue->clear();
            distinctData.values.reset();
            distinctData.state = aggregateFunction.createInitialNullAggregateState();
        }
        partition.finalized = false;
    }
}

std::pair<uint64_t, uint64_t> SimpleAggregateSharedState::getNextRangeToRead() {
    std::unique_lock lck{mtx};
    if (currentOffset >= 1) {
        return std::make_pair(currentOffset.load(), currentOffset.load());
    }
    auto startOffset = currentOffset.load();
    currentOffset++;
    return std::make_pair(startOffset, currentOffset.load());
}

static std::unique_ptr<AggregateHashTable> createDistinctValuesTable(
    storage::MemoryManager& memoryManager, const LogicalType& valueType) {
    std::vector<LogicalType> keyTypes;
    keyTypes.push_back(valueType.copy());
    return std::make_unique<AggregateHashTable>(memoryManager, std::move(keyTypes),
        std::vector<LogicalType>{} /*payloadTypes*/, std::vector<AggregateFunction>{},
        std::vector<LogicalType>{}, 0,
        AggregateHashTableUtils::getTableSchemaForKeys(std::vector<LogicalType>{}, valueType));
}

AggregateSpiller::MergedTuples SimpleAggregateSharedState::mergeQueues(uint64_t partitionIdx) {
    auto& partition = globalPartitions[partitionIdx];
    std::lock_guard lock{partition.mtx};
    AggregateSpiller::MergedTuples merged;
    for (auto i = 0u; i < partition.distinctTables.size(); i++) {
        auto& [queue, state, values] = partition.distinctTables[i];
        if (!queue) {
            continue;
        }
        if (!values) {
            values = createDistinctValuesTable(*memoryManager, inputTypes[i]);
        }
        queue->mergeFullBlocksInto(*values, merged);
    }
    return merged;
}

void SimpleAggregateSharedState::SimpleAggregatePartitioningData::appendTuples(
    const FactorizedTable& factorizedTable, ft_col_offset_t hashOffset) {
    DASSERT(sharedState->globalPartitions.size() > 0);
    auto numBytesPerTuple = factorizedTable.getTableSchema()->getNumBytesPerTuple();
    for (ft_tuple_idx_t tupleIdx = 0; tupleIdx < factorizedTable.getNumTuples(); tupleIdx++) {
        auto tuple = factorizedTable.getTuple(tupleIdx);
        // Tuples are packed without alignment padding; use memcpy for the hash load.
        common::hash_t hash;
        memcpy(&hash, tuple + hashOffset, sizeof(common::hash_t));
        // shiftForPartitioning is 64 with a single partition; shifting by 64 is UB.
        const auto partitionIdx =
            sharedState->shiftForPartitioning >= 64 ?
                0 :
                (hash >> sharedState->shiftForPartitioning) % sharedState->globalPartitions.size();
        auto& partition = sharedState->globalPartitions[partitionIdx];
        partition.distinctTables[functionIdx].queue->appendTuple(
            std::span(tuple, numBytesPerTuple));
    }
}

void SimpleAggregateSharedState::SimpleAggregatePartitioningData::appendTable(
    FactorizedTable& table, ft_col_offset_t hashOffset) {
    sharedState->spiller.mergeQueuesIfNecessary(sharedState->globalPartitions.size(),
        [&](uint64_t partitionIdx) { return sharedState->mergeQueues(partitionIdx); });
    if (!sharedState->spiller.append(functionIdx, table)) {
        AggregatePartitioningData::appendTable(table, hashOffset);
    }
}

// LCOV_EXCL_START
void SimpleAggregateSharedState::SimpleAggregatePartitioningData::appendDistinctTuple(size_t,
    std::span<uint8_t>, common::hash_t) {
    UNREACHABLE_CODE;
}
// LCOV_EXCL_END

void SimpleAggregateSharedState::SimpleAggregatePartitioningData::appendOverflow(
    common::InMemOverflowBuffer&& overflowBuffer) {
    sharedState->overflow.push(
        std::make_unique<common::InMemOverflowBuffer>(std::move(overflowBuffer)));
}

static void updateStateWithValues(const AggregateFunction& function, AggregateState& state,
    const AggregateHashTable& values, const LogicalType& valueType,
    storage::MemoryManager& memoryManager, InMemOverflowBuffer& overflowBuffer) {
    ValueVector aggregateVector(valueType.copy(), &memoryManager,
        std::make_shared<DataChunkState>());
    const auto* ft = values.getFactorizedTable();
    ft_tuple_idx_t startTupleIdx = 0;
    ft_tuple_idx_t numTuplesToScan =
        std::min(DEFAULT_VECTOR_CAPACITY, ft->getNumTuples() - startTupleIdx);
    std::array<uint32_t, 1> colIdxToScan = {0};
    std::array<ValueVector*, 1> vectors = {&aggregateVector};
    while (numTuplesToScan > 0) {
        ft->scan(vectors, startTupleIdx, numTuplesToScan, colIdxToScan);
        function.updateAllState(reinterpret_cast<uint8_t*>(&state), &aggregateVector,
            1 /*multiplicity*/, &overflowBuffer);
        startTupleIdx += numTuplesToScan;
        numTuplesToScan = std::min(DEFAULT_VECTOR_CAPACITY, ft->getNumTuples() - startTupleIdx);
    }
}

void SimpleAggregateSharedState::finalizeSpilledPartitions(const main::ClientContext& context,
    InMemOverflowBuffer& localOverflowBuffer) {
    const auto spillQueues = [&](uint64_t partitionIdx) {
        auto& distinctTables = globalPartitions[partitionIdx].distinctTables;
        for (auto i = 0u; i < distinctTables.size(); i++) {
            auto& [queue, state, values] = distinctTables[i];
            if (queue) {
                queue->spillInto(spiller.getTuples(i), values.get());
                values.reset();
            }
        }
    };
    const auto createTasks = [&] {
        clearOverflow();
        spiller.createTasks(0, aggregateFunctions.size(), 0 /*extraMemoryPerTuple*/);
    };
    if (!spiller.spillQueues(globalPartitions.size(), spillQueues, createTasks)) {
        return;
    }
    while (const auto task = spiller.startNextTask()) {
        if (context.interrupted()) {
            throw InterruptException{};
        }
        const auto& function = aggregateFunctions[task->tableIdx];
        const auto& valueType = inputTypes[task->tableIdx];
        const auto state = function.createInitialNullAggregateState();
        {
            const auto values = createDistinctValuesTable(*memoryManager, valueType);
            auto* valuesOverflow = values->getFactorizedTable()->getInMemOverflowBuffer();
            spiller.getTuples(task->tableIdx)
                .read(
                    task->partitionIdx,
                    [&](uint64_t numBytes) { return valuesOverflow->allocateSpace(numBytes); },
                    [&](FactorizedTable&& batch) { values->merge(std::move(batch)); });
            updateStateWithValues(function, *state, *values, valueType, *memoryManager,
                localOverflowBuffer);
        }
        spiller.finishTask(*task);
        std::unique_lock lck{mtx};
        // Other threads use the combined state, also after this one has failed.
        aggregateOverflowBuffer.merge(localOverflowBuffer);
        function.combineState(reinterpret_cast<uint8_t*>(getAggregateState(task->tableIdx)),
            reinterpret_cast<uint8_t*>(state.get()), &aggregateOverflowBuffer);
    }
}

void SimpleAggregateSharedState::finalizePartitions(const main::ClientContext& context) {
    if (!hasDistinct) {
        return;
    }
    InMemOverflowBuffer localOverflowBuffer(memoryManager);
    if (spiller.isSpilled()) {
        finalizeSpilledPartitions(context, localOverflowBuffer);
    } else {
        BaseAggregateSharedState::finalizePartitions(globalPartitions, [&](auto& partition) {
            for (size_t i = 0; i < partition.distinctTables.size(); i++) {
                if (!aggregateFunctions[i].isDistinct) {
                    continue;
                }
                auto& [queue, state, values] = partition.distinctTables[i];
                // A partition whose queue received no values keeps its initial state.
                if (queue->empty() && !values) {
                    continue;
                }
                if (!values) {
                    values = createDistinctValuesTable(*memoryManager, inputTypes[i]);
                }
                queue->mergeInto(*values);
                updateStateWithValues(aggregateFunctions[i], *state, *values, inputTypes[i],
                    *memoryManager, localOverflowBuffer);
                values.reset();
            }
        });
    }
    {
        std::unique_lock lck{mtx};
        aggregateOverflowBuffer.merge(localOverflowBuffer);
    }
}

void SimpleAggregate::initLocalStateInternal(ResultSet* resultSet, ExecutionContext* context) {
    localAggregateStates.clear();
    distinctHashTables.clear();
    BaseAggregate::initLocalStateInternal(resultSet, context);
    for (auto& func : aggregateFunctions) {
        localAggregateStates.push_back(func.createInitialNullAggregateState());
        distinctHashTables.emplace_back();
    }
}

std::unique_ptr<PartitioningAggregateHashTable> SimpleAggregate::createDistinctHashTable(
    size_t funcIdx, storage::MemoryManager& memoryManager) {
    std::vector<LogicalType> keyTypes;
    keyTypes.push_back(aggInfos[funcIdx].inputType.copy());
    return std::make_unique<PartitioningAggregateHashTable>(
        &getSharedState().partitioningData[funcIdx], memoryManager, std::move(keyTypes),
        std::vector<LogicalType>{} /* empty payload*/, std::vector<function::AggregateFunction>{},
        std::vector<LogicalType>{} /*empty distinct keys*/,
        AggregateHashTableUtils::getTableSchemaForKeys(std::vector<LogicalType>{},
            aggInfos[funcIdx].inputType));
}

void SimpleAggregate::finalizeInternal(ExecutionContext* context) {
    BaseAggregate::finalizeInternal(context);
    getSharedState().prepareFinalize();
}

void SimpleAggregate::executeInternal(ExecutionContext* context) {
    auto* memoryManager = storage::MemoryManager::Get(*context->clientContext);
    InMemOverflowBuffer localOverflowBuffer(memoryManager);
    while (children[0]->getNextTuple(context)) {
        for (auto i = 0u; i < aggregateFunctions.size(); i++) {
            auto aggregateFunction = &aggregateFunctions[i];
            if (aggregateFunction->isFunctionDistinct()) {
                if (!distinctHashTables[i]) {
                    distinctHashTables[i] = createDistinctHashTable(i, *memoryManager);
                }
                // Just add distinct value to the hash table. We'll calculate the aggregate state
                // once it's been merged into the shared state
                distinctHashTables[i]->appendDistinct(std::vector<ValueVector*>{},
                    aggInputs[i].aggregateVector, aggInputs[i].aggregateVector->state.get());
            } else {
                computeAggregate(aggregateFunction, &aggInputs[i], localAggregateStates[i].get(),
                    localOverflowBuffer);
            }
        }
    }
    if (getSharedState().hasDistinct) {
        for (auto& hashTable : distinctHashTables) {
            if (hashTable) {
                hashTable->mergeIfFull(0 /*tuplesToAdd*/, true /*mergeAll*/);
            }
        }
    }
    getSharedState().combineAggregateStates(localAggregateStates, std::move(localOverflowBuffer));
}

void SimpleAggregate::computeAggregate(function::AggregateFunction* function, AggregateInput* input,
    function::AggregateState* state, common::InMemOverflowBuffer& overflowBuffer) {
    auto multiplicity = resultSet->multiplicity;
    for (auto dataChunk : input->multiplicityChunks) {
        multiplicity *= dataChunk->state->getSelVector().getSelSize();
    }
    if (input->aggregateVector && input->aggregateVector->state->isFlat()) {
        auto pos = input->aggregateVector->state->getSelVector()[0];
        if (!input->aggregateVector->isNull(pos)) {
            function->updatePosState((uint8_t*)state, input->aggregateVector, multiplicity, pos,
                &overflowBuffer);
        }
    } else {
        function->updateAllState((uint8_t*)state, input->aggregateVector, multiplicity,
            &overflowBuffer);
    }
}

void SimpleAggregateFinalize::finalizeInternal(ExecutionContext* /*context*/) {
    sharedState->finalizeAggregateStates();
    if (metrics) {
        metrics->numOutputTuple.incrementByOne();
    }
}

void SimpleAggregateFinalize::executeInternal(ExecutionContext* context) {
    DASSERT(sharedState->isReadyForFinalization());
    sharedState->finalizePartitions(*context->clientContext);
}

} // namespace processor
} // namespace lbug
