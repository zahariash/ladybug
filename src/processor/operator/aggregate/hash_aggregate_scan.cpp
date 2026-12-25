#include "processor/operator/aggregate/hash_aggregate_scan.h"

using namespace lbug::common;
using namespace lbug::function;

namespace lbug {
namespace processor {

void HashAggregateScan::initLocalStateInternal(ResultSet* resultSet, ExecutionContext* context) {
    BaseAggregateScan::initLocalStateInternal(resultSet, context);
    groupByKeyVectors.clear();
    for (auto& dataPos : groupByKeyVectorsPos) {
        auto valueVector = resultSet->getValueVector(dataPos);
        groupByKeyVectors.push_back(valueVector.get());
    }
    groupByKeyVectorsColIdxes.resize(groupByKeyVectors.size());
    iota(groupByKeyVectorsColIdxes.begin(), groupByKeyVectorsColIdxes.end(), 0);
    spilledPartition = {};
    nextRowInPartition = 0;
}

bool HashAggregateScan::getNextTuplesInternal(ExecutionContext* /*context*/) {
    if (sharedState->isSpilled()) {
        return scanSpilledPartition();
    }
    auto [startOffset, endOffset] = sharedState->getNextRangeToRead();
    if (startOffset >= endOffset) {
        return false;
    }
    auto numRowsToScan = endOffset - startOffset;
    entries.resize(numRowsToScan);
    sharedState->scan(entries, groupByKeyVectors, startOffset, numRowsToScan,
        groupByKeyVectorsColIdxes);
    writeAggregates(numRowsToScan);
    return true;
}

bool HashAggregateScan::scanSpilledPartition() {
    while (!spilledPartition.hashTable ||
           nextRowInPartition == spilledPartition.hashTable->getNumEntries()) {
        if (!sharedState->loadNextPartition(spilledPartition)) {
            return false;
        }
        nextRowInPartition = 0;
    }
    const auto* table = spilledPartition.hashTable->getFactorizedTable();
    const auto numRows =
        std::min(DEFAULT_VECTOR_CAPACITY, table->getNumTuples() - nextRowInPartition);
    entries.resize(numRows);
    for (auto i = 0u; i < numRows; ++i) {
        entries[i] = table->getTuple(nextRowInPartition + i);
    }
    table->lookup(groupByKeyVectors, groupByKeyVectorsColIdxes, entries.data(), 0, numRows);
    writeAggregates(numRows);
    nextRowInPartition += numRows;
    return true;
}

void HashAggregateScan::writeAggregates(uint64_t numRows) {
    for (auto pos = 0u; pos < numRows; ++pos) {
        auto entry = entries[pos];
        // Columns are 8-byte aligned (see FactorizedTableSchema), so aggregate states
        // are suitably aligned for virtual dispatch. Use schema offsets rather than a
        // packed sum of state sizes.
        for (auto i = 0u; i < aggregateVectors.size(); i++) {
            auto vector = aggregateVectors[i];
            auto offset = sharedState->getTableSchema()->getColOffset(groupByKeyVectors.size() + i);
            auto aggState = reinterpret_cast<AggregateState*>(entry + offset);
            scanInfo.moveAggResultToVectorFuncs[i](*vector, pos, aggState);
        }
    }
    metrics->numOutputTuple.increase(numRows);
}

double HashAggregateScan::getProgress(ExecutionContext* /*context*/) const {
    if (sharedState->isSpilled()) {
        return sharedState->getSpilledProgress();
    }
    uint64_t totalNumTuples = sharedState->getNumTuples();
    if (totalNumTuples == 0) {
        return 0.0;
    } else if (sharedState->getCurrentOffset() == totalNumTuples) {
        return 1.0;
    }
    return static_cast<double>(sharedState->getCurrentOffset()) / totalNumTuples;
}

} // namespace processor
} // namespace lbug
