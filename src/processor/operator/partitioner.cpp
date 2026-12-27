#include "processor/operator/partitioner.h"

#include "binder/expression/expression_util.h"
#include "catalog/catalog.h"
#include "main/client_context.h"
#include "main/db_config.h"
#include "processor/execution_context.h"
#include "storage/storage_manager.h"
#include "storage/table/list_chunk_data.h"
#include "storage/table/node_table.h"
#include "storage/table/rel_table.h"
#include "storage/table/string_chunk_data.h"
#include "storage/table/struct_chunk_data.h"
#include "transaction/transaction.h"
#include "transaction/transaction_manager.h"

using namespace lbug::common;
using namespace lbug::storage;

namespace lbug {
namespace processor {

std::string PartitionerPrintInfo::toString() const {
    std::string result = "Indexes: ";
    result += binder::ExpressionUtil::toString(expressions);
    return result;
}

void PartitionerFunctions::partitionRelData(ValueVector* key, ValueVector* partitionIdxes) {
    DASSERT(key->state == partitionIdxes->state &&
            key->dataType.getPhysicalType() == PhysicalTypeID::INT64);
    for (auto i = 0u; i < key->state->getSelVector().getSelSize(); i++) {
        const auto pos = key->state->getSelVector()[i];
        const partition_idx_t partitionIdx =
            key->getValue<offset_t>(pos) >> StorageConfig::NODE_GROUP_SIZE_LOG2;
        partitionIdxes->setValue(pos, partitionIdx);
    }
}

void CopyPartitionerSharedState::initialize(const logical_type_vec_t& columnTypes,
    idx_t numPartitioners, const main::ClientContext* clientContext) {
    PartitionerSharedState::initialize(columnTypes, numPartitioners, clientContext);
    Partitioner::initializePartitioningStates(columnTypes, partitioningBuffers, numPartitions,
        numPartitioners);
}

void CopyPartitionerSharedState::merge(
    const std::vector<std::unique_ptr<PartitioningBuffer>>& localPartitioningStates) {
    std::unique_lock xLck{mtx};
    DASSERT(partitioningBuffers.size() == localPartitioningStates.size());
    for (auto partitioningIdx = 0u; partitioningIdx < partitioningBuffers.size();
         partitioningIdx++) {
        partitioningBuffers[partitioningIdx]->merge(*localPartitioningStates[partitioningIdx]);
    }
}

void CopyPartitionerSharedState::resetState(common::idx_t partitioningIdx) {
    PartitionerSharedState::resetState(partitioningIdx);
    partitioningBuffers[partitioningIdx].reset();
    if (partitioningIdx == 0) {
        numLocalRowsInserted.store(0, std::memory_order_relaxed);
    }
}

void PartitioningBuffer::merge(const PartitioningBuffer& localPartitioningState) const {
    DASSERT(partitions.size() == localPartitioningState.partitions.size());
    for (auto partitionIdx = 0u; partitionIdx < partitions.size(); partitionIdx++) {
        auto& sharedPartition = partitions[partitionIdx];
        auto& localPartition = localPartitioningState.partitions[partitionIdx];
        sharedPartition->merge(*localPartition);
    }
}

Partitioner::Partitioner(PartitionerInfo info, PartitionerDataInfo dataInfo,
    std::shared_ptr<CopyPartitionerSharedState> sharedState,
    std::unique_ptr<PhysicalOperator> child, uint32_t id, std::unique_ptr<OPPrintInfo> printInfo)
    : Sink{type_, std::move(child), id, std::move(printInfo)}, dataInfo{std::move(dataInfo)},
      info{std::move(info)}, sharedState{std::move(sharedState)} {
    partitionIdxes = std::make_unique<ValueVector>(LogicalTypeID::INT64);
}

void Partitioner::initGlobalStateInternal(ExecutionContext* context) {
    const auto clientContext = context->clientContext;
    // If initialization is required
    if (!sharedState->srcNodeTable) {
        auto storageManager = StorageManager::Get(*clientContext);
        auto catalog = catalog::Catalog::Get(*clientContext);
        auto transaction = transaction::Transaction::Get(*clientContext);
        auto fromTableID =
            catalog->getTableCatalogEntry(transaction, dataInfo.fromTableName)->getTableID();
        auto toTableID =
            catalog->getTableCatalogEntry(transaction, dataInfo.toTableName)->getTableID();
        sharedState->srcNodeTable = storageManager->getTable(fromTableID)->ptrCast<NodeTable>();
        sharedState->dstNodeTable = storageManager->getTable(toTableID)->ptrCast<NodeTable>();
        auto& relGroupEntry = catalog->getTableCatalogEntry(transaction, dataInfo.tableName)
                                  ->constCast<catalog::RelGroupCatalogEntry>();
        auto relEntryInfo = relGroupEntry.getRelEntryInfo(fromTableID, toTableID);
        sharedState->relTable = storageManager->getTable(relEntryInfo->oid)->ptrCast<RelTable>();
    }
    sharedState->initialize(dataInfo.columnTypes, info.infos.size(), clientContext);
    sharedState->firstRelOffset =
        sharedState->relTable->getNumTotalRows(&transaction::DUMMY_TRANSACTION);
}

void Partitioner::initLocalStateInternal(ResultSet* resultSet, ExecutionContext* context) {
    localState = std::make_unique<PartitionerLocalState>();
    initializePartitioningStates(dataInfo.columnTypes, localState->partitioningBuffers,
        sharedState->numPartitions, info.infos.size());
    for (const auto& evaluator : dataInfo.columnEvaluators) {
        evaluator->init(*resultSet, context->clientContext);
    }
}

DataChunk Partitioner::constructDataChunk(const std::shared_ptr<DataChunkState>& state) const {
    const auto numColumns = dataInfo.columnEvaluators.size();
    DataChunk dataChunk(numColumns, state);
    for (auto i = 0u; i < numColumns; ++i) {
        auto& evaluator = dataInfo.columnEvaluators[i];
        dataChunk.insert(i, evaluator->resultVector);
    }
    return dataChunk;
}

void Partitioner::initializePartitioningStates(const logical_type_vec_t& columnTypes,
    std::vector<std::unique_ptr<PartitioningBuffer>>& partitioningBuffers,
    const std::array<partition_idx_t, CopyPartitionerSharedState::DIRECTIONS>& numPartitions,
    idx_t numPartitioners) {
    partitioningBuffers.resize(numPartitioners);
    for (auto partitioningIdx = 0u; partitioningIdx < numPartitioners; partitioningIdx++) {
        const auto numPartition = numPartitions[partitioningIdx];
        auto partitioningBuffer = std::make_unique<PartitioningBuffer>();
        partitioningBuffer->partitions.reserve(numPartition);
        for (auto i = 0u; i < numPartition; i++) {
            partitioningBuffer->partitions.push_back(
                std::make_unique<InMemChunkedNodeGroupCollection>(LogicalType::copy(columnTypes)));
        }
        partitioningBuffers[partitioningIdx] = std::move(partitioningBuffer);
    }
}

namespace {

// The first columns of a rel COPY are the two node offsets and the rel offset.
constexpr idx_t FIRST_PROPERTY_COLUMN = 3;

// Inserts rels one at a time through RelTable::insert, which checks the constraints and logs them.
class SingleRelInserter {
public:
    SingleRelInserter(RelTable& relTable, const logical_type_vec_t& columnTypes, idx_t numColumns,
        MemoryManager& mm)
        : relTable{relTable}, state{DataChunkState::getSingleValueDataChunkState()},
          srcNodeID{LogicalType::INTERNAL_ID(), &mm, state},
          dstNodeID{LogicalType::INTERNAL_ID(), &mm, state},
          relID{LogicalType::INTERNAL_ID(), &mm, state} {
        for (auto c = FIRST_PROPERTY_COLUMN; c < numColumns; ++c) {
            properties.push_back(std::make_unique<ValueVector>(columnTypes[c].copy(), &mm, state));
        }
    }

    // `writeProperty(column, vector)` writes one value to position 0 of the vector.
    template<typename WRITE_PROPERTY>
    void insert(transaction::Transaction* transaction, offset_t srcOffset, offset_t dstOffset,
        const WRITE_PROPERTY& writeProperty) {
        srcNodeID.setValue<nodeID_t>(0, nodeID_t{srcOffset, relTable.getFromNodeTableID()});
        dstNodeID.setValue<nodeID_t>(0, nodeID_t{dstOffset, relTable.getToNodeTableID()});
        std::vector<ValueVector*> propertyVectors{&relID};
        for (auto i = 0u; i < properties.size(); ++i) {
            properties[i]->resetAuxiliaryBuffer();
            writeProperty(FIRST_PROPERTY_COLUMN + i, *properties[i]);
            propertyVectors.push_back(properties[i].get());
        }
        RelTableInsertState insertState(srcNodeID, dstNodeID, std::move(propertyVectors));
        relTable.insert(transaction, insertState);
    }

private:
    RelTable& relTable;
    std::shared_ptr<DataChunkState> state;
    ValueVector srcNodeID;
    ValueVector dstNodeID;
    ValueVector relID;
    std::vector<std::unique_ptr<ValueVector>> properties;
};

// Estimates the space that values take in the WAL, where each one comes with its own type.
uint64_t getLoggedSize(const ColumnChunkData& chunk) {
    constexpr uint64_t OVERHEAD_PER_VALUE = 16;
    const auto numValues = chunk.getNumValues();
    const auto physicalType = chunk.getDataType().getPhysicalType();
    auto size = numValues * OVERHEAD_PER_VALUE;
    switch (physicalType) {
    case PhysicalTypeID::STRING:
    case PhysicalTypeID::JSON: {
        const auto& stringChunk = chunk.cast<StringChunkData>();
        for (auto i = 0u; i < numValues; ++i) {
            size += chunk.isNull(i) ? 0 : stringChunk.getStringLength(i);
        }
    } break;
    case PhysicalTypeID::LIST:
    case PhysicalTypeID::ARRAY: {
        size += getLoggedSize(*chunk.cast<ListChunkData>().getDataColumnChunk());
    } break;
    case PhysicalTypeID::STRUCT: {
        const auto& structChunk = chunk.cast<StructChunkData>();
        for (auto i = 0u; i < structChunk.getNumChildren(); ++i) {
            size += getLoggedSize(structChunk.getChild(i));
        }
    } break;
    default: {
        size += numValues * PhysicalTypeUtils::getFixedTypeSize(physicalType);
    }
    }
    return size;
}

} // namespace

void Partitioner::executeInternal(ExecutionContext* context) {
    const auto relOffsetVector = resultSet->getValueVector(info.relOffsetDataPos);
    auto* mm = MemoryManager::Get(*context->clientContext);
    auto* transaction = transaction::Transaction::Get(*context->clientContext);
    while (children[0]->getNextTuple(context)) {
        DASSERT(dataInfo.columnEvaluators.size() >= 2);
        const auto numRels = relOffsetVector->state->getSelVector().getSelSize();
        evaluateExpressions(numRels);

        auto* srcVec = dataInfo.columnEvaluators[0]->resultVector.get();
        auto* dstVec = dataInfo.columnEvaluators[1]->resultVector.get();
        auto& batchSel = relOffsetVector->state->getSelVector();
        std::vector<sel_t> uncommittedPositions;
        std::vector<sel_t> committedPositions;
        for (auto i = 0u; i < numRels; ++i) {
            const auto pos = batchSel[i];
            const auto srcPos = srcVec->state->isFlat() ? srcVec->state->getSelVector()[0] : pos;
            const auto dstPos = dstVec->state->isFlat() ? dstVec->state->getSelVector()[0] : pos;
            const auto srcOffset = srcVec->getValue<offset_t>(srcPos);
            const auto dstOffset = dstVec->getValue<offset_t>(dstPos);
            if (srcOffset >= StorageConstants::MAX_NUM_ROWS_IN_TABLE ||
                dstOffset >= StorageConstants::MAX_NUM_ROWS_IN_TABLE) {
                uncommittedPositions.push_back(pos);
            } else {
                committedPositions.push_back(pos);
            }
        }

        if (!uncommittedPositions.empty()) {
            // Route rels referencing uncommitted local nodes through LocalRelTable so they remain
            // visible pre-commit and remap accurately to committed node offsets at commit time.
            SingleRelInserter inserter(*sharedState->relTable, dataInfo.columnTypes,
                dataInfo.columnTypes.size() - dataInfo.numWarningColumns, *mm);
            std::lock_guard lck{sharedState->mtx};
            for (const auto pos : uncommittedPositions) {
                const auto srcPos =
                    srcVec->state->isFlat() ? srcVec->state->getSelVector()[0] : pos;
                const auto dstPos =
                    dstVec->state->isFlat() ? dstVec->state->getSelVector()[0] : pos;
                inserter.insert(transaction, srcVec->getValue<offset_t>(srcPos),
                    dstVec->getValue<offset_t>(dstPos), [&](idx_t column, ValueVector& output) {
                        auto* evalVec = dataInfo.columnEvaluators[column]->resultVector.get();
                        const auto valPos =
                            evalVec->state->isFlat() ? evalVec->state->getSelVector()[0] : pos;
                        output.copyFromVectorData(0, evalVec, valPos);
                    });
            }
            sharedState->numLocalRowsInserted.fetch_add(uncommittedPositions.size(),
                std::memory_order_relaxed);
            if (committedPositions.empty()) {
                continue;
            }
            auto& mutSel = relOffsetVector->state->getSelVectorUnsafe();
            mutSel.setToFiltered(committedPositions.size());
            for (auto i = 0u; i < committedPositions.size(); ++i) {
                mutSel[i] = committedPositions[i];
            }
        }

        const auto numCommittedRels = relOffsetVector->state->getSelVector().getSelSize();
        auto currentRelOffset = sharedState->relTable->reserveRelOffsets(numCommittedRels);
        for (auto i = 0u; i < numCommittedRels; i++) {
            const auto pos = relOffsetVector->state->getSelVector()[i];
            relOffsetVector->setValue<offset_t>(pos, currentRelOffset++);
        }
        for (auto partitioningIdx = 0u; partitioningIdx < info.infos.size(); partitioningIdx++) {
            auto& partitionInfo = info.infos[partitioningIdx];
            auto keyVector = dataInfo.columnEvaluators[partitionInfo.keyIdx]->resultVector;
            partitionIdxes->state = keyVector->state;
            partitionInfo.partitionerFunc(keyVector.get(), partitionIdxes.get());
            auto chunkToCopyFrom = constructDataChunk(keyVector->state);
            copyDataToPartitions(*mm, partitioningIdx, chunkToCopyFrom);
        }
    }
    sharedState->merge(localState->partitioningBuffers);
}

// A COPY either logs its rows or writes them to the table directly. Direct writes need a checkpoint
// at commit, and that rewrites most of a large table however few rows are added to it.
void Partitioner::finalizeInternal(ExecutionContext* context) {
    if (!dataInfo.isNativeTable) {
        return;
    }
    if (shouldLogRows(*context->clientContext)) {
        insertRowsThroughWAL(context);
    } else {
        transaction::Transaction::Get(*context->clientContext)->prepareForUnloggedRows();
    }
}

bool Partitioner::shouldLogRows(const main::ClientContext& context) const {
    if (sharedState->firstRelOffset == 0 ||
        !transaction::Transaction::Get(context)->shouldLogToWAL() ||
        transaction::TransactionManager::Get(context)->hasUnloggedRows()) {
        return false;
    }
    constexpr uint64_t OVERHEAD_PER_COLUMN = 32;
    const auto numColumns = dataInfo.columnTypes.size() - dataInfo.numWarningColumns;
    const auto maxSize = context.getDBConfig()->checkpointThreshold;
    const auto& partitions = sharedState->partitioningBuffers[0]->partitions;
    uint64_t size = 0;
    for (const auto& partition : partitions) {
        for (const auto& chunkedGroup : partition->getChunkedGroups()) {
            size += chunkedGroup->getNumRows() * numColumns * OVERHEAD_PER_COLUMN;
        }
    }
    // Stops at the limit, so that this never loads more than that of what was spilled to disk.
    for (const auto& partition : partitions) {
        for (const auto& chunkedGroup : partition->getChunkedGroups()) {
            if (size > maxSize) {
                return false;
            }
            chunkedGroup->loadFromDisk(sharedState->mm);
            for (auto c = 0u; c < numColumns; ++c) {
                size += getLoggedSize(chunkedGroup->getColumnChunk(c));
            }
        }
    }
    return size <= maxSize;
}

void Partitioner::insertRowsThroughWAL(ExecutionContext* context) const {
    auto* transaction = transaction::Transaction::Get(*context->clientContext);
    SingleRelInserter inserter(*sharedState->relTable, dataInfo.columnTypes,
        dataInfo.columnTypes.size() - dataInfo.numWarningColumns, sharedState->mm);
    row_idx_t numRows = 0;
    for (const auto& partition : sharedState->partitioningBuffers[0]->partitions) {
        for (const auto& chunkedGroup : partition->getChunkedGroups()) {
            const auto& srcOffsets = chunkedGroup->getColumnChunk(0);
            const auto& dstOffsets = chunkedGroup->getColumnChunk(1);
            for (auto row = 0u; row < chunkedGroup->getNumRows(); ++row) {
                inserter.insert(transaction, srcOffsets.getValue<offset_t>(row),
                    dstOffsets.getValue<offset_t>(row), [&](idx_t column, ValueVector& output) {
                        chunkedGroup->getColumnChunk(column).lookup(row, output, 0);
                    });
            }
            numRows += chunkedGroup->getNumRows();
        }
    }
    sharedState->numLocalRowsInserted.fetch_add(numRows, std::memory_order_relaxed);
    // The rows get new offsets at commit.
    sharedState->relTable->returnRelOffsets(sharedState->firstRelOffset, numRows);
    // Leaves nothing to write for RelBatchInsert, which starts after this task.
    sharedState->numPartitions.fill(0);
}

void Partitioner::evaluateExpressions(uint64_t numRels) const {
    for (auto i = 0u; i < dataInfo.evaluateTypes.size(); ++i) {
        auto evaluator = dataInfo.columnEvaluators[i].get();
        switch (dataInfo.evaluateTypes[i]) {
        case ColumnEvaluateType::DEFAULT: {
            evaluator->evaluate(numRels);
        } break;
        default: {
            evaluator->evaluate();
        }
        }
    }
}

void Partitioner::copyDataToPartitions(MemoryManager& memoryManager,
    partition_idx_t partitioningIdx, const DataChunk& chunkToCopyFrom) const {
    std::vector<ValueVector*> vectorsToAppend;
    vectorsToAppend.reserve(chunkToCopyFrom.getNumValueVectors());
    for (auto j = 0u; j < chunkToCopyFrom.getNumValueVectors(); j++) {
        vectorsToAppend.push_back(&chunkToCopyFrom.getValueVectorMutable(j));
    }
    for (auto i = 0u; i < chunkToCopyFrom.state->getSelVector().getSelSize(); i++) {
        const auto posToCopyFrom = chunkToCopyFrom.state->getSelVector()[i];
        const auto partitionIdx = partitionIdxes->getValue<partition_idx_t>(posToCopyFrom);
        DASSERT(
            partitionIdx < localState->getPartitioningBuffer(partitioningIdx)->partitions.size());
        const auto& partition =
            localState->getPartitioningBuffer(partitioningIdx)->partitions[partitionIdx];
        partition->append(memoryManager, vectorsToAppend, i, 1);
    }
}

} // namespace processor
} // namespace lbug
