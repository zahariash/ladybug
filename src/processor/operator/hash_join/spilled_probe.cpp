#include "processor/operator/hash_join/spilled_probe.h"

#include <algorithm>
#include <numeric>

#include "storage/buffer_manager/memory_manager.h"

using namespace lbug::common;

namespace lbug {
namespace processor {

SpilledProbe::SpilledProbe(HashJoinSpiller& spiller, const SpilledProbeInfo& info,
    std::vector<ValueVector*> keyVectors, ResultSet& resultSet, JoinHashTable& sharedHashTable,
    storage::MemoryManager& memoryManager)
    : spiller{spiller}, info{info}, resultSet{resultSet}, sharedHashTable{sharedHashTable},
      keyVectors{std::move(keyVectors)}, columnIdxs(info.columnsPos.size()),
      multiplicity{LogicalType::INT64(), &memoryManager},
      tuplesToSpill{&memoryManager, spiller.getProbeSchema().copy()},
      selVectors(info.groups.size()), partitionHashTable{sharedHashTable.createEmptyCopy()},
      batchOverflow{&memoryManager},
      tuplesToRead{std::make_unique<uint8_t*[]>(DEFAULT_VECTOR_CAPACITY)},
      selVectorToSpill{std::make_shared<SelectionVector>(DEFAULT_VECTOR_CAPACITY)} {
    for (const auto& pos : info.columnsPos) {
        columns.push_back(resultSet.getValueVector(pos).get());
    }
    std::iota(columnIdxs.begin(), columnIdxs.end(), 0);
    multiplicity.state = DataChunkState::getSingleValueDataChunkState();
    spiller.beginProbe();
}

SpilledProbe::~SpilledProbe() {
    // Other threads wait for this one, also if it fails.
    if (!inputEnded) {
        spiller.endProbe();
    }
    if (partition) {
        reader.reset();
        spiller.finishPartition(*partition);
    }
}

void SpilledProbe::rememberSelVectors() {
    for (auto i = 0u; i < info.groups.size(); i++) {
        selVectors[i] = resultSet.dataChunks[info.groups[i].pos]->state->getSelVectorShared();
    }
}

bool SpilledProbe::spillTuples() {
    const auto& hashes = partitionHashTable->computeHashes(keyVectors);
    const auto isLoaded = [&](sel_t pos) {
        // Tuples with a NULL key have no match, which the join can tell without the partition.
        const auto hasNullKey = std::ranges::any_of(keyVectors, [&](const auto* key) {
            return key->isNull(key->state->isFlat() ? key->state->getSelVector()[0] : pos);
        });
        return (hasNullKey && !sharedHashTable.isMatchNullKeys()) ||
               spiller.isLoaded(hashes.getValue<hash_t>(pos));
    };
    auto& selVector = hashes.state->getSelVectorUnsafe();
    if (hashes.state->isFlat()) {
        if (isLoaded(selVector[0])) {
            return true;
        }
        appendTuples(hashes);
        return false;
    }
    sel_t numLoaded = 0;
    sel_t numToSpill = 0;
    auto posToSpill = selVectorToSpill->getMutableBuffer();
    // The positions that stay are not written before they are read.
    auto loadedPos = selVector.getMutableBuffer();
    selVector.forEach([&](sel_t pos) {
        if (isLoaded(pos)) {
            loadedPos[numLoaded++] = pos;
        } else {
            posToSpill[numToSpill++] = pos;
        }
    });
    if (numToSpill == 0) {
        return true;
    }
    // They count the positions before some were taken out.
    keyVectors[0]->state->clearPackedChildSlices();
    const auto keySelVector = keyVectors[0]->state->getSelVectorShared();
    selVectorToSpill->setToFiltered(numToSpill);
    keyVectors[0]->state->setSelVector(selVectorToSpill);
    appendTuples(hashes);
    keyVectors[0]->state->setSelVector(keySelVector);
    selVector.setToFiltered(numLoaded);
    return numLoaded > 0;
}

void SpilledProbe::appendTuples(const ValueVector& hashes) {
    multiplicity.setValue<int64_t>(0, static_cast<int64_t>(resultSet.multiplicity));
    auto vectors = columns;
    vectors.push_back(&multiplicity);
    vectors.push_back(const_cast<ValueVector*>(&hashes));
    tuplesToSpill.append(vectors);
    spiller.addProbeTuples(tuplesToSpill);
}

void SpilledProbe::endInput() {
    spiller.spillProbeTuples(tuplesToSpill);
    inputEnded = true;
    spiller.endProbeAndWait(sharedHashTable);
    for (auto i = 0u; i < info.groups.size(); i++) {
        auto& state = *resultSet.dataChunks[info.groups[i].pos]->state;
        state.setSelVector(selVectors[i]);
        state.clearPackedChildSlices();
    }
}

bool SpilledProbe::loadNextPartition() {
    reader.reset();
    if (partition) {
        // Other threads may be waiting for this memory.
        partitionHashTable->resetForReuse();
        spiller.finishPartition(*partition);
    }
    partition = spiller.startNextPartition();
    if (!partition) {
        partitionHashTable.reset();
        return false;
    }
    spiller.loadBuildTuples(*partition, *partitionHashTable);
    reader = spiller.readProbeTuples(*partition);
    return true;
}

bool SpilledProbe::readNextTuples() {
    while (!batch || nextTupleInBatch == batch->getNumTuples()) {
        batch.reset();
        batchOverflow.resetBuffer();
        nextTupleInBatch = 0;
        if (reader) {
            batch = reader->readBatch(
                [&](uint64_t numBytes) { return batchOverflow.allocateSpace(numBytes); });
        }
        if (!batch && !loadNextPartition()) {
            return false;
        }
    }
    readFromBatch();
    return true;
}

static int64_t getMultiplicity(const FactorizedTable& batch, uint64_t tupleIdx) {
    const auto& schema = *batch.getTableSchema();
    int64_t multiplicity = 0;
    memcpy(&multiplicity,
        batch.getTuple(tupleIdx) + schema.getColOffset(schema.getNumColumns() - 2),
        sizeof(multiplicity));
    return multiplicity;
}

uint64_t SpilledProbe::getNumTuplesToCombine() const {
    if (!info.canCombineTuples()) {
        return 1;
    }
    const auto maxNumTuples =
        std::min(batch->getNumTuples() - nextTupleInBatch, DEFAULT_VECTOR_CAPACITY);
    uint64_t numTuples = 1;
    while (numTuples < maxNumTuples && getMultiplicity(*batch, nextTupleInBatch + numTuples) ==
                                           getMultiplicity(*batch, nextTupleInBatch)) {
        numTuples++;
    }
    return numTuples;
}

void SpilledProbe::readFromBatch() {
    const auto numTuples = getNumTuplesToCombine();
    for (const auto& group : info.groups) {
        auto& state = *resultSet.dataChunks[group.pos]->state;
        state.getSelVectorUnsafe().setToUnfiltered(group.isFlat ? 1 : numTuples);
        group.isFlat ? state.setToFlat() : state.setToUnflat();
    }
    for (uint64_t i = 0; i < numTuples; i++) {
        tuplesToRead[i] = batch->getTuple(nextTupleInBatch + i);
    }
    batch->lookup(columns, columnIdxs, tuplesToRead.get(), 0 /*startPos*/, numTuples);
    resultSet.multiplicity = getMultiplicity(*batch, nextTupleInBatch);
    nextTupleInBatch += numTuples;
}

} // namespace processor
} // namespace lbug
