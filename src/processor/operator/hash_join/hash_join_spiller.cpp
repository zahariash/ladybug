#include "processor/operator/hash_join/hash_join_spiller.h"

#include <algorithm>

#include "common/file_system/virtual_file_system.h"
#include "main/client_context.h"
#include "main/db_config.h"
#include "processor/operator/hash_join/join_hash_table.h"
#include "processor/result/factorized_table.h"
#include "storage/buffer_manager/buffer_manager.h"
#include "storage/buffer_manager/memory_manager.h"

using namespace lbug::common;
using namespace lbug::storage;

namespace lbug {
namespace processor {

HashJoinSpiller::HashJoinSpiller(main::ClientContext* context, Table buildTable, Table probeTable,
    bool isSpillable)
    : memoryManager{MemoryManager::Get(*context)}, vfs{VirtualFileSystem::GetUnsafe(*context)},
      dbConfig{context->getDBConfig()}, databasePath{context->getDatabasePath()},
      maxNumThreads{context->getMaxNumThreadForExec()}, buildTable{std::move(buildTable)},
      probeTable{std::move(probeTable)}, isSpillable{isSpillable && !context->isInMemory()},
      canSpill{this->isSpillable} {}

void HashJoinSpiller::reset() {
    canSpill = isSpillable;
    spilled = false;
    numBuildTuples = 0;
    buildTuples.reset();
    probeTuples.reset();
    isPrepared = false;
    loaded.fill(false);
    partitionsToLoad.clear();
    numProbingThreads = 0;
    tasks.reset();
}

// The rest of the pool is left to the operators below and above the join, to the buffers of the
// files and to the partly filled pages of each thread.
uint64_t HashJoinSpiller::getMaxMemory() const {
    const auto poolSize = memoryManager->getBufferManager()->getMemoryLimit();
    const auto reserved = poolSize / 16 + maxNumThreads * 4 * TEMP_PAGE_SIZE +
                          2 * SpilledTuples::getMemoryForBuffers(*memoryManager);
    return std::max(poolSize - std::min(poolSize, reserved), poolSize / 2);
}

uint64_t HashJoinSpiller::getFreeMemory() const {
    const auto maxMemory = getMaxMemory();
    return maxMemory - std::min(maxMemory, memoryManager->getMemoryInUse());
}

uint64_t HashJoinSpiller::getMaxMemoryPerThread() const {
    const auto poolSize = memoryManager->getBufferManager()->getMemoryLimit();
    // A table takes at least one page each for its tuples, their lists and their strings.
    return std::clamp<uint64_t>(poolSize / 32 / maxNumThreads, 4 * TEMP_PAGE_SIZE,
        16 * TEMP_PAGE_SIZE);
}

std::unique_ptr<SpilledTuples> HashJoinSpiller::createFile(const Table& table) const {
    return SpilledTuples::tryCreate(*memoryManager, *vfs, databasePath, table.schema,
        table.overflowColumns);
}

void HashJoinSpiller::startSpilling() {
    std::lock_guard lock{mtx};
    if (!canSpill || spilled) {
        return;
    }
    buildTuples = createFile(buildTable);
    probeTuples = createFile(probeTable);
    if (!buildTuples || !probeTuples) {
        buildTuples.reset();
        probeTuples.reset();
        canSpill = false;
        return;
    }
    spilled = true;
}

// Spilling a small join would not help when something else fills the pool.
bool HashJoinSpiller::isWorthSpilling(uint64_t memoryOfJoin) const {
    return canSpill && dbConfig->enableSpillingToDisk &&
           memoryOfJoin >= memoryManager->getBufferManager()->getMemoryLimit() / 16;
}

void HashJoinSpiller::addBuildTuples(uint64_t numNewTuples, JoinHashTable& hashTable) {
    numBuildTuples += numNewTuples;
    if (canSpill && !spilled) {
        const auto numTuples = numBuildTuples.load();
        const auto slotMemory = JoinHashTable::getMinNumHashSlots(numTuples) * sizeof(uint8_t*);
        const auto minMemory = numTuples * buildTable.schema.getNumBytesPerTuple() + slotMemory;
        if (memoryManager->getMemoryInUse() + slotMemory > getMaxMemory() &&
            isWorthSpilling(std::max(minMemory, hashTable.getMemoryUsage()))) {
            startSpilling();
        }
    }
    if (spilled && hashTable.getMemoryUsage() > getMaxMemoryPerThread()) {
        spillBuildTuples(hashTable);
    }
}

void HashJoinSpiller::spillBuildTuples(JoinHashTable& hashTable) {
    buildTuples->append(*hashTable.getFactorizedTable(), hashTable.getNumEntries(),
        buildTable.hashOffset);
    hashTable.resetForReuse();
}

uint64_t HashJoinSpiller::getNumHashSlots(uint64_t numTuples) const {
    auto numSlots = JoinHashTable::getNumHashSlots(numTuples);
    while (numSlots > JoinHashTable::getMinNumHashSlots(numTuples) &&
           numSlots * sizeof(uint8_t*) > getFreeMemory()) {
        numSlots /= 2;
    }
    return numSlots;
}

void HashJoinSpiller::finishBuild(JoinHashTable& sharedHashTable) {
    if (spilled) {
        // Threads that were done before spilling started have left their tuples there.
        spillBuildTuples(sharedHashTable);
        return;
    }
    const auto numTuples = sharedHashTable.getNumEntries();
    sharedHashTable.allocateNumHashSlots(getNumHashSlots(numTuples));
    sharedHashTable.buildHashSlots();
}

uint64_t HashJoinSpiller::getMemoryToLoad(idx_t partitionIdx) const {
    const auto numTuples = buildTuples->getNumTuples(partitionIdx);
    // Tuples, their overflow and the slots each take whole blocks.
    return buildTuples->getNumBytes(partitionIdx) +
           JoinHashTable::getNumHashSlots(numTuples) * sizeof(uint8_t*) + 3 * TEMP_PAGE_SIZE;
}

void HashJoinSpiller::choosePartitionsToLoad() {
    // The other half is left to the operators above and to other joins.
    auto freeMemory = getFreeMemory() / 2;
    for (idx_t i = 0; i < SpilledTuples::NUM_PARTITIONS; i++) {
        if (buildTuples->getNumTuples(i) == 0) {
            loaded[i] = true;
        } else if (const auto memory = getMemoryToLoad(i); memory <= freeMemory) {
            loaded[i] = true;
            freeMemory -= memory;
            partitionsToLoad.push_back(i);
        }
    }
}

// A join that fits on its own can be too much together with others that were built later.
void HashJoinSpiller::spillLateIfNecessary(JoinHashTable& sharedHashTable) {
    if (!spilled && memoryManager->getMemoryInUse() > getMaxMemory() &&
        isWorthSpilling(sharedHashTable.getMemoryUsage())) {
        startSpilling();
    }
    spillWork.reset(SpilledTuples::getNumBatches(spilled ? sharedHashTable.getNumEntries() : 0));
}

bool HashJoinSpiller::prepareProbe(JoinHashTable& sharedHashTable) {
    {
        std::lock_guard lock{prepareMtx};
        if (!isPrepared) {
            isPrepared = true;
            spillLateIfNecessary(sharedHashTable);
        }
    }
    if (!spilled) {
        return true;
    }
    const auto isWritten = spillWork.run(
        [&](uint64_t i) {
            buildTuples->appendBatch(*sharedHashTable.getFactorizedTable(), i,
                sharedHashTable.getNumEntries(), buildTable.hashOffset);
        },
        [] {},
        [&] {
            sharedHashTable.resetForReuse();
            buildTuples->finishAppending();
            choosePartitionsToLoad();
            loadWork.reset(partitionsToLoad.size());
        });
    if (!isWritten) {
        return false;
    }
    std::unique_ptr<JoinHashTable> hashTable;
    {
        std::lock_guard lock{mtx};
        hashTable = sharedHashTable.createEmptyCopy();
    }
    const auto isLoadedByAll =
        loadWork.run([&](uint64_t i) { hashTable->append(*buildTuples, partitionsToLoad[i]); },
            [&] {
                std::lock_guard lock{mtx};
                sharedHashTable.merge(*hashTable);
            },
            [&] {
                if (sharedHashTable.getNumEntries() > 0) {
                    sharedHashTable.allocateHashSlots(sharedHashTable.getNumEntries());
                }
                slotWork.reset(sharedHashTable.getNumTupleBlocks());
            });
    return isLoadedByAll &&
           slotWork.run([&](uint64_t i) { sharedHashTable.buildHashSlotsConcurrently(i); }, [] {},
               [] {});
}

void HashJoinSpiller::addProbeTuples(FactorizedTable& table) {
    if (table.getMemoryUsage() > getMaxMemoryPerThread()) {
        spillProbeTuples(table);
    }
}

void HashJoinSpiller::spillProbeTuples(FactorizedTable& table) {
    probeTuples->append(table, table.getNumTuples(), probeTable.hashOffset);
    table.clear();
}

void HashJoinSpiller::beginProbe() {
    std::lock_guard lock{mtx};
    numProbingThreads++;
}

void HashJoinSpiller::endProbe() {
    std::lock_guard lock{mtx};
    if (--numProbingThreads == 0) {
        probeEnded.notify_all();
    }
}

void HashJoinSpiller::endProbeAndWait(JoinHashTable& sharedHashTable) {
    endProbe();
    std::unique_lock lock{mtx};
    // A thread that starts later finds no more tuples.
    probeEnded.wait(lock, [&] { return tasks != nullptr || numProbingThreads == 0; });
    if (!tasks) {
        createTasks(sharedHashTable);
        probeEnded.notify_all();
    }
}

void HashJoinSpiller::createTasks(JoinHashTable& sharedHashTable) {
    sharedHashTable.resetForReuse();
    probeTuples->finishAppending();
    std::vector<uint64_t> neededMemory;
    for (idx_t i = 0; i < SpilledTuples::NUM_PARTITIONS; i++) {
        neededMemory.push_back(probeTuples->getNumTuples(i) == 0 ? 0 : getMemoryToLoad(i));
    }
    tasks = std::make_unique<MemoryBoundTasks>(std::move(neededMemory), 0 /*maxMemory*/);
}

std::optional<idx_t> HashJoinSpiller::startNextPartition() {
    // The other half is left to the operators above.
    return tasks->waitForNext([&] { return getFreeMemory() / 2; });
}

void HashJoinSpiller::loadBuildTuples(idx_t partitionIdx, JoinHashTable& hashTable) {
    hashTable.resetForReuse();
    hashTable.append(*buildTuples, partitionIdx);
    hashTable.allocateNumHashSlots(getNumHashSlots(hashTable.getNumEntries()));
    hashTable.buildHashSlots();
    tasks->finishLoading(partitionIdx);
}

std::unique_ptr<SpilledTuples::Reader> HashJoinSpiller::readProbeTuples(idx_t partitionIdx) const {
    return std::make_unique<SpilledTuples::Reader>(*probeTuples, partitionIdx);
}

void HashJoinSpiller::finishPartition(idx_t partitionIdx) {
    tasks->finish(partitionIdx);
}

void HashJoinSpiller::close() {
    if (spilled) {
        buildTuples->close();
        probeTuples->close();
    }
}

} // namespace processor
} // namespace lbug
