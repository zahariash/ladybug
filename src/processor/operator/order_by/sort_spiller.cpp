#include "processor/operator/order_by/sort_spiller.h"

#include <algorithm>
#include <numeric>

#include "common/constants.h"
#include "common/file_system/virtual_file_system.h"
#include "common/system_config.h"
#include "common/vector/row_overflow.h"
#include "main/client_context.h"
#include "main/db_config.h"
#include "storage/buffer_manager/buffer_manager.h"
#include "storage/buffer_manager/memory_manager.h"
#include <bit>

using namespace lbug::common;
using namespace lbug::storage;

namespace lbug {
namespace processor {

// The merge needs memory for a block of every run.
static uint64_t getBlockSize(const MemoryManager& memoryManager) {
    const auto size = std::bit_floor(memoryManager.getBufferManager()->getMemoryLimit() / 4096);
    return std::clamp<uint64_t>(size, 4 * 1024, TEMP_PAGE_SIZE);
}

SortSpiller::SortSpiller(main::ClientContext* context, const OrderByDataInfo& info)
    : memoryManager{MemoryManager::Get(*context)}, vfs{VirtualFileSystem::GetUnsafe(*context)},
      dbConfig{context->getDBConfig()}, databasePath{context->getDatabasePath()},
      maxNumThreads{context->getMaxNumThreadForExec()},
      isSpillable{!context->isInMemory() &&
                  std::ranges::all_of(info.payloadTypes, RowOverflow::isSupported)},
      format{info.payloadTableSchema.copy(), {}, {}, 0, getBlockSize(*memoryManager)},
      canSpill{isSpillable} {
    if (isSpillable) {
        SpilledTuples::addOverflowColumns(format.schema, info.payloadTypes, format.overflowColumns);
    }
}

void SortSpiller::reset(SortSharedState& sharedState) {
    format.strKeyColsInfo = sharedState.getStrKeyColInfo();
    format.numKeyBytes =
        sharedState.getNumBytesPerTuple() - OrderByConstants::NUM_BYTES_FOR_PAYLOAD_IDX;
    canSpill = isSpillable && dbConfig->enableSpillingToDisk;
    spilled = false;
    keyMemory = 0;
    file.reset();
    runs.clear();
    remainingKeyBlocks.clear();
}

// The rest of the pool is left to the operators below and above the sort and to the partly filled
// pages of each thread.
uint64_t SortSpiller::getMaxMemory() const {
    const auto poolSize = memoryManager->getBufferManager()->getMemoryLimit();
    const auto reserved = poolSize / 16 + maxNumThreads * 6 * TEMP_PAGE_SIZE;
    return std::max(poolSize - std::min(poolSize, reserved), poolSize / 2);
}

uint64_t SortSpiller::getMinMemoryOfRun() const {
    const auto poolSize = memoryManager->getBufferManager()->getMemoryLimit();
    // An empty table and its keys keep a page each.
    return std::max<uint64_t>(poolSize / 32 / maxNumThreads, 8 * TEMP_PAGE_SIZE);
}

bool SortSpiller::isMemoryFull() const {
    // Merging in memory needs the keys twice.
    return memoryManager->getMemoryInUse() + (spilled ? 0 : keyMemory.load()) > getMaxMemory();
}

void SortSpiller::start(uint64_t memoryOfSort) {
    // Spilling a small sort would not help when something else fills the pool.
    if (memoryOfSort < memoryManager->getBufferManager()->getMemoryLimit() / 16) {
        return;
    }
    std::lock_guard lock{mtx};
    if (canSpill && !spilled) {
        file = SpillFile::tryCreate(*memoryManager, *vfs, databasePath);
        canSpill = file != nullptr;
        spilled = canSpill.load();
    }
}

void SortSpiller::checkMemory(SortLocalState& localState, const main::ClientContext& context) {
    keyMemory += localState.takeNewKeyMemory();
    if (!canSpill || !isMemoryFull()) {
        return;
    }
    const auto memoryOfThread = localState.getMemoryUsage();
    if (!spilled) {
        start(memoryOfThread * maxNumThreads);
    }
    if (spilled && memoryOfThread >= getMinMemoryOfRun()) {
        writeRun(localState, context);
    }
}

void SortSpiller::finishThread(SortLocalState& localState, SortSharedState& sharedState,
    const main::ClientContext& context) {
    keyMemory += localState.takeNewKeyMemory();
    if (spilled) {
        writeRun(localState, context);
    }
    localState.finalize(sharedState);
}

void SortSpiller::writeRun(SortLocalState& localState, const main::ClientContext& context) {
    writeRun(localState.getPayloadTable(), localState.sortKeyBlocks(), context);
    localState.clear();
}

void SortSpiller::writeRun(const FactorizedTable& table,
    std::span<const std::shared_ptr<DataBlock>> keyBlocks, const main::ClientContext& context) {
    if (table.getNumTuples() == 0) {
        return;
    }
    auto run = format.write(*file, table, keyBlocks, context);
    std::lock_guard lock{mtx};
    runs.push_back(std::move(run));
}

void SortSpiller::prepareMerge(SortSharedState& sharedState) {
    const auto tables = sharedState.getPayloadTables();
    if (canSpill && !spilled && isMemoryFull()) {
        start(std::accumulate(tables.begin(), tables.end(), keyMemory.load(),
            [](uint64_t memory, const auto* table) { return memory + table->getMemoryUsage(); }));
    }
    if (!spilled) {
        return;
    }
    remainingKeyBlocks.resize(tables.size());
    auto& sortedKeyBlocks = *sharedState.getSortedKeyBlocks();
    for (; !sortedKeyBlocks.empty(); sortedKeyBlocks.pop()) {
        const auto& keyBlocks = *sortedKeyBlocks.front();
        const auto tableIdx =
            OrderByKeyEncoder::getEncodedFTIdx(keyBlocks.getTuple(0) + format.numKeyBytes);
        std::ranges::copy(keyBlocks.getKeyBlocks(),
            std::back_inserter(remainingKeyBlocks[tableIdx]));
    }
    nextRemainingTable = 0;
}

void SortSpiller::writeRemainingRuns(SortSharedState& sharedState,
    const main::ClientContext& context) {
    const auto tables = sharedState.getPayloadTables();
    for (auto i = nextRemainingTable++; i < tables.size(); i = nextRemainingTable++) {
        writeRun(*tables[i], remainingKeyBlocks[i], context);
        remainingKeyBlocks[i].clear();
        tables[i]->clear();
    }
}

void SortSpiller::close() {
    if (file) {
        file->close();
    }
}

std::unique_ptr<SortedRunsScanner> SortSpiller::createScanner() const {
    const auto maxMemory = getMaxMemory();
    const auto freeMemory = maxMemory - std::min(maxMemory, memoryManager->getMemoryInUse());
    // The rest is left to the operators above.
    const auto bufferSize = freeMemory / 4 / std::max<uint64_t>(runs.size(), 1);
    return std::make_unique<SortedRunsScanner>(*file, format, runs,
        std::clamp<uint64_t>(bufferSize, format.blockSize, 1024 * 1024));
}

uint64_t SortSpiller::getNumTuples() const {
    return std::accumulate(runs.begin(), runs.end(), uint64_t{0},
        [](uint64_t numTuples, const auto& run) { return numTuples + run.numTuples; });
}

} // namespace processor
} // namespace lbug
