#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "processor/operator/order_by/sort_state.h"
#include "processor/operator/order_by/sorted_runs.h"
#include <span>

namespace lbug {
namespace main {
class ClientContext;
struct DBConfig;
} // namespace main

namespace processor {

// Moves the rows of a sort to disk if they outgrow the buffer pool. Each thread then sorts what it
// has in memory and writes it as a run, and the runs are merged while they are read. Shared by all
// threads.
class SortSpiller {
public:
    SortSpiller(main::ClientContext* context, const OrderByDataInfo& info);

    bool isSpilled() const { return spilled; }
    void reset(SortSharedState& sharedState);

    // Has to be called after rows were added to the state of a thread. Writes them to disk if
    // necessary.
    void checkMemory(SortLocalState& localState, const main::ClientContext& context);
    // Has to be called after the last row of a thread.
    void finishThread(SortLocalState& localState, SortSharedState& sharedState,
        const main::ClientContext& context);

    // Has to be called once after all threads are finished.
    void prepareMerge(SortSharedState& sharedState);

    // The remaining functions are only for a sort that is spilled after prepareMerge.

    // Writes rows that are still in memory. Every thread that calls this takes a part of them.
    void writeRemainingRuns(SortSharedState& sharedState, const main::ClientContext& context);
    std::unique_ptr<SortedRunsScanner> createScanner() const;
    uint64_t getNumTuples() const;

    // Frees the disk space. A cached plan keeps this object after the query.
    void close();

private:
    uint64_t getMaxMemory() const;
    uint64_t getMinMemoryOfRun() const;
    bool isMemoryFull() const;
    void start(uint64_t memoryOfSort);
    void writeRun(SortLocalState& localState, const main::ClientContext& context);
    void writeRun(const FactorizedTable& table,
        std::span<const std::shared_ptr<DataBlock>> keyBlocks, const main::ClientContext& context);

    storage::MemoryManager* memoryManager;
    common::VirtualFileSystem* vfs;
    const main::DBConfig* dbConfig;
    const std::string databasePath;
    const uint64_t maxNumThreads;
    const bool isSpillable;
    SortedRunFormat format;

    std::atomic<bool> canSpill;
    std::atomic<bool> spilled = false;
    // Of the encoded keys of all threads.
    std::atomic<uint64_t> keyMemory = 0;
    std::unique_ptr<SpillFile> file;
    std::mutex mtx;
    std::vector<SortedRun> runs;

    std::vector<std::vector<std::shared_ptr<DataBlock>>> remainingKeyBlocks;
    std::atomic<uint64_t> nextRemainingTable = 0;
};

} // namespace processor
} // namespace lbug
