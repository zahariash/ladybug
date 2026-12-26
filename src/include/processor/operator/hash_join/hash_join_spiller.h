#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "processor/result/factorized_table_schema.h"
#include "processor/result/memory_bound_tasks.h"
#include "processor/result/shared_work.h"
#include "processor/result/spilled_tuples.h"

namespace lbug {
namespace main {
class ClientContext;
struct DBConfig;
} // namespace main

namespace processor {
class FactorizedTable;
class JoinHashTable;

// Moves the build side of a hash join to disk if it outgrows the buffer pool. As many of its
// partitions as fit are then loaded back. Probe tuples of the others are written to disk too, and
// these partitions are joined one by one after the last probe tuple. Shared by all threads.
class HashJoinSpiller {
public:
    // The tuples of one side of the join.
    struct Table {
        FactorizedTableSchema schema;
        std::vector<SpilledTuples::OverflowColumn> overflowColumns;
        ft_col_offset_t hashOffset = 0;
    };

    HashJoinSpiller(main::ClientContext* context, Table buildTable, Table probeTable,
        bool isSpillable);

    bool isSpilled() const { return spilled; }
    void reset();

    // Has to be called for all tuples that are added to the hash table of a thread, before the
    // thread is done with it. Writes that table to disk if necessary.
    void addBuildTuples(uint64_t numNewTuples, JoinHashTable& hashTable);
    // Writes the hash table of a thread or the shared one to disk.
    void spillBuildTuples(JoinHashTable& hashTable);
    // Has to be called once after the last build tuple. Allocates the slots if not spilled.
    void finishBuild(JoinHashTable& sharedHashTable);

    // Prepares the shared hash table together with the other threads. Has to be called by every
    // thread that probes. Returns false if another thread has failed.
    bool prepareProbe(JoinHashTable& sharedHashTable);

    // The remaining functions are only for a spilled join.

    // Whether the shared hash table has all build tuples with this hash.
    bool isLoaded(common::hash_t hash) const {
        return loaded[SpilledTuples::getPartitionIdx(hash)];
    }
    const FactorizedTableSchema& getProbeSchema() const { return probeTable.schema; }
    // Writes the tuples to disk and clears the table if it takes too much memory.
    void addProbeTuples(FactorizedTable& table);
    void spillProbeTuples(FactorizedTable& table);

    // A thread that probes must call beginProbe before it asks for tuples, and endProbe once there
    // are no more or if it stops earlier.
    void beginProbe();
    void endProbe();
    // Calls endProbe and returns once all threads have done so.
    void endProbeAndWait(JoinHashTable& sharedHashTable);

    // Waits until there is memory for another partition. Returns nothing if there is none left.
    std::optional<common::idx_t> startNextPartition();
    void loadBuildTuples(common::idx_t partitionIdx, JoinHashTable& hashTable);
    std::unique_ptr<SpilledTuples::Reader> readProbeTuples(common::idx_t partitionIdx) const;
    void finishPartition(common::idx_t partitionIdx);

    // Frees the disk space. A cached plan keeps this object after the query.
    void close();

private:
    uint64_t getMaxMemory() const;
    uint64_t getFreeMemory() const;
    uint64_t getMaxMemoryPerThread() const;
    void startSpilling();
    bool isWorthSpilling(uint64_t memoryOfJoin) const;
    void spillLateIfNecessary(JoinHashTable& sharedHashTable);
    std::unique_ptr<SpilledTuples> createFile(const Table& table) const;
    uint64_t getNumHashSlots(uint64_t numTuples) const;
    uint64_t getMemoryToLoad(common::idx_t partitionIdx) const;
    void choosePartitionsToLoad();
    void createTasks(JoinHashTable& sharedHashTable);

private:
    storage::MemoryManager* memoryManager;
    common::VirtualFileSystem* vfs;
    const main::DBConfig* dbConfig;
    const std::string databasePath;
    const uint64_t maxNumThreads;
    const Table buildTable;
    const Table probeTable;

    const bool isSpillable;
    std::atomic<bool> canSpill;
    std::atomic<bool> spilled = false;
    std::atomic<uint64_t> numBuildTuples = 0;
    std::unique_ptr<SpilledTuples> buildTuples;
    std::unique_ptr<SpilledTuples> probeTuples;

    bool isPrepared = false;
    std::array<bool, SpilledTuples::NUM_PARTITIONS> loaded{};
    std::vector<common::idx_t> partitionsToLoad;
    SharedWork spillWork;
    SharedWork loadWork;
    SharedWork slotWork;

    std::mutex prepareMtx;
    std::mutex mtx;
    std::condition_variable probeEnded;
    uint64_t numProbingThreads = 0;
    std::unique_ptr<MemoryBoundTasks> tasks;
};

} // namespace processor
} // namespace lbug
