#pragma once

#include <memory>
#include <optional>
#include <vector>

#include "common/in_mem_overflow_buffer.h"
#include "common/vector/value_vector.h"
#include "processor/data_pos.h"
#include "processor/operator/hash_join/hash_join_spiller.h"
#include "processor/operator/hash_join/join_hash_table.h"
#include "processor/result/factorized_table.h"
#include "processor/result/result_set.h"

namespace lbug {
namespace processor {

// How probe tuples are stored on disk. The columns of the table are the expressions in scope,
// followed by the multiplicity and the hash of the keys. Columns of the key group are flat.
struct SpilledProbeInfo {
    struct Group {
        data_chunk_pos_t pos;
        bool isFlat;
    };

    std::vector<DataPos> columnsPos;
    std::vector<Group> groups;
    data_chunk_pos_t keyGroupPos = 0;

    // Whether a vector of keys can hold tuples from different batches.
    bool canCombineTuples() const { return groups.size() == 1 && !groups[0].isFlat; }
};

// The probe side of a spilled hash join in one thread. First writes the tuples to disk that match a
// partition that is not in memory, then reads them back partition by partition.
class SpilledProbe {
public:
    SpilledProbe(HashJoinSpiller& spiller, const SpilledProbeInfo& info,
        std::vector<common::ValueVector*> keyVectors, ResultSet& resultSet,
        JoinHashTable& sharedHashTable, storage::MemoryManager& memoryManager);
    ~SpilledProbe();

    // The table to probe with the current tuples.
    JoinHashTable& getHashTable() { return partition ? *partitionHashTable : sharedHashTable; }

    // Has to be called before each call of getNextTuples that follows an output of the join.
    void rememberSelVectors();
    // Gets tuples from the function until it returns false, and then from disk.
    template<typename FUNC>
    bool getNextTuples(FUNC&& getNextInput) {
        if (!inputEnded) {
            if (getNextInput()) {
                return true;
            }
            endInput();
        }
        return readNextTuples();
    }
    // Takes the tuples out of the key vectors that have to be joined later. Returns whether any are
    // left.
    bool keepLoadedTuples() { return inputEnded || spillTuples(); }

private:
    bool spillTuples();
    void endInput();
    void appendTuples(const common::ValueVector& hashes);
    bool readNextTuples();
    bool loadNextPartition();
    void readFromBatch();
    uint64_t getNumTuplesToCombine() const;

private:
    HashJoinSpiller& spiller;
    const SpilledProbeInfo& info;
    ResultSet& resultSet;
    JoinHashTable& sharedHashTable;
    std::vector<common::ValueVector*> keyVectors;
    std::vector<common::ValueVector*> columns;
    std::vector<uint32_t> columnIdxs;
    common::ValueVector multiplicity;

    FactorizedTable tuplesToSpill;
    bool inputEnded = false;
    // The operators above write to and read from these for as long as the pipeline runs.
    std::vector<std::shared_ptr<common::SelectionVector>> selVectors;

    std::optional<common::idx_t> partition;
    std::unique_ptr<JoinHashTable> partitionHashTable;
    std::unique_ptr<SpilledTuples::Reader> reader;
    std::unique_ptr<FactorizedTable> batch;
    common::InMemOverflowBuffer batchOverflow;
    uint64_t nextTupleInBatch = 0;
    std::unique_ptr<uint8_t*[]> tuplesToRead;
    std::shared_ptr<common::SelectionVector> selVectorToSpill;
};

} // namespace processor
} // namespace lbug
