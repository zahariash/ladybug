#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "common/types/types.h"
#include "processor/result/factorized_table_schema.h"
#include <span>

namespace lbug {
namespace common {
struct FileInfo;
class RowOverflowReader;
class RowOverflowWriter;
class VirtualFileSystem;
} // namespace common
namespace storage {
class MemoryBuffer;
class MemoryManager;
} // namespace storage
namespace processor {
class FactorizedTable;

// Tuples of a FactorizedTable, split by hash into partitions and written to a temporary file, for
// an operator whose data outgrows the buffer pool. All partitions are written first, then each can
// be read back on its own, and equal hashes are in the same one.
//
// A tuple is stored as its row bytes followed by the memory that its overflow columns point to.
// Rows appended together can share the lists of unflat columns, and a byte after each row tells
// whether the next one has the same lists, which are then not repeated. The file is only valid
// within this process, since rows can hold other pointers, e.g. to a vtable.
class SpilledTuples {
public:
    static constexpr uint64_t NUM_PARTITIONS = 256;

    // A column whose values point to memory outside of the row.
    struct OverflowColumn {
        ft_col_idx_t columnIdx;
        std::function<void(const uint8_t* value, common::RowOverflowWriter& writer)> write;
        std::function<void(uint8_t* value, common::RowOverflowReader& reader)> read;
    };
    // Appends the columns that have overflow, given the types of the first columns of a table.
    static void addOverflowColumns(const FactorizedTableSchema& schema,
        const std::vector<common::LogicalType>& columnTypes,
        std::vector<OverflowColumn>& overflowColumns);

    // Hash tables use the lowest bits for the slot and the highest for the fingerprint.
    static uint64_t getPartitionIdx(common::hash_t hash) { return (hash >> 40) % NUM_PARTITIONS; }

    // Memory for the buffers of one object while tuples are appended.
    static uint64_t getMemoryForBuffers(const storage::MemoryManager& memoryManager);

    // Returns nullptr if the temporary file cannot be created.
    static std::unique_ptr<SpilledTuples> tryCreate(storage::MemoryManager& memoryManager,
        common::VirtualFileSystem& vfs, const std::string& databasePath,
        const FactorizedTableSchema& schema, std::vector<OverflowColumn> overflowColumns);
    ~SpilledTuples();

    // Copies the first numTuples tuples. Can be called by several threads.
    void append(const FactorizedTable& table, uint64_t numTuples, ft_col_offset_t hashOffset);
    // The same for a part of the tuples, so that threads can share out a table.
    static uint64_t getNumBatches(uint64_t numTuples) {
        return (numTuples + MAX_BATCH_SIZE - 1) / MAX_BATCH_SIZE;
    }
    void appendBatch(const FactorizedTable& table, uint64_t batchIdx, uint64_t numTuples,
        ft_col_offset_t hashOffset);
    // The tuples appended between these two calls are read before those appended until then.
    void beginEarlierTuples();
    void endEarlierTuples();
    // Has to be called after the last append.
    void finishAppending();

    // Reads the tuples of a partition, in the order in which each thread appended them.
    class Reader {
    public:
        Reader(const SpilledTuples& tuples, uint64_t partitionIdx);
        ~Reader();

        // Returns nullptr after the last tuple. Batches are kept small, also if tuples are large.
        // Overflow is allocated by allocateOverflow.
        std::unique_ptr<FactorizedTable> readBatch(
            const std::function<uint8_t*(uint64_t)>& allocateOverflow);

    private:
        static constexpr uint64_t MAX_BATCH_OVERFLOW = 1024 * 1024;

        void readBytes(uint8_t* output, uint64_t numBytes);
        bool readHasSameLists();

        const SpilledTuples& tuples;
        const uint64_t partitionIdx;
        uint64_t numTuplesLeft;
        uint64_t nextRun = 0;
        std::unique_ptr<storage::MemoryBuffer> buffer;
        uint64_t numBytesInBuffer = 0;
        uint64_t posInBuffer = 0;
    };

    // Passes the tuples of the partition to the consumer in batches, in the order in which each
    // thread appended them. Overflow is allocated by allocateOverflow and not freed with the batch.
    void read(uint64_t partitionIdx, const std::function<uint8_t*(uint64_t)>& allocateOverflow,
        const std::function<void(FactorizedTable&&)>& consumeBatch) const;

    // Frees the disk space. No partition can be read afterwards.
    void close();

    uint64_t getNumTuples(uint64_t partitionIdx) const {
        return partitions[partitionIdx].numTuples;
    }
    uint64_t getNumBytes(uint64_t partitionIdx) const { return partitions[partitionIdx].numBytes; }

private:
    static constexpr uint64_t MAX_BATCH_SIZE = 64 * 1024;

    struct Run {
        uint64_t fileOffset;
        uint64_t numBytes;
    };
    struct Partition {
        std::mutex mtx;
        std::unique_ptr<storage::MemoryBuffer> buffer;
        uint64_t numBytesInBuffer = 0;
        std::vector<Run> runs;
        uint64_t numRunsBeforeEarlierTuples = 0;
        uint64_t numTuples = 0;
        uint64_t numBytes = 0;
    };

    SpilledTuples(storage::MemoryManager& memoryManager, common::VirtualFileSystem& vfs,
        std::unique_ptr<common::FileInfo> file, const FactorizedTableSchema& schema,
        std::vector<OverflowColumn> overflowColumns);

    void appendTuples(Partition& partition, std::span<const uint8_t* const> tuples);
    bool haveSameLists(const uint8_t* tuple, const uint8_t* otherTuple) const;
    bool isList(const OverflowColumn& column) const;
    void appendBytes(Partition& partition, const uint8_t* data, uint64_t numBytes);
    void writeBuffer(Partition& partition);
    // Calls func(column, value) for the overflow columns of the tuple that are not null.
    template<typename BYTE, typename FUNC>
    void forEachOverflowValue(BYTE* tuple, FUNC&& func) const;

    storage::MemoryManager& memoryManager;
    uint64_t bufferSize;
    common::VirtualFileSystem& vfs;
    std::unique_ptr<common::FileInfo> file;
    std::atomic<uint64_t> fileSize = 0;
    FactorizedTableSchema schema;
    std::vector<OverflowColumn> overflowColumns;
    // Offsets of the unflat columns in a row.
    std::vector<ft_col_offset_t> listOffsets;
    std::array<Partition, NUM_PARTITIONS> partitions;
};

} // namespace processor
} // namespace lbug
