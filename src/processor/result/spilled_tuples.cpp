#include "processor/result/spilled_tuples.h"

#include <algorithm>
#include <random>

#include "common/exception/exception.h"
#include "common/file_system/virtual_file_system.h"
#include "common/null_buffer.h"
#include "common/vector/row_overflow.h"
#include "processor/result/factorized_table.h"
#include "storage/buffer_manager/buffer_manager.h"
#include "storage/buffer_manager/memory_manager.h"
#include "storage/storage_utils.h"
#include <bit>
#include <format>

using namespace lbug::common;
using namespace lbug::storage;

namespace lbug {
namespace processor {

static_assert(std::has_single_bit(SpilledTuples::NUM_PARTITIONS));

// The buffers of all partitions together take at most 1/32 of a small pool.
static uint64_t getBufferSize(const MemoryManager& memoryManager) {
    const auto maxSize =
        memoryManager.getBufferManager()->getMemoryLimit() / 32 / SpilledTuples::NUM_PARTITIONS;
    return std::clamp<uint64_t>(std::bit_floor(maxSize), 4 * 1024, 64 * 1024);
}

uint64_t SpilledTuples::getMemoryForBuffers(const MemoryManager& memoryManager) {
    return NUM_PARTITIONS * getBufferSize(memoryManager);
}

// Hash tables use the lowest bits for the slot and the highest for the fingerprint.
static uint64_t getPartitionIdx(const uint8_t* tuple, ft_col_offset_t hashOffset) {
    hash_t hash = 0;
    memcpy(&hash, tuple + hashOffset, sizeof(hash));
    return (hash >> 40) % SpilledTuples::NUM_PARTITIONS;
}

void SpilledTuples::addOverflowColumns(const std::vector<LogicalType>& columnTypes,
    std::vector<OverflowColumn>& overflowColumns) {
    for (auto i = 0u; i < columnTypes.size(); i++) {
        if (!RowOverflow::mayHaveOverflow(columnTypes[i])) {
            continue;
        }
        const auto type = std::make_shared<LogicalType>(columnTypes[i].copy());
        overflowColumns.push_back({i,
            [type](const uint8_t* value, RowOverflowWriter& writer) {
                RowOverflow::write(*type, value, writer);
            },
            [type](uint8_t* value, RowOverflowReader& reader) {
                RowOverflow::read(*type, value, reader);
            }});
    }
}

std::unique_ptr<SpilledTuples> SpilledTuples::tryCreate(MemoryManager& memoryManager,
    VirtualFileSystem& vfs, const std::string& databasePath, const FactorizedTableSchema& schema,
    std::vector<OverflowColumn> overflowColumns) {
    // Several processes can have the database open for reading.
    const auto path =
        std::format("{}.{}", StorageUtils::getTmpFilePath(databasePath), std::random_device{}());
    std::unique_ptr<FileInfo> file;
    try {
        file = vfs.openFile(path, FileOpenFlags(FileFlags::READ_ONLY | FileFlags::WRITE |
                                                FileFlags::CREATE_AND_TRUNCATE_IF_EXISTS));
#ifndef _WIN32
        // An unlinked file disappears with the process, also after a crash.
        vfs.removeFileIfExists(path);
#endif
    } catch (const Exception&) {
        return nullptr;
    }
    return std::unique_ptr<SpilledTuples>(
        new SpilledTuples(memoryManager, vfs, std::move(file), schema, std::move(overflowColumns)));
}

SpilledTuples::SpilledTuples(MemoryManager& memoryManager, VirtualFileSystem& vfs,
    std::unique_ptr<FileInfo> file, const FactorizedTableSchema& schema,
    std::vector<OverflowColumn> overflowColumns)
    : memoryManager{memoryManager}, bufferSize{getBufferSize(memoryManager)}, vfs{vfs},
      file{std::move(file)}, schema{schema.copy()}, overflowColumns{std::move(overflowColumns)} {}

SpilledTuples::~SpilledTuples() {
    close();
}

void SpilledTuples::close() {
    if (!file) {
        return;
    }
#ifdef _WIN32
    const auto path = file->path;
    file.reset();
    try {
        vfs.removeFileIfExists(path);
    } catch (const Exception&) {} // NOLINT(bugprone-empty-catch): Nothing else can be done.
#else
    file.reset();
#endif
    memoryManager.getBufferManager()->getSpillSpace().release(fileSize);
}

template<typename BYTE, typename FUNC>
void SpilledTuples::forEachOverflowValue(BYTE* tuple, FUNC&& func) const {
    for (const auto& column : overflowColumns) {
        if (!NullBuffer::isNull(tuple + schema.getNullMapOffset(), column.columnIdx)) {
            func(column, tuple + schema.getColOffset(column.columnIdx));
        }
    }
}

void SpilledTuples::append(const FactorizedTable& table, uint64_t numTuples,
    ft_col_offset_t hashOffset) {
    for (uint64_t start = 0; start < numTuples; start += MAX_BATCH_SIZE) {
        appendBatch(table, start, std::min(start + MAX_BATCH_SIZE, numTuples), hashOffset);
    }
}

void SpilledTuples::appendBatch(const FactorizedTable& table, uint64_t start, uint64_t end,
    ft_col_offset_t hashOffset) {
    // Sorts the tuples by partition, so that each partition is locked once.
    std::array<uint64_t, NUM_PARTITIONS + 1> ends{};
    for (auto i = start; i < end; i++) {
        ends[getPartitionIdx(table.getTuple(i), hashOffset) + 1]++;
    }
    for (uint64_t i = 0; i < NUM_PARTITIONS; i++) {
        ends[i + 1] += ends[i];
    }
    auto next = ends;
    std::vector<const uint8_t*> tuples(end - start);
    for (auto i = start; i < end; i++) {
        const auto* tuple = table.getTuple(i);
        tuples[next[getPartitionIdx(tuple, hashOffset)]++] = tuple;
    }
    for (uint64_t i = 0; i < NUM_PARTITIONS; i++) {
        if (ends[i] == ends[i + 1]) {
            continue;
        }
        auto& partition = partitions[i];
        std::lock_guard lock{partition.mtx};
        for (auto j = ends[i]; j < ends[i + 1]; j++) {
            appendTuple(partition, tuples[j]);
        }
    }
}

void SpilledTuples::appendTuple(Partition& partition, const uint8_t* tuple) {
    struct Writer final : RowOverflowWriter {
        SpilledTuples& tuples;
        Partition& partition;

        Writer(SpilledTuples& tuples, Partition& partition)
            : tuples{tuples}, partition{partition} {}
        void write(const uint8_t* data, uint64_t numBytes) override {
            tuples.appendBytes(partition, data, numBytes);
        }
    } writer{*this, partition};

    appendBytes(partition, tuple, schema.getNumBytesPerTuple());
    forEachOverflowValue(tuple,
        [&](const OverflowColumn& column, const uint8_t* value) { column.write(value, writer); });
    partition.numTuples++;
}

void SpilledTuples::appendBytes(Partition& partition, const uint8_t* data, uint64_t numBytes) {
    partition.numBytes += numBytes;
    while (numBytes > 0) {
        if (!partition.buffer) {
            partition.buffer = memoryManager.allocateBuffer(false, bufferSize);
        }
        const auto numBytesToCopy = std::min(numBytes, bufferSize - partition.numBytesInBuffer);
        memcpy(partition.buffer->getData() + partition.numBytesInBuffer, data, numBytesToCopy);
        partition.numBytesInBuffer += numBytesToCopy;
        data += numBytesToCopy;
        numBytes -= numBytesToCopy;
        if (partition.numBytesInBuffer == bufferSize) {
            writeBuffer(partition);
        }
    }
}

void SpilledTuples::writeBuffer(Partition& partition) {
    const auto numBytes = partition.numBytesInBuffer;
    memoryManager.getBufferManager()->getSpillSpace().reserve(numBytes, file->path);
    const auto fileOffset = fileSize.fetch_add(numBytes);
    file->writeFile(partition.buffer->getData(), numBytes, fileOffset);
    partition.runs.push_back({fileOffset, numBytes});
    partition.numBytesInBuffer = 0;
}

void SpilledTuples::finishAppending() {
    for (auto& partition : partitions) {
        if (partition.numBytesInBuffer > 0) {
            writeBuffer(partition);
        }
        partition.buffer.reset();
    }
}

void SpilledTuples::beginEarlierTuples() {
    finishAppending();
    for (auto& partition : partitions) {
        partition.numRunsBeforeEarlierTuples = partition.runs.size();
    }
}

void SpilledTuples::endEarlierTuples() {
    finishAppending();
    for (auto& partition : partitions) {
        const auto firstEarlierRun = static_cast<int64_t>(partition.numRunsBeforeEarlierTuples);
        std::rotate(partition.runs.begin(), partition.runs.begin() + firstEarlierRun,
            partition.runs.end());
    }
}

namespace {

// Reads the runs of a partition as one stream of bytes.
class RunReader {
public:
    RunReader(std::unique_ptr<MemoryBuffer> buffer, FileInfo& file, uint64_t numRuns)
        : file{file}, numRuns{numRuns}, buffer{std::move(buffer)} {}

    template<typename GET_RUN>
    void read(uint8_t* output, uint64_t numBytes, GET_RUN&& getRun) {
        while (numBytes > 0) {
            if (posInBuffer == numBytesInBuffer) {
                DASSERT(nextRun < numRuns);
                const auto& run = getRun(nextRun++);
                file.readFromFile(buffer->getData(), run.numBytes, run.fileOffset);
                numBytesInBuffer = run.numBytes;
                posInBuffer = 0;
            }
            const auto numBytesToCopy = std::min(numBytes, numBytesInBuffer - posInBuffer);
            memcpy(output, buffer->getData() + posInBuffer, numBytesToCopy);
            posInBuffer += numBytesToCopy;
            output += numBytesToCopy;
            numBytes -= numBytesToCopy;
        }
    }

private:
    FileInfo& file;
    uint64_t numRuns;
    uint64_t nextRun = 0;
    std::unique_ptr<MemoryBuffer> buffer;
    uint64_t numBytesInBuffer = 0;
    uint64_t posInBuffer = 0;
};

class OverflowReader final : public RowOverflowReader {
public:
    explicit OverflowReader(std::function<uint8_t*(uint64_t)> readBytes)
        : readBytes{std::move(readBytes)} {}

    uint8_t* read(uint64_t numBytes) override { return readBytes(numBytes); }

private:
    std::function<uint8_t*(uint64_t)> readBytes;
};

} // namespace

void SpilledTuples::read(uint64_t partitionIdx,
    const std::function<uint8_t*(uint64_t)>& allocateOverflow,
    const std::function<void(FactorizedTable&&)>& consumeBatch) const {
    const auto& partition = partitions[partitionIdx];
    RunReader runReader{memoryManager.allocateBuffer(false, bufferSize), *file,
        partition.runs.size()};
    const auto getRun = [&](uint64_t runIdx) -> const Run& { return partition.runs[runIdx]; };
    OverflowReader overflowReader{[&](uint64_t numBytes) {
        auto* data = allocateOverflow(numBytes);
        runReader.read(data, numBytes, getRun);
        return data;
    }};
    auto numTuplesLeft = partition.numTuples;
    while (numTuplesLeft > 0) {
        FactorizedTable batch{&memoryManager, schema.copy()};
        const auto numTuples = std::min(numTuplesLeft, batch.getNumTuplesPerBlock());
        for (uint64_t i = 0; i < numTuples; i++) {
            auto* tuple = batch.appendEmptyTuple();
            runReader.read(tuple, schema.getNumBytesPerTuple(), getRun);
            forEachOverflowValue(tuple, [&](const OverflowColumn& column, uint8_t* value) {
                column.read(value, overflowReader);
            });
        }
        numTuplesLeft -= numTuples;
        consumeBatch(std::move(batch));
    }
}

} // namespace processor
} // namespace lbug
