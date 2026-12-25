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

static uint64_t getPartitionOfTuple(const uint8_t* tuple, ft_col_offset_t hashOffset) {
    hash_t hash = 0;
    memcpy(&hash, tuple + hashOffset, sizeof(hash));
    return SpilledTuples::getPartitionIdx(hash);
}

// The values of an unflat column are followed by their null bits.
template<typename BYTE, typename FUNC>
static void forEachListElement(const LogicalType& type, BYTE* values, uint64_t numValues,
    FUNC&& func) {
    if (!RowOverflow::mayHaveOverflow(type)) {
        return;
    }
    const auto valueSize = LogicalTypeUtils::getRowLayoutSize(type);
    const auto* nullBytes = values + numValues * valueSize;
    for (uint64_t i = 0; i < numValues; i++) {
        if (!NullBuffer::isNull(nullBytes, i)) {
            func(values + i * valueSize);
        }
    }
}

static uint64_t getNumBytesOfList(const LogicalType& type, uint64_t numValues) {
    return numValues * LogicalTypeUtils::getRowLayoutSize(type) +
           NullBuffer::getNumBytesForNullValues(numValues);
}

static void writeList(const LogicalType& type, const uint8_t* value, RowOverflowWriter& writer) {
    overflow_value_t list;
    memcpy(&list, value, sizeof(list));
    writer.write(list.value, getNumBytesOfList(type, list.numElements));
    forEachListElement(type, static_cast<const uint8_t*>(list.value), list.numElements,
        [&](const uint8_t* element) { RowOverflow::write(type, element, writer); });
}

static void readList(const LogicalType& type, uint8_t* value, RowOverflowReader& reader) {
    overflow_value_t list;
    memcpy(&list, value, sizeof(list));
    list.value = reader.read(getNumBytesOfList(type, list.numElements));
    memcpy(value, &list, sizeof(list));
    forEachListElement(type, list.value, list.numElements,
        [&](uint8_t* element) { RowOverflow::read(type, element, reader); });
}

void SpilledTuples::addOverflowColumns(const FactorizedTableSchema& schema,
    const std::vector<LogicalType>& columnTypes, std::vector<OverflowColumn>& overflowColumns) {
    for (auto i = 0u; i < columnTypes.size(); i++) {
        const auto isFlat = schema.getColumn(i)->isFlat();
        if (isFlat && !RowOverflow::mayHaveOverflow(columnTypes[i])) {
            continue;
        }
        const auto type = std::make_shared<LogicalType>(columnTypes[i].copy());
        const auto write = isFlat ? RowOverflow::write : writeList;
        const auto read = isFlat ? RowOverflow::read : readList;
        overflowColumns.push_back({i,
            [type, write](const uint8_t* value, RowOverflowWriter& writer) {
                write(*type, value, writer);
            },
            [type, read](uint8_t* value, RowOverflowReader& reader) {
                read(*type, value, reader);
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
      file{std::move(file)}, schema{schema.copy()}, overflowColumns{std::move(overflowColumns)} {
    for (const auto& column : this->overflowColumns) {
        if (isList(column)) {
            listOffsets.push_back(schema.getColOffset(column.columnIdx));
        }
    }
}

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
    for (uint64_t i = 0; i < getNumBatches(numTuples); i++) {
        appendBatch(table, i, numTuples, hashOffset);
    }
}

void SpilledTuples::appendBatch(const FactorizedTable& table, uint64_t batchIdx, uint64_t numTuples,
    ft_col_offset_t hashOffset) {
    const auto start = batchIdx * MAX_BATCH_SIZE;
    const auto end = std::min(start + MAX_BATCH_SIZE, numTuples);
    // Sorts the tuples by partition, so that each partition is locked once.
    std::array<uint64_t, NUM_PARTITIONS + 1> ends{};
    for (auto i = start; i < end; i++) {
        ends[getPartitionOfTuple(table.getTuple(i), hashOffset) + 1]++;
    }
    for (uint64_t i = 0; i < NUM_PARTITIONS; i++) {
        ends[i + 1] += ends[i];
    }
    auto next = ends;
    std::vector<const uint8_t*> tuples(end - start);
    for (auto i = start; i < end; i++) {
        const auto* tuple = table.getTuple(i);
        tuples[next[getPartitionOfTuple(tuple, hashOffset)]++] = tuple;
    }
    for (uint64_t i = 0; i < NUM_PARTITIONS; i++) {
        if (ends[i] == ends[i + 1]) {
            continue;
        }
        std::lock_guard lock{partitions[i].mtx};
        appendTuples(partitions[i], std::span{tuples}.subspan(ends[i], ends[i + 1] - ends[i]));
    }
}

bool SpilledTuples::isList(const OverflowColumn& column) const {
    return !schema.getColumn(column.columnIdx)->isFlat();
}

bool SpilledTuples::haveSameLists(const uint8_t* tuple, const uint8_t* otherTuple) const {
    return std::ranges::all_of(listOffsets, [&](auto offset) {
        return memcmp(tuple + offset, otherTuple + offset, sizeof(overflow_value_t)) == 0;
    });
}

void SpilledTuples::appendTuples(Partition& partition, std::span<const uint8_t* const> tuples) {
    struct Writer final : RowOverflowWriter {
        SpilledTuples& spilledTuples;
        Partition& partition;

        Writer(SpilledTuples& spilledTuples, Partition& partition)
            : spilledTuples{spilledTuples}, partition{partition} {}
        void write(const uint8_t* data, uint64_t numBytes) override {
            spilledTuples.appendBytes(partition, data, numBytes);
        }
    } writer{*this, partition};

    auto hasSameLists = false;
    for (uint64_t i = 0; i < tuples.size(); i++) {
        appendBytes(partition, tuples[i], schema.getNumBytesPerTuple());
        forEachOverflowValue(tuples[i], [&](const OverflowColumn& column, const uint8_t* value) {
            if (!hasSameLists || !isList(column)) {
                column.write(value, writer);
            }
        });
        if (!listOffsets.empty()) {
            hasSameLists = i + 1 < tuples.size() && haveSameLists(tuples[i], tuples[i + 1]);
            const auto byte = static_cast<uint8_t>(hasSameLists);
            appendBytes(partition, &byte, sizeof(byte));
        }
    }
    partition.numTuples += tuples.size();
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

SpilledTuples::Reader::Reader(const SpilledTuples& tuples, uint64_t partitionIdx)
    : tuples{tuples}, partitionIdx{partitionIdx},
      numTuplesLeft{tuples.partitions[partitionIdx].numTuples},
      buffer{tuples.memoryManager.allocateBuffer(false, tuples.bufferSize)} {}

SpilledTuples::Reader::~Reader() = default;

// The runs of a partition are one stream of bytes.
void SpilledTuples::Reader::readBytes(uint8_t* output, uint64_t numBytes) {
    const auto& runs = tuples.partitions[partitionIdx].runs;
    while (numBytes > 0) {
        if (posInBuffer == numBytesInBuffer) {
            DASSERT(nextRun < runs.size());
            const auto& run = runs[nextRun++];
            tuples.file->readFromFile(buffer->getData(), run.numBytes, run.fileOffset);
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

bool SpilledTuples::Reader::readHasSameLists() {
    uint8_t byte = 0;
    if (!tuples.listOffsets.empty()) {
        readBytes(&byte, sizeof(byte));
    }
    return byte != 0;
}

std::unique_ptr<FactorizedTable> SpilledTuples::Reader::readBatch(
    const std::function<uint8_t*(uint64_t)>& allocateOverflow) {
    if (numTuplesLeft == 0) {
        return nullptr;
    }
    struct OverflowReader final : RowOverflowReader {
        Reader& reader;
        const std::function<uint8_t*(uint64_t)>& allocate;
        uint64_t numBytesRead = 0;

        OverflowReader(Reader& reader, const std::function<uint8_t*(uint64_t)>& allocate)
            : reader{reader}, allocate{allocate} {}
        uint8_t* read(uint64_t numBytes) override {
            numBytesRead += numBytes;
            auto* data = allocate(numBytes);
            reader.readBytes(data, numBytes);
            return data;
        }
    } overflowReader{*this, allocateOverflow};

    auto batch = std::make_unique<FactorizedTable>(&tuples.memoryManager, tuples.schema.copy());
    const auto isFull = [&] {
        return batch->getNumTuples() >= batch->getNumTuplesPerBlock() ||
               overflowReader.numBytesRead >= MAX_BATCH_OVERFLOW;
    };
    const uint8_t* previousTuple = nullptr;
    auto hasSameLists = false;
    // The overflow of a batch can be freed before the next one is read.
    while (numTuplesLeft > 0 && (hasSameLists || !isFull())) {
        auto* tuple = batch->appendEmptyTuple();
        readBytes(tuple, tuples.schema.getNumBytesPerTuple());
        tuples.forEachOverflowValue(tuple, [&](const OverflowColumn& column, uint8_t* value) {
            if (!hasSameLists || !tuples.isList(column)) {
                column.read(value, overflowReader);
            }
        });
        if (hasSameLists) {
            for (const auto offset : tuples.listOffsets) {
                memcpy(tuple + offset, previousTuple + offset, sizeof(overflow_value_t));
            }
        }
        hasSameLists = readHasSameLists();
        previousTuple = tuple;
        numTuplesLeft--;
    }
    return batch;
}

void SpilledTuples::read(uint64_t partitionIdx,
    const std::function<uint8_t*(uint64_t)>& allocateOverflow,
    const std::function<void(FactorizedTable&&)>& consumeBatch) const {
    Reader reader{*this, partitionIdx};
    while (auto batch = reader.readBatch(allocateOverflow)) {
        consumeBatch(std::move(*batch));
    }
}

} // namespace processor
} // namespace lbug
