#include "processor/operator/order_by/sorted_runs.h"

#include <algorithm>
#include <numeric>

#include "common/constants.h"
#include "common/exception/interrupt.h"
#include "common/system_config.h"
#include "common/vector/row_overflow.h"
#include "main/client_context.h"
#include "storage/buffer_manager/memory_manager.h"

using namespace lbug::common;
using namespace lbug::storage;

namespace lbug {
namespace processor {

static constexpr uint64_t INTERRUPT_CHECK_INTERVAL = 1024;

static bool isKeyLess(const SortedRunFormat& format, const uint8_t* leftKey,
    const uint8_t* rightKey, const auto& getRow) {
    if (format.strKeyColsInfo.empty()) {
        return memcmp(leftKey, rightKey, format.numKeyBytes) < 0;
    }
    return isKeyWithStringsGreater(rightKey, leftKey, format.numKeyBytes, format.strKeyColsInfo,
        [&](const uint8_t* key, const StrKeyColInfo& column) {
            string_t value;
            memcpy(&value, getRow(key) + column.colOffsetInFT, sizeof(value));
            return value;
        });
}

namespace {

struct StreamWriter final : RowOverflowWriter {
    SpillFile& file;
    SpilledStream& stream;
    const uint64_t blockSize;

    StreamWriter(SpillFile& file, SpilledStream& stream, uint64_t blockSize)
        : file{file}, stream{stream}, blockSize{blockSize} {}
    void write(const uint8_t* data, uint64_t numBytes) override {
        stream.append(file, blockSize, data, numBytes);
    }
};

struct SizeCounter final : RowOverflowWriter {
    uint64_t numBytes = 0;

    void write(const uint8_t* /*data*/, uint64_t numBytes_) override { numBytes += numBytes_; }
};

struct BufferReader final : RowOverflowReader {
    uint8_t* next;

    explicit BufferReader(uint8_t* next) : next{next} {}
    uint8_t* read(uint64_t numBytes) override {
        auto* data = next;
        next += numBytes;
        return data;
    }
};

} // namespace

SortedRun SortedRunFormat::write(SpillFile& file, const FactorizedTable& table,
    std::span<const std::shared_ptr<DataBlock>> keyBlocks,
    const main::ClientContext& context) const {
    const auto keyStride = numKeyBytes + OrderByConstants::NUM_BYTES_FOR_PAYLOAD_IDX;
    std::vector<std::span<const uint8_t>> keys;
    for (const auto& block : keyBlocks) {
        keys.emplace_back(block->getData(), static_cast<uint64_t>(block->numTuples) * keyStride);
    }
    const auto getRow = [&](const uint8_t* key) {
        const auto* payloadIdx = key + numKeyBytes;
        const auto blockIdx =
            static_cast<ft_tuple_idx_t>(OrderByKeyEncoder::getEncodedFTBlockIdx(payloadIdx));
        return table.getTuple(blockIdx * table.getNumTuplesPerBlock() +
                              OrderByKeyEncoder::getEncodedFTBlockOffset(payloadIdx));
    };
    LoserTree tree{static_cast<idx_t>(keys.size()), [&](idx_t left, idx_t right) {
                       return !keys[left].empty() &&
                              (keys[right].empty() ||
                                  isKeyLess(*this, keys[left].data(), keys[right].data(), getRow));
                   }};
    SortedRun run;
    StreamWriter writer{file, run.stream, blockSize};
    for (auto next = tree.getSmallest(); !keys[next].empty(); next = tree.getSmallest()) {
        const auto* key = keys[next].data();
        const auto* row = getRow(key);
        const auto writeOverflow = [&](RowOverflowWriter& overflowWriter) {
            SpilledTuples::forEachOverflowValue(schema, overflowColumns, row,
                [&](const auto& column, const uint8_t* value) {
                    column.write(value, overflowWriter);
                });
        };
        SizeCounter size;
        writeOverflow(size);
        size.numBytes += numKeyBytes + schema.getNumBytesPerTuple();
        writer.write(reinterpret_cast<const uint8_t*>(&size.numBytes), sizeof(size.numBytes));
        writer.write(key, numKeyBytes);
        writer.write(row, schema.getNumBytesPerTuple());
        writeOverflow(writer);
        run.numTuples++;
        if (run.numTuples % INTERRUPT_CHECK_INTERVAL == 0 && context.interrupted()) {
            throw InterruptException{};
        }
        keys[next] = keys[next].subspan(keyStride);
        tree.update();
    }
    run.stream.flush(file);
    return run;
}

// Reads the rows of a run into a buffer, where they stay valid until it is refilled.
class SortedRunsScanner::Cursor {
public:
    Cursor(const SpillFile& file, const SortedRunFormat& format, const SortedRun& run,
        uint64_t bufferSize)
        : memoryManager{file.getMemoryManager()}, format{format}, stream{file, run.stream},
          maxBlockSize{run.stream.getMaxBlockSize()}, numTuplesLeft{run.numTuples},
          buffer{memoryManager.allocateBuffer(false, bufferSize)} {
        if (!next()) {
            refill();
        }
    }

    // Is nullptr after the last row.
    const uint8_t* getKey() const { return key; }
    uint8_t* getRow() const { return key + format.numKeyBytes; }

    // Moves to the next row. Returns false if the buffer has to be refilled for that.
    bool next() {
        if (numTuplesLeft == 0) {
            key = nullptr;
            return true;
        }
        uint64_t size = 0;
        if (end - pos < sizeof(size)) {
            return false;
        }
        memcpy(&size, buffer->getData() + pos, sizeof(size));
        if (end - pos - sizeof(size) < size) {
            neededSize = sizeof(size) + size;
            return false;
        }
        key = buffer->getData() + pos + sizeof(size);
        pos += sizeof(size) + size;
        numTuplesLeft--;
        BufferReader reader{getRow() + format.schema.getNumBytesPerTuple()};
        SpilledTuples::forEachOverflowValue(format.schema, format.overflowColumns, getRow(),
            [&](const auto& column, uint8_t* value) { column.read(value, reader); });
        return true;
    }

    // Moves to the next row after next has failed to.
    void refill() {
        do {
            const auto numBytesLeft = end - pos;
            const auto* bytesLeft = buffer->getData() + pos;
            neededSize = std::max(neededSize, numBytesLeft + maxBlockSize);
            if (neededSize > buffer->getBuffer().size()) {
                auto largerBuffer = memoryManager.allocateBuffer(false, neededSize);
                memcpy(largerBuffer->getData(), bytesLeft, numBytesLeft);
                buffer = std::move(largerBuffer);
            } else {
                memmove(buffer->getData(), bytesLeft, numBytesLeft);
            }
            pos = 0;
            end = numBytesLeft + stream.read(buffer->getData() + numBytesLeft,
                                     buffer->getBuffer().size() - numBytesLeft);
        } while (!next());
    }

private:
    MemoryManager& memoryManager;
    const SortedRunFormat& format;
    SpilledStream::Reader stream;
    const uint64_t maxBlockSize;
    uint64_t numTuplesLeft;
    std::unique_ptr<MemoryBuffer> buffer;
    uint64_t pos = 0;
    uint64_t end = 0;
    uint64_t neededSize = 0;
    uint8_t* key = nullptr;
};

static FactorizedTableSchema copyWithNulls(const FactorizedTableSchema& schema) {
    auto copy = schema.copy();
    for (auto i = 0u; i < copy.getNumColumns(); i++) {
        copy.setMayContainsNullsToTrue(i);
    }
    return copy;
}

SortedRunsScanner::SortedRunsScanner(const SpillFile& file, const SortedRunFormat& format,
    std::span<const SortedRun> runs, uint64_t bufferSize)
    : format{format}, table{&file.getMemoryManager(), copyWithNulls(format.schema)},
      columns(format.schema.getNumColumns()), rows(DEFAULT_VECTOR_CAPACITY) {
    std::iota(columns.begin(), columns.end(), 0);
    for (const auto& run : runs) {
        cursors.emplace_back(file, format, run, bufferSize);
    }
    if (!cursors.empty()) {
        tree.emplace(static_cast<idx_t>(cursors.size()),
            [this](idx_t left, idx_t right) { return isLess(left, right); });
    }
}

SortedRunsScanner::~SortedRunsScanner() = default;

bool SortedRunsScanner::isLess(idx_t left, idx_t right) const {
    const auto* leftKey = cursors[left].getKey();
    const auto* rightKey = cursors[right].getKey();
    if (!leftKey || !rightKey) {
        return leftKey != nullptr;
    }
    return isKeyLess(format, leftKey, rightKey,
        [&](const uint8_t* key) { return key + format.numKeyBytes; });
}

uint64_t SortedRunsScanner::scan(std::vector<ValueVector*>& vectors) {
    if (tree && runToRefill) {
        cursors[*runToRefill].refill();
        tree->update();
        runToRefill.reset();
    }
    const auto readsSingleRows =
        table.hasUnflatCol() ||
        std::ranges::any_of(vectors, [](auto* vector) { return vector->state->isFlat(); });
    const auto maxNumRows = readsSingleRows ? 1 : rows.size();
    uint64_t numRows = 0;
    // Refilling a buffer would overwrite rows that are not in the vectors yet.
    while (tree && numRows < maxNumRows && !runToRefill) {
        const auto run = tree->getSmallest();
        if (!cursors[run].getKey()) {
            break;
        }
        rows[numRows++] = cursors[run].getRow();
        if (cursors[run].next()) {
            tree->update();
        } else {
            runToRefill = run;
        }
    }
    if (numRows == 0) {
        tree.reset();
        cursors.clear();
    } else {
        table.lookup(std::span{vectors}, std::span{columns}, rows.data(), 0 /* startPos */,
            numRows);
    }
    return numRows;
}

} // namespace processor
} // namespace lbug
