#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "processor/operator/order_by/key_block_merger.h"
#include "processor/operator/order_by/loser_tree.h"
#include "processor/result/spilled_tuples.h"
#include <span>

namespace lbug {
namespace main {
class ClientContext;
} // namespace main

namespace processor {

// Rows in sort order that were written to a temporary file. Each is stored as its size, its encoded
// key, its bytes in the FactorizedTable and the memory that its overflow columns point to.
struct SortedRun {
    SpilledStream stream;
    uint64_t numTuples = 0;
};

// What is needed to write, read and compare the rows of a sort.
struct SortedRunFormat {
    FactorizedTableSchema schema;
    std::vector<SpilledTuples::OverflowColumn> overflowColumns;
    std::vector<StrKeyColInfo> strKeyColsInfo;
    uint32_t numKeyBytes = 0;
    uint64_t blockSize = 0;

    // Merges blocks of encoded keys, each of them sorted, that belong to rows of the table.
    SortedRun write(SpillFile& file, const FactorizedTable& table,
        std::span<const std::shared_ptr<DataBlock>> keyBlocks,
        const main::ClientContext& context) const;
};

// Merges sorted runs into vectors.
class SortedRunsScanner {
public:
    SortedRunsScanner(const SpillFile& file, const SortedRunFormat& format,
        std::span<const SortedRun> runs, uint64_t bufferSize);
    ~SortedRunsScanner();

    // Returns the number of rows read, 0 after the last one.
    uint64_t scan(std::vector<common::ValueVector*>& vectors);

private:
    class Cursor;
    using is_less_t = std::function<bool(common::idx_t, common::idx_t)>;

    bool isLess(common::idx_t left, common::idx_t right) const;

    const SortedRunFormat& format;
    std::vector<Cursor> cursors;
    std::optional<LoserTree<is_less_t>> tree;
    // The run with the last row returned, if its next row is not in memory yet.
    std::optional<common::idx_t> runToRefill;
    // Has no tuples, but reads those of the runs.
    FactorizedTable table;
    std::vector<ft_col_idx_t> columns;
    std::vector<uint8_t*> rows;
};

} // namespace processor
} // namespace lbug
