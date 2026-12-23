#pragma once

#include "common/types/types.h"
#include "storage/stats/column_stats.h"

namespace lbug::common {
class LogicalType;
}
namespace lbug {
namespace storage {

class TableStats {
public:
    explicit TableStats(std::span<const common::LogicalType> dataTypes);

    EXPLICIT_COPY_DEFAULT_MOVE(TableStats);

    void incrementCardinality(common::cardinality_t increment) { cardinality += increment; }

    void merge(const TableStats& other) {
        std::vector<common::column_id_t> columnIDs;
        for (auto i = 0u; i < columnStats.size(); i++) {
            columnIDs.push_back(i);
        }
        merge(columnIDs, other);
    }

    void merge(const std::vector<common::column_id_t>& columnIDs, const TableStats& other) {
        cardinality += other.cardinality;
        DASSERT(columnIDs.size() == other.columnStats.size());
        for (auto i = 0u; i < columnIDs.size(); ++i) {
            auto columnID = columnIDs[i];
            DASSERT(columnID < columnStats.size());
            columnStats[columnID].merge(other.columnStats[i]);
        }
    }

    common::cardinality_t getTableCard() const { return cardinality; }

    // A reader can hold a column ID from before a checkpoint renumbered the columns: one past
    // the last column has no statistics.
    common::cardinality_t getNumDistinctValues(common::column_id_t columnID) const {
        return columnID < columnStats.size() ? columnStats[columnID].getNumDistinctValues() : 0;
    }

    // Observed [min, max] of a column, for range-selectivity estimation. Empty when the
    // column saw no non-null values or its type is not min/max-tracked.
    std::optional<std::pair<double, double>> getColumnMinMax(common::column_id_t columnID) const {
        if (columnID >= columnStats.size()) {
            return {};
        }
        const auto& min = columnStats[columnID].getMinValue();
        const auto& max = columnStats[columnID].getMaxValue();
        if (!min.has_value() || !max.has_value()) {
            return {};
        }
        return std::make_pair(*min, *max);
    }

    void update(const std::vector<common::ValueVector*>& vectors,
        size_t numColumns = std::numeric_limits<size_t>::max());
    void update(const std::vector<common::column_id_t>& columnIDs,
        const std::vector<common::ValueVector*>& vectors,
        size_t numColumns = std::numeric_limits<size_t>::max());

    ColumnStats& addNewColumn(const common::LogicalType& dataType) {
        columnStats.emplace_back(dataType);
        return columnStats.back();
    }

    void swapColumns(common::column_id_t lhs, common::column_id_t rhs) {
        DASSERT(lhs < columnStats.size() && rhs < columnStats.size());
        std::swap(columnStats[lhs], columnStats[rhs]);
    }

    size_t getNumColumns() const { return columnStats.size(); }

    // Keeps the statistics of `columnIDs`, each named once, in that order, so they stay at
    // their columns' positions when a checkpoint drops or renumbers columns.
    void keepColumns(const std::vector<common::column_id_t>& columnIDs);

    void serialize(common::Serializer& serializer) const;
    TableStats deserialize(common::Deserializer& deserializer);

private:
    TableStats(const TableStats& other);

private:
    // Note: cardinality is the estimated number of rows in the table. It is not always up-to-date.
    common::cardinality_t cardinality;
    std::vector<ColumnStats> columnStats;
};

} // namespace storage
} // namespace lbug
