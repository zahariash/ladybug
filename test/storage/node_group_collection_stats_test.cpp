#include "common/exception/runtime.h"
#include "common/serializer/buffer_reader.h"
#include "common/serializer/buffer_writer.h"
#include "common/serializer/deserializer.h"
#include "common/serializer/serializer.h"
#include "graph_test/private_graph_test.h"
#include "storage/buffer_manager/memory_manager.h"
#include "storage/table/node_group_collection.h"

using namespace lbug::common;
using namespace lbug::storage;

namespace lbug {
namespace testing {

class NodeGroupCollectionStatsTest : public EmptyDBTest {
protected:
    void SetUp() override {
        EmptyDBTest::SetUp();
        createDBAndConn();
        memoryManager = MemoryManager::Get(*getClientContext(*conn));
    }

    static std::vector<LogicalType> int64Columns(uint64_t numColumns) {
        std::vector<LogicalType> types;
        for (auto i = 0u; i < numColumns; ++i) {
            types.push_back(LogicalType::INT64());
        }
        return types;
    }

    // A collection without rows whose statistics saw the value i in column i, serialized.
    std::shared_ptr<BufferWriter> writeCollection(uint64_t numColumns) {
        const auto types = int64Columns(numColumns);
        std::vector<std::unique_ptr<ValueVector>> values;
        std::vector<ValueVector*> valuePtrs;
        for (auto i = 0u; i < numColumns; ++i) {
            values.push_back(std::make_unique<ValueVector>(LogicalType::INT64(), memoryManager));
            values.back()->state = DataChunkState::getSingleValueDataChunkState();
            values.back()->setValue<int64_t>(0, i);
            valuePtrs.push_back(values.back().get());
        }
        TableStats stats{std::span{types}};
        stats.update(valuePtrs);
        NodeGroupCollection collection{*memoryManager, types, false, ResidencyState::ON_DISK};
        collection.mergeStats(stats);
        auto writer = std::make_shared<BufferWriter>();
        Serializer ser{writer};
        collection.serialize(ser);
        return writer;
    }

    TableStats readStats(const BufferWriter& writer, uint64_t numColumns) {
        NodeGroupCollection collection{*memoryManager, int64Columns(numColumns), false,
            ResidencyState::ON_DISK};
        Deserializer deSer{std::make_unique<BufferReader>(writer.getBlobData(), writer.getSize())};
        collection.deserialize(deSer, *memoryManager);
        return collection.getStats();
    }

    MemoryManager* memoryManager = nullptr;
};

// Older checkpoints wrote the statistics of every column the table had before the checkpoint,
// also of the ones it removed.
TEST_F(NodeGroupCollectionStatsTest, DeserializeDropsStatsPastTheLastColumn) {
    const auto stats = readStats(*writeCollection(3), 2);
    EXPECT_EQ(2u, stats.getNumColumns());
    EXPECT_EQ(1u, stats.getTableCard());
    EXPECT_EQ(std::make_pair(0.0, 0.0), stats.getColumnMinMax(0).value());
    EXPECT_EQ(std::make_pair(1.0, 1.0), stats.getColumnMinMax(1).value());
}

TEST_F(NodeGroupCollectionStatsTest, DeserializeRefusesStatsOfTooFewColumns) {
    const auto writer = writeCollection(1);
    EXPECT_THROW(readStats(*writer, 2), RuntimeException);
}

TEST_F(NodeGroupCollectionStatsTest, ColumnPastTheLastHasNoStats) {
    const auto stats = readStats(*writeCollection(2), 2);
    EXPECT_EQ(1u, stats.getNumDistinctValues(1));
    EXPECT_EQ(0u, stats.getNumDistinctValues(2));
    EXPECT_FALSE(stats.getColumnMinMax(2).has_value());
}

} // namespace testing
} // namespace lbug
