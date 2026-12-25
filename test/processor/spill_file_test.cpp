#include <random>

#include "common/file_system/virtual_file_system.h"
#include "graph_test/private_graph_test.h"
#include "processor/result/spill_file.h"
#include "storage/buffer_manager/buffer_manager.h"
#include "storage/buffer_manager/memory_manager.h"

using namespace lbug::common;
using namespace lbug::processor;
using namespace lbug::storage;

namespace lbug {
namespace testing {

class SpillFileTest : public EmptyDBTest {
protected:
    static constexpr uint64_t BLOCK_SIZE = 4096;

    void SetUp() override {
        EmptyDBTest::SetUp();
        if (inMemMode) {
            GTEST_SKIP();
        }
        createDBAndConn();
        auto* context = getClientContext(*conn);
        memoryManager = MemoryManager::Get(*context);
        file = SpillFile::tryCreate(*memoryManager, *VirtualFileSystem::GetUnsafe(*context),
            databasePath);
        ASSERT_TRUE(file);
    }

    void TearDown() override {
        file.reset();
        EmptyDBTest::TearDown();
    }

    std::vector<uint8_t> readAll(const SpilledStream& stream, uint64_t numBytesPerRead) const {
        std::vector<uint8_t> result;
        std::vector<uint8_t> buffer(numBytesPerRead);
        SpilledStream::Reader reader{*file, stream};
        while (const auto numBytes = reader.read(buffer.data(), buffer.size())) {
            result.insert(result.end(), buffer.begin(),
                buffer.begin() + static_cast<int64_t>(numBytes));
        }
        return result;
    }

    // Half of the bytes can be compressed, in stretches that are longer than a block.
    static std::vector<uint8_t> createData(uint64_t numBytes) {
        std::vector<uint8_t> data(numBytes);
        std::mt19937 random{0}; // NOLINT(cert-msc51-cpp): The test should be repeatable.
        for (auto i = 0u; i < numBytes; i++) {
            data[i] = i / (3 * BLOCK_SIZE) % 2 == 0 ? random() : i % 7;
        }
        return data;
    }

    MemoryManager* memoryManager = nullptr;
    std::unique_ptr<SpillFile> file;
};

TEST_F(SpillFileTest, ReadsWhatWasWritten) {
    const auto data = createData(20 * BLOCK_SIZE + 100);
    SpilledStream stream;
    // Parts that are smaller and larger than a block.
    for (uint64_t pos = 0, size = 1; pos < data.size(); pos += size, size = size * 3 % 10007) {
        stream.append(*file, BLOCK_SIZE, data.data() + pos, std::min(size, data.size() - pos));
    }
    stream.flush(*file);
    ASSERT_EQ(stream.getNumBytes(), data.size());
    ASSERT_EQ(stream.getNumBlocks(), 21);
    ASSERT_EQ(stream.getMaxBlockSize(), BLOCK_SIZE);
    for (const auto numBytesPerRead : {BLOCK_SIZE, 2 * BLOCK_SIZE + 1, 100 * BLOCK_SIZE}) {
        ASSERT_EQ(readAll(stream, numBytesPerRead), data);
    }
}

TEST_F(SpillFileTest, ReadsNothingFromAnEmptyStream) {
    SpilledStream stream;
    stream.flush(*file);
    ASSERT_TRUE(readAll(stream, BLOCK_SIZE).empty());
}

TEST_F(SpillFileTest, MovesBlocksToTheFront) {
    const auto data = createData(8 * BLOCK_SIZE);
    const auto half = static_cast<int64_t>(data.size() / 2);
    SpilledStream stream;
    stream.append(*file, BLOCK_SIZE, data.data() + half, half);
    const auto numBlocks = stream.getNumBlocks();
    stream.append(*file, BLOCK_SIZE, data.data(), half);
    stream.moveBlocksToFront(numBlocks);
    ASSERT_EQ(readAll(stream, BLOCK_SIZE), data);
}

TEST_F(SpillFileTest, OnlyCompressedBytesCountForTheLimit) {
    auto& space = memoryManager->getBufferManager()->getSpillSpace();
    space.setMaxSize(2 * BLOCK_SIZE);
    const std::vector<uint8_t> zeros(20 * BLOCK_SIZE);
    SpilledStream stream;
    stream.append(*file, BLOCK_SIZE, zeros.data(), zeros.size());
    ASSERT_EQ(readAll(stream, BLOCK_SIZE), zeros);
    const auto data = createData(3 * BLOCK_SIZE);
    ASSERT_THROW(stream.append(*file, BLOCK_SIZE, data.data(), data.size()), RuntimeException);
    file->close();
    space.reserve(2 * BLOCK_SIZE, databasePath);
    space.release(2 * BLOCK_SIZE);
}

} // namespace testing
} // namespace lbug
