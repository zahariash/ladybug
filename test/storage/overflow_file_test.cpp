#include "graph_test/private_graph_test.h"
#include "storage/buffer_manager/buffer_manager.h"
#include "storage/buffer_manager/memory_manager.h"
#include "storage/overflow_file.h"
#include "storage/page_manager.h"
#include "storage/storage_manager.h"

using namespace lbug::common;
using namespace lbug::storage;
using namespace lbug::transaction;

namespace lbug {
namespace testing {

class OverflowFileTest : public EmptyDBTest {
protected:
    void SetUp() override {
        EmptyDBTest::SetUp();
        createDBAndConn();
    }
};

TEST_F(OverflowFileTest, KeepsOnlyThePageInMemoryThatIsNotFull) {
    if (inMemMode) {
        GTEST_SKIP();
    }
    auto* context = getClientContext(*conn);
    auto& memoryManager = *MemoryManager::Get(*context);
    auto* storageManager = StorageManager::Get(*context);
    auto* fileHandle = storageManager->getDataFH();
    OverflowFile file{fileHandle, memoryManager, &storageManager->getShadowFile(),
        INVALID_PAGE_IDX};
    auto* handle = file.addHandle();

    const auto createKey = [](uint64_t i) {
        // Some keys span several pages.
        return std::to_string(i) + std::string(i % 100 == 0 ? 10000 : 100 + i % 50, 'k');
    };
    static constexpr uint64_t NUM_KEYS = 20000;
    const auto memoryBefore = memoryManager.getBufferManager()->getUsedMemory();
    std::vector<string_t> keys;
    for (auto i = 0u; i < NUM_KEYS; i++) {
        keys.push_back(handle->writeString(fileHandle->getPageManager(), createKey(i)));
    }
    ASSERT_LT(memoryManager.getBufferManager()->getUsedMemory(), memoryBefore + 100 * 1024);
    for (auto i = 0u; i < NUM_KEYS; i++) {
        ASSERT_EQ(handle->readString(TransactionType::CHECKPOINT, keys[i]), createKey(i));
        ASSERT_TRUE(handle->equals(TransactionType::CHECKPOINT, createKey(i), keys[i]));
    }
}

} // namespace testing
} // namespace lbug
