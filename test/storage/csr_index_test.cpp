#include "gtest/gtest.h"
#include "storage/table/csr_node_group.h"

using namespace lbug::common;
using namespace lbug::storage;

static NodeCSRIndex getRandomRows() {
    NodeCSRIndex index;
    index.append(5, 2);
    index.append(10, 1);
    return index;
}

TEST(CSRIndexTest, RunsStaySequential) {
    NodeCSRIndex index;
    ASSERT_TRUE(index.isEmpty());
    index.append(5, 2);
    index.append(7, 3);
    ASSERT_TRUE(index.isSequential());
    ASSERT_EQ(index.getRows(), (row_idx_vec_t{5, 6, 7, 8, 9}));
    index.append(20, 1);
    ASSERT_FALSE(index.isSequential());
    ASSERT_EQ(index.getRows(), (row_idx_vec_t{5, 6, 7, 8, 9, 20}));
    ASSERT_EQ(index.getRow(5), 20u);
}

TEST(CSRIndexTest, RowsAreSortedAfterAppendsInAnotherOrder) {
    auto index = getRandomRows();
    index.append(1, 2);
    ASSERT_EQ(index.getRows(), (row_idx_vec_t{1, 2, 5, 6, 10}));
    NodeCSRIndex run;
    run.append(5, 1);
    run.append(3, 1);
    ASSERT_EQ(run.getRows(), (row_idx_vec_t{3, 5}));
}

TEST(CSRIndexTest, RowsPast32Bits) {
    const row_idx_t largeRow = (static_cast<row_idx_t>(1) << 32) - 1;
    NodeCSRIndex index;
    index.append(largeRow - 1, 1);
    index.append(largeRow, 2);
    ASSERT_EQ(index.getRows(), (row_idx_vec_t{largeRow - 1, largeRow, largeRow + 1}));
}

TEST(CSRIndexTest, Truncate) {
    NodeCSRIndex run;
    run.append(5, 5);
    run.truncate(10);
    ASSERT_EQ(run.getNumRows(), 5u);
    run.truncate(7);
    ASSERT_EQ(run.getRows(), (row_idx_vec_t{5, 6}));
    run.truncate(5);
    ASSERT_TRUE(run.isEmpty());

    auto random = getRandomRows();
    random.setInvalid(0);
    random.truncate(6);
    ASSERT_EQ(random.getRows(), (row_idx_vec_t{INVALID_ROW_IDX}));

    auto empty = getRandomRows();
    empty.truncate(0);
    empty.append(3, 2);
    ASSERT_TRUE(empty.isSequential());
    ASSERT_EQ(empty.getRows(), (row_idx_vec_t{3, 4}));
}

TEST(CSRIndexTest, SetInvalidKeepsTheOtherRows) {
    NodeCSRIndex index;
    index.append(5, 3);
    const auto copy = index;
    index.setInvalid(1);
    ASSERT_EQ(index.getRows(), (row_idx_vec_t{5, INVALID_ROW_IDX, 7}));
    ASSERT_EQ(copy.getRows(), (row_idx_vec_t{5, 6, 7}));
}

TEST(CSRIndexTest, UpdatesOfACopyDoNotChangeTheOriginal) {
    constexpr auto lastOffset = StorageConfig::NODE_GROUP_SIZE - 1;
    CSRIndex original;
    original.getForUpdate(0).append(1, 1);
    original.getForUpdate(1).append(2, 1);
    original.getForUpdate(1).append(4, 1);
    original.getForUpdate(lastOffset).append(3, 1);
    ASSERT_EQ(original.getMaxOffsetWithRels(), lastOffset);

    auto copy = original;
    copy.getForUpdate(1).append(5, 1);
    ASSERT_EQ(original.get(1).getRows(), (row_idx_vec_t{2, 4}));
    ASSERT_EQ(copy.get(1).getRows(), (row_idx_vec_t{2, 4, 5}));
    ASSERT_EQ(copy.get(0).getRows(), (row_idx_vec_t{1}));
    // Only the updated region was copied.
    ASSERT_NE(&copy.get(0), &original.get(0));
    ASSERT_EQ(&copy.get(lastOffset), &original.get(lastOffset));

    copy.truncate(2);
    ASSERT_EQ(copy.getMaxOffsetWithRels(), 0u);
    ASSERT_EQ(copy.getNumRows(0), 1u);
    ASSERT_EQ(original.getNumRows(lastOffset), 1u);
}
