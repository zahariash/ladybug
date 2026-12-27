#include "graph_test/private_graph_test.h"
#include "storage/buffer_manager/buffer_manager.h"
#include "storage/buffer_manager/memory_manager.h"

using namespace lbug::storage;

namespace lbug {
namespace testing {

// A prepared statement keeps its plan, and with it the objects that own the temporary files.
class SpilledPlanTest : public EmptyDBTest {
protected:
    void SetUp() override {
        EmptyDBTest::SetUp();
        if (inMemMode) {
            GTEST_SKIP();
        }
        systemConfig->bufferPoolSize = 64 * 1024 * 1024;
        createDBAndConn();
        run("CREATE NODE TABLE T(id INT64 PRIMARY KEY, other INT64, name STRING);");
        for (auto i = 0u; i < 8; i++) {
            const auto start = std::to_string(i * 150000);
            run("COPY T FROM (UNWIND range(" + start + ", " + start + " + 149999) AS i RETURN i, " +
                "(i * 7919) % 1200000, 'a long name with number ' + string(i));");
        }
    }

    void run(const std::string& query) {
        const auto result = conn->query(query);
        ASSERT_TRUE(result->isSuccess()) << result->getErrorMessage();
    }

    SpillSpace& getSpillSpace() {
        return MemoryManager::Get(*getClientContext(*conn))->getBufferManager()->getSpillSpace();
    }

    // Runs the query twice with the same plan. Each run has to write to disk and to free that.
    void checkFreesDiskSpace(const std::string& query, uint64_t numRows) {
        auto statement = conn->prepare(query);
        ASSERT_TRUE(statement->isSuccess()) << statement->getErrorMessage();
        for (auto i = 0u; i < 2; i++) {
            getSpillSpace().setMaxSize(1);
            ASSERT_FALSE(conn->execute(statement.get())->isSuccess());
            getSpillSpace().setMaxSize(SpillSpace::DEFAULT_MAX_SIZE);
            const auto result = conn->execute(statement.get());
            ASSERT_TRUE(result->isSuccess()) << result->getErrorMessage();
            ASSERT_EQ(result->getNumTuples(), numRows);
            // Only fails if some space is still in use.
            getSpillSpace().setMaxSize(1);
            ASSERT_NO_THROW(getSpillSpace().reserve(1, databasePath));
            getSpillSpace().release(1);
        }
    }
};

TEST_F(SpilledPlanTest, AggregateFreesDiskSpace) {
    checkFreesDiskSpace("MATCH (t:T) WITH t.name AS name, t.other AS other, count(*) AS n "
                        "RETURN name, other, n LIMIT 1;",
        1);
}

TEST_F(SpilledPlanTest, HashJoinFreesDiskSpace) {
    checkFreesDiskSpace("MATCH (a:T), (b:T) WHERE a.other = b.id AND a.name <> b.name "
                        "RETURN a.name, b.name, b.other LIMIT 1;",
        1);
}

TEST_F(SpilledPlanTest, SortFreesDiskSpace) {
    checkFreesDiskSpace("MATCH (t:T) WITH t.name AS name, t.other AS other, t.id AS id "
                        "ORDER BY other SKIP 1 WITH name, id WHERE id > 5 RETURN name LIMIT 1;",
        1);
}

} // namespace testing
} // namespace lbug
