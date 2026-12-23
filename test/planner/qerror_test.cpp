#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

#include "graph_test/private_graph_test.h"
#include "planner/operator/logical_plan.h"
#include "planner_plan.h"
#include "test_helper/test_helper.h"
#include "test_runner/test_runner.h"
#include <format>

namespace lbug {
namespace testing {

struct Shape {
    std::string name;
    std::string query;
    // The Q-error measured for `query`, plus 5%, rounded up to two digits. The test fails when
    // the Q-error leaves (KEPT_SHARE * bound, bound], so a change that moves an estimate, or
    // the rows a query returns, sets the bound again.
    double bound;
};

static constexpr double KEPT_SHARE = 0.8;

// The person with the most knows edges.
static const std::string HUB = "(a:Person {id: 26388279067534})";
static const std::string IC5_FRIENDS = "MATCH " + HUB +
                                       "-[:knows*1..2]-(friend:Person) "
                                       "WHERE a.id <> friend.id ";
static const std::string IC5_FORUMS = IC5_FRIENDS + "WITH DISTINCT friend "
                                                    "MATCH (friend)<-[m:hasMember]-(forum:Forum) "
                                                    "WHERE m.joinDate > 20120601000000000 ";
static const std::string IC5_POSTS =
    IC5_FORUMS + "WITH forum, collect(friend.id) AS friends "
                 "OPTIONAL MATCH (friend:Person)<-[:Post_hasCreator]-(post:Post)"
                 "<-[:containerOf]-(forum) WHERE friend.id IN friends ";

static const std::vector<Shape> SHAPES = {
    {"one hop", "MATCH (a:Person)-[:knows]->(b:Person) RETURN b.id", 1.1},
    {"equality, skewed integer", "MATCH (p:Post) WHERE p.length = 0 RETURN p.id", 94},
    {"range, skewed integer", "MATCH (p:Post) WHERE p.length > 0 RETURN p.id", 9.2},
    {"equality, skewed string", "MATCH (p:Person) WHERE p.browserUsed = 'Safari' RETURN p.id", 7.5},
    {"IN list", "MATCH (p:Person) WHERE p.browserUsed IN ['Safari', 'Opera'] RETURN p.id", 1.7},
    {"nested OR",
        "MATCH (p:Post) WHERE p.length = 0 OR (p.length > 100 AND p.browserUsed = 'Firefox') "
        "RETURN p.id",
        9.6},
    {"<> on keys", "MATCH (a:Person)-[:knows]->(b:Person) WHERE a.id <> b.id RETURN b.id", 1.1},
    {"<>, skewed string", "MATCH (p:Person) WHERE p.browserUsed <> 'Firefox' RETURN p.id", 1.4},
    {"range on a rel property",
        "MATCH (f:Forum)-[m:hasMember]->(p:Person) WHERE m.joinDate > 20120601000000000 "
        "RETURN p.id",
        4.5},
    {"DISTINCT", "MATCH (p:Post) RETURN DISTINCT p.browserUsed", 29000},
    {"UNION ALL", "MATCH (p:Person) RETURN p.id UNION ALL MATCH (f:Forum) RETURN f.id", 17000},
    {"ORDER BY LIMIT feeding a MATCH",
        "MATCH (p:Person) WITH p ORDER BY p.id LIMIT 10 MATCH (p)-[:knows]->(b:Person) "
        "RETURN b.id",
        61},
    {"knows*1..1", "MATCH " + HUB + "-[:knows*1..1]-(f:Person) RETURN f.id", 5.7},
    {"knows*1..2", "MATCH " + HUB + "-[:knows*1..2]-(f:Person) RETURN f.id", 2.7},
    {"knows*1..3", "MATCH " + HUB + "-[:knows*1..3]-(f:Person) RETURN f.id", 110},
    {"knows*2..2", "MATCH " + HUB + "-[:knows*2..2]-(f:Person) RETURN f.id", 2.6},
    {"knows*1..2, DISTINCT",
        "MATCH " + HUB + "-[:knows*1..2]-(f:Person) WITH DISTINCT f RETURN f.id", 3.1},
    {"SHORTEST between two keys",
        "MATCH " + HUB +
            "-[e:knows* SHORTEST 1..30]-(b:Person {id: 13194139534668}) RETURN length(e)",
        38},
    {"SHORTEST from one key", "MATCH " + HUB + "-[e:knows* SHORTEST 1..30]-(b:Person) RETURN b.id",
        43},
    {"ALL SHORTEST between two keys",
        "MATCH " + HUB +
            "-[e:knows* ALL SHORTEST 1..30]-(b:Person {id: 13194139534668}) RETURN length(e)",
        9.5},
    {"ALL SHORTEST from one key",
        "MATCH " + HUB + "-[e:knows* ALL SHORTEST 1..30]-(b:Person) RETURN b.id", 4.7},
    {"IC5: friends", IC5_FRIENDS + "RETURN friend.id", 2.6},
    {"IC5: distinct friends", IC5_FRIENDS + "WITH DISTINCT friend RETURN friend.id", 3.6},
    {"IC5: memberships", IC5_FORUMS + "RETURN forum.id", 1.9},
    {"IC5: forums", IC5_FORUMS + "WITH forum, collect(friend.id) AS friends RETURN forum.id", 28},
    {"IC5: posts", IC5_POSTS + "RETURN forum.id", 28},
    {"IC5: post counts",
        IC5_POSTS + "WITH forum, count(post) AS postCount RETURN forum.id, postCount", 28},
};

class QErrorTest : public DBTest {
public:
    std::string getInputDir() override {
        return TestHelper::appendLbugRootPath("dataset/ldbc-sf01/");
    }

    // Rows the planner expects `query` to return. An operator's cardinality counts tuples with
    // the unflat groups still packed, so each unflat group, projected or not, contributes its
    // multiplier.
    double getEstimate(const std::string& query) {
        const auto plan = getPlannerPlan(*conn, query);
        const auto& root = *plan.getLastOperator();
        const auto schema = root.getSchema();
        auto estimate = static_cast<double>(root.getCardinality());
        for (auto i = 0u; i < schema->getNumGroups(); ++i) {
            const auto group = schema->getGroup(i);
            if (!group->isFlat()) {
                estimate *= group->getMultiplier();
            }
        }
        return estimate;
    }

    // Rows EXPLAIN LOGICAL shows for `query`: the estimate of the optimized plan's root.
    common::cardinality_t getExplainEstimate(const std::string& query) {
        const auto plan = TestRunner::getLogicalPlan("EXPLAIN LOGICAL " + query, *conn);
        return plan->getLastOperator()->getChild(0)->getFlatCardinality();
    }

    double getActual(const std::string& query) {
        const auto result = conn->query(query);
        EXPECT_TRUE(result->isSuccess()) << query << "\n" << result->getErrorMessage();
        return static_cast<double>(result->getNumTuples());
    }
};

TEST_F(QErrorTest, LdbcShapes) {
    std::string table;
    for (const auto& shape : SHAPES) {
        const auto estimate = getEstimate(shape.query);
        const auto actual = getActual(shape.query);
        const auto qError = std::max(estimate, actual) / std::max(std::min(estimate, actual), 1.0);
        table += std::format("{:<32} estimate {:>12.0f}  actual {:>8.0f}  q-error {:>10.2f}\n",
            shape.name, estimate, actual, qError);
        EXPECT_LE(qError, shape.bound) << shape.name;
        EXPECT_GT(qError, KEPT_SHARE * shape.bound) << shape.name << ": lower the bound";
    }
    if (HasFailure()) {
        ADD_FAILURE() << table;
    }
}

// EXPLAIN LOGICAL estimates DISTINCT, UNION ALL and LIMIT. The planner does not: a DISTINCT and
// a LIMIT have their input's estimate there, and a UNION ALL has 1. These are the rows EXPLAIN
// LOGICAL shows for the shapes whose result that changes.
static const std::unordered_map<std::string, common::cardinality_t> EXPLAIN_ONLY_ESTIMATES = {
    {"DISTINCT", 4}, {"UNION ALL", 15278}, {"ORDER BY LIMIT feeding a MATCH", 92}};

TEST_F(QErrorTest, ExplainLogicalShowsPlannerEstimates) {
    for (const auto& shape : SHAPES) {
        const auto planned = static_cast<common::cardinality_t>(getEstimate(shape.query));
        const auto explainOnly = EXPLAIN_ONLY_ESTIMATES.find(shape.name);
        if (explainOnly == EXPLAIN_ONLY_ESTIMATES.end()) {
            EXPECT_EQ(getExplainEstimate(shape.query), planned) << shape.name;
        } else {
            EXPECT_NE(explainOnly->second, planned) << shape.name;
            EXPECT_EQ(getExplainEstimate(shape.query), explainOnly->second) << shape.name;
        }
    }
}

} // namespace testing
} // namespace lbug
