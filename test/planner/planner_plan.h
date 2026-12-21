#pragma once

#include <string>

#include "binder/binder.h"
#include "gtest/gtest.h"
#include "main/connection.h"
#include "parser/parser.h"
#include "planner/operator/logical_plan.h"
#include "planner/planner.h"

namespace lbug {
namespace testing {

// The plan the planner builds for `query`, before the optimizer. The optimizer recomputes the
// schemas, which puts every group multiplier back to 1.
inline planner::LogicalPlan getPlannerPlan(main::Connection& conn, const std::string& query) {
    EXPECT_TRUE(conn.query("BEGIN TRANSACTION READ ONLY")->isSuccess());
    auto plan = [&] {
        const auto parsed = parser::Parser::parseQuery(query);
        binder::Binder binder{conn.getClientContext()};
        const auto bound = binder.bind(*parsed[0]);
        planner::Planner planner{conn.getClientContext()};
        return planner.planStatement(*bound);
    }();
    EXPECT_TRUE(conn.query("COMMIT")->isSuccess());
    return plan;
}

} // namespace testing
} // namespace lbug
