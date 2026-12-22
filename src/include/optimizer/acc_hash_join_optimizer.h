#pragma once

#include "logical_operator_visitor.h"
#include "planner/join_order/cardinality_estimator.h"
#include "planner/operator/logical_plan.h"

namespace lbug {
namespace optimizer {

// This optimizer enables the Accumulated hash join algorithm as introduced in paper "Lbug Graph
// Database Management System".
class HashJoinSIPOptimizer final : public LogicalOperatorVisitor {
public:
    explicit HashJoinSIPOptimizer(const planner::CardinalityEstimator& cardinalityEstimator)
        : cardinalityEstimator{cardinalityEstimator} {}

    // Returns true when at least one BUILD_TO_PROBE semi-mask was applied to a RECURSIVE_EXTEND
    // (enabling a follow-up LimitPushDownOptimizer pass to push limits through the now-1:1 join).
    bool rewrite(const planner::LogicalPlan* plan);

private:
    void visitOperator(planner::LogicalOperator* op);

    void visitHashJoin(planner::LogicalOperator* op) override;

    void visitIntersect(planner::LogicalOperator* op) override;

    void visitPathPropertyProbe(planner::LogicalOperator* op) override;

    const planner::CardinalityEstimator& cardinalityEstimator;
    bool appliedRecExtendBuildToProbeMask = false;
};

} // namespace optimizer
} // namespace lbug
