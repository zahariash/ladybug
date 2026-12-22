#pragma once

namespace lbug {
namespace planner {
class LogicalOperator;
class LogicalPlan;
class CardinalityEstimator;
} // namespace planner

namespace transaction {
class Transaction;
}

namespace optimizer {
// Sets on every operator of an optimized plan the cardinality the planner's estimator gives it.
class CardinalityUpdater {
public:
    explicit CardinalityUpdater(const planner::CardinalityEstimator& cardinalityEstimator,
        const transaction::Transaction* transaction)
        : cardinalityEstimator(cardinalityEstimator), transaction(transaction) {}

    void rewrite(planner::LogicalPlan* plan);

private:
    void visitOperator(planner::LogicalOperator* op);
    void setNbrGroupMultiplier(planner::LogicalOperator* extend);

    const planner::CardinalityEstimator& cardinalityEstimator;
    const transaction::Transaction* transaction;
};
} // namespace optimizer
} // namespace lbug
