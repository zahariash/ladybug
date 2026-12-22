#include "planner/operator/logical_flatten.h"
#include "planner/planner.h"

namespace lbug {
namespace planner {

void Planner::appendFlattens(const f_group_pos_set& groupsPos, LogicalPlan& plan) {
    for (auto groupPos : groupsPos) {
        appendFlattenIfNecessary(groupPos, plan);
    }
}

void Planner::appendFlattenIfNecessary(f_group_pos groupPos, LogicalPlan& plan) {
    auto group = plan.getSchema()->getGroup(groupPos);
    if (group->isFlat()) {
        return;
    }
    auto flatten =
        make_shared<LogicalFlatten>(groupPos, plan.getLastOperator(), 0 /* cardinality */);
    flatten->setCardinality(cardinalityEstimator.estimate(*flatten));
    flatten->computeFactorizedSchema();
    plan.setLastOperator(std::move(flatten));
}

} // namespace planner
} // namespace lbug
