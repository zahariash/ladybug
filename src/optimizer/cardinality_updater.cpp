#include "optimizer/cardinality_updater.h"

#include "planner/join_order/cardinality_estimator.h"
#include "planner/operator/extend/logical_extend.h"
#include "planner/operator/logical_plan.h"
#include "planner/operator/schema.h"

namespace lbug::optimizer {
void CardinalityUpdater::rewrite(planner::LogicalPlan* plan) {
    visitOperator(plan->getLastOperator().get());
}

static bool isExtend(const planner::LogicalOperator& op) {
    return op.getOperatorType() == planner::LogicalOperatorType::EXTEND ||
           op.getOperatorType() == planner::LogicalOperatorType::PACKED_EXTEND;
}

static void clearMultipliers(planner::Schema& schema) {
    for (auto i = 0u; i < schema.getNumGroups(); ++i) {
        schema.getGroup(i)->setMultiplier(1);
    }
}

void CardinalityUpdater::visitOperator(planner::LogicalOperator* op) {
    for (auto i = 0u; i < op->getNumChildren(); ++i) {
        visitOperator(op->getChild(i).get());
    }
    // FactorizationRewriter computes the schemas with every group multiplier at 1. Computed
    // again, a schema takes the multipliers its children have back by now.
    op->computeFactorizedSchema();
    if (isExtend(*op)) {
        setNbrGroupMultiplier(op);
    } else if (planner::CardinalityEstimator::isEstimatedInFlatRows(*op)) {
        clearMultipliers(*op->getSchema());
    }
    op->setCardinality(cardinalityEstimator.estimate(*op));
}

void CardinalityUpdater::setNbrGroupMultiplier(planner::LogicalOperator* extend) {
    DASSERT(transaction);
    const auto& info = extend->constCast<planner::LogicalExtend>();
    const auto extensionRate = cardinalityEstimator.getExtensionRate(*info.getRel(),
        *info.getBoundNode(), info.getDirection(), transaction);
    extend->getSchema()
        ->getGroup(info.getNbrNode()->getInternalID())
        ->setMultiplier(
            planner::CardinalityEstimator::getNbrGroupMultiplier(*extend, extensionRate));
}

} // namespace lbug::optimizer
