#include "binder/binder.h"
#include "binder/expression/property_expression.h"
#include "binder/expression_binder.h"
#include "common/utils.h"
#include "planner/plan_subquery_helpers.h"
#include "planner/planner.h"
#include "transaction/transaction.h"

using namespace lbug::binder;
using namespace lbug::common;

namespace lbug {
namespace planner {

static bool needsProperties(const expression_vector& properties) {
    for (auto& property : properties) {
        if (!property->constCast<PropertyExpression>().isInternalID()) {
            return true;
        }
    }
    return false;
}

struct ClosingNode {
    // A node expression of its own over the same tables, for the extend to bind.
    std::shared_ptr<NodeExpression> copy;
    // The copy is the node already bound.
    std::shared_ptr<Expression> isSameNode;
};

static ClosingNode createClosingNode(Binder& binder, const NodeExpression& node) {
    std::unordered_map<catalog::TableCatalogEntry*, std::string> dbNames;
    for (auto* entry : node.getEntries()) {
        auto dbName = node.getDbName(entry);
        if (!dbName.empty()) {
            dbNames.emplace(entry, dbName);
        }
    }
    auto copy = binder.createQueryNode(node.getUniqueName(), node.getEntries(), dbNames, {});
    auto isSameNode = binder.getExpressionBinder()->createEqualityComparisonExpression(
        copy->getInternalID(), node.getInternalID());
    return ClosingNode{std::move(copy), std::move(isSameNode)};
}

// Whether the level-1 plan reads the node with a node table scan, whose offsets an extend can read
// rels from, as in an index nested loop join. Nodes of foreign or remotely routed tables are read
// by a scan function.
static bool scansNodeTable(const LogicalPlan& plan) {
    auto* op = plan.getLastOperator().get();
    while (op->getOperatorType() == LogicalOperatorType::FILTER ||
           op->getOperatorType() == LogicalOperatorType::FLATTEN ||
           op->getOperatorType() == LogicalOperatorType::PROJECTION) {
        op = op->getChild(0).get();
    }
    return op->getOperatorType() == LogicalOperatorType::SCAN_NODE_TABLE;
}

std::optional<LogicalPlan> Planner::planFirstMatchPipeline(const QueryGraph& queryGraph,
    double& flatCost) {
    for (auto nodePos = 0u; nodePos < queryGraph.getNumQueryNodes(); ++nodePos) {
        auto subgraph = context.getEmptySubqueryGraph();
        subgraph.addQueryNode(nodePos);
        if (!context.containPlans(subgraph) || !scansNodeTable(context.getPlans(subgraph)[0])) {
            return std::nullopt;
        }
    }
    std::optional<LogicalPlan> best;
    for (auto nodePos = 0u; nodePos < queryGraph.getNumQueryNodes(); ++nodePos) {
        double cost = 0;
        auto plan = planFirstMatchPipelineFrom(queryGraph, nodePos, cost);
        if (plan.has_value() && (!best.has_value() || cost < flatCost)) {
            best = std::move(plan);
            flatCost = cost;
        }
    }
    return best;
}

// Scans the start node, then extends one rel at a time from a bound node: first a rel whose ends
// are both bound, else the one with the fewest neighbours per row. A rel between two bound nodes
// extends to a copy of one of them and keeps the rows where the copy is that node. The other nodes
// are bound by extends only, so they must not need properties. flatCost adds up the rows each step
// reads and writes, as if every group were flat, and takes a closing step to keep as many rows as
// it reads.
std::optional<LogicalPlan> Planner::planFirstMatchPipelineFrom(const QueryGraph& queryGraph,
    uint32_t startNodePos, double& flatCost) {
    for (auto nodePos = 0u; nodePos < queryGraph.getNumQueryNodes(); ++nodePos) {
        if (nodePos != startNodePos &&
            needsProperties(getProperties(*queryGraph.getQueryNode(nodePos)))) {
            return std::nullopt;
        }
    }
    for (auto relPos = 0u; relPos < queryGraph.getNumQueryRels(); ++relPos) {
        if (queryGraph.getQueryRel(relPos)->getRelType() != QueryRelType::NON_RECURSIVE) {
            return std::nullopt;
        }
    }
    auto subgraph = context.getEmptySubqueryGraph();
    subgraph.addQueryNode(startNodePos);
    auto plan = context.getPlans(subgraph)[0].copy();
    auto* transaction = transaction::Transaction::Get(*clientContext);
    // One binder for the whole plan, so that two copies of the same node get different names.
    Binder binder(clientContext);
    auto rows = static_cast<double>(plan.getCardinality());
    auto cost = rows;
    while (subgraph.queryRelsSelector.count() < queryGraph.getNumQueryRels()) {
        std::shared_ptr<RelExpression> rel;
        std::shared_ptr<NodeExpression> boundNode;
        std::shared_ptr<NodeExpression> nbrNode;
        uint32_t relPos = 0;
        uint32_t nbrNodePos = 0;
        auto direction = ExtendDirection::FWD;
        auto rate = 0.0;
        auto closes = false;
        for (auto pos = 0u; pos < queryGraph.getNumQueryRels(); ++pos) {
            if (subgraph.queryRelsSelector[pos]) {
                continue;
            }
            auto candidate = queryGraph.getQueryRel(pos);
            auto srcPos = queryGraph.getQueryNodeIdx(candidate->getSrcNodeName());
            auto dstPos = queryGraph.getQueryNodeIdx(candidate->getDstNodeName());
            const bool candidateCloses =
                subgraph.queryNodesSelector[srcPos] && subgraph.queryNodesSelector[dstPos];
            for (auto fromSrc : {true, false}) {
                if (!subgraph.queryNodesSelector[fromSrc ? srcPos : dstPos]) {
                    continue;
                }
                auto from = fromSrc ? candidate->getSrcNode() : candidate->getDstNode();
                auto candidateDirection = chainExtendDirection(*candidate, *from);
                if (candidateDirection != ExtendDirection::BOTH &&
                    !containsValue(candidate->getExtendDirections(), candidateDirection)) {
                    continue;
                }
                auto candidateRate = cardinalityEstimator.getExtensionRate(*candidate, *from,
                    candidateDirection, transaction);
                if (rel != nullptr &&
                    (closes != candidateCloses ? closes : candidateRate >= rate)) {
                    continue;
                }
                rel = candidate;
                boundNode = from;
                nbrNode = fromSrc ? candidate->getDstNode() : candidate->getSrcNode();
                relPos = pos;
                nbrNodePos = fromSrc ? dstPos : srcPos;
                direction = candidateDirection;
                rate = candidateRate;
                closes = candidateCloses;
            }
        }
        if (rel == nullptr) {
            return std::nullopt;
        }
        auto prevSubgraph = subgraph;
        subgraph.addQueryRel(relPos);
        cost += rows + rows * rate;
        if (closes) {
            auto closing = createClosingNode(binder, *nbrNode);
            // The copy is named the way the binder names variables, so a variable can have its
            // name, such as `_0__2_b` for a variable written `_2_b`.
            const auto& copyName = closing.copy->getUniqueName();
            if (queryGraph.containsQueryNode(copyName) || queryGraph.containsQueryRel(copyName)) {
                return std::nullopt;
            }
            appendExtend(boundNode, closing.copy, rel, direction, getProperties(*rel), plan);
            appendFilter(closing.isSameNode, plan);
        } else {
            appendExtend(boundNode, nbrNode, rel, direction, getProperties(*rel), plan);
            subgraph.addQueryNode(nbrNodePos);
            rows *= rate;
        }
        appendFilters(getNewlyMatchedExprs(prevSubgraph, subgraph, context.getWhereExpressions()),
            plan);
    }
    if (subgraph.queryNodesSelector.count() != queryGraph.getNumQueryNodes()) {
        return std::nullopt;
    }
    flatCost = cost;
    return plan;
}

} // namespace planner
} // namespace lbug
