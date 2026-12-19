#include <algorithm>

#include "binder/expression/property_expression.h"
#include "binder/expression_visitor.h"
#include "binder/query/reading_clause/bound_load_from.h"
#include "binder/query/reading_clause/bound_match_clause.h"
#include "binder/query/reading_clause/bound_table_function_call.h"
#include "binder/query/reading_clause/bound_unwind_clause.h"
#include "main/client_context.h"
#include "planner/operator/scan/logical_query_primary_key_lookup.h"
#include "planner/planner.h"
#include "storage/storage_manager.h"

using namespace lbug::binder;
using namespace lbug::common;

namespace lbug {
namespace planner {

void Planner::planReadingClause(const BoundReadingClause& readingClause, LogicalPlan& plan) {
    switch (readingClause.getClauseType()) {
    case ClauseType::MATCH: {
        planMatchClause(readingClause, plan);
    } break;
    case ClauseType::UNWIND: {
        planUnwindClause(readingClause, plan);
    } break;
    case ClauseType::TABLE_FUNCTION_CALL: {
        planTableFunctionCall(readingClause, plan);
    } break;
    case ClauseType::LOAD_FROM: {
        planLoadFrom(readingClause, plan);
    } break;
    default:
        UNREACHABLE_CODE;
    }
}

void Planner::planMatchClause(const BoundReadingClause& readingClause, LogicalPlan& plan) {
    auto& boundMatchClause = readingClause.constCast<BoundMatchClause>();
    auto queryGraphCollection = boundMatchClause.getQueryGraphCollection();
    auto predicates = boundMatchClause.getConjunctivePredicates();
    switch (boundMatchClause.getMatchClauseType()) {
    case MatchClauseType::MATCH: {
        if (plan.isEmpty()) {
            auto info = QueryGraphPlanningInfo();
            info.predicates = predicates;
            info.hint = boundMatchClause.getHint();
            plan = planQueryGraphCollection(*queryGraphCollection, info);
        } else {
            planRegularMatch(*queryGraphCollection, predicates, plan, boundMatchClause.getHint());
        }
    } break;
    case MatchClauseType::OPTIONAL_MATCH: {
        planOptionalMatch(*queryGraphCollection, predicates, nullptr /* mark */,
            boundMatchClause.getMatchedFlag(), plan, boundMatchClause.getHint());
    } break;
    default:
        UNREACHABLE_CODE;
    }
}

void Planner::planUnwindClause(const BoundReadingClause& boundReadingClause, LogicalPlan& plan) {
    if (plan.isEmpty()) { // UNWIND [1, 2, 3, 4] AS x RETURN x
        appendDummyScan(plan);
    }
    appendUnwind(boundReadingClause, plan);
    auto& unwindClause = boundReadingClause.constCast<BoundUnwindClause>();
    if (unwindClause.getIDExpr() != nullptr) {
        unwoundNodeIDs.insert(unwindClause.getIDExpr());
    }
}

static bool hasOnlyNativeTables(const main::ClientContext& context, const NodeExpression& node) {
    auto entries = node.getEntries();
    return !entries.empty() && std::ranges::all_of(entries, [&](const auto* entry) {
        return storage::StorageManager::tryGetNativeNodeTable(context, *entry) != nullptr;
    });
}

// A node that UNWIND takes out of a list arrives with its ID alone. Before a clause matches it, its
// properties are fetched into the outer rows, so the clause and every later one read them from
// there, as for a node an earlier MATCH scanned. A subquery returns none of them, so it passes the
// ones it reads.
void Planner::appendUnwoundNodeProperties(const QueryGraphCollection& queryGraphCollection,
    LogicalPlan& plan, const expression_vector* readProperties) {
    expression_set read;
    if (readProperties != nullptr) {
        read.insert(readProperties->begin(), readProperties->end());
    }
    for (auto& node : queryGraphCollection.getQueryNodes()) {
        auto nodeID = node->getInternalID();
        auto& schema = *plan.getSchema();
        if (!unwoundNodeIDs.contains(nodeID) || !schema.isExpressionInScope(*nodeID)) {
            continue;
        }
        expression_vector missing;
        for (auto& property : getProperties(*node)) {
            if (!property->constCast<PropertyExpression>().isInternalID() &&
                !schema.isExpressionInScope(*property) &&
                (readProperties == nullptr || read.contains(property))) {
                missing.push_back(property);
            }
        }
        if (missing.empty()) {
            continue;
        }
        if (plan.hasUpdate()) {
            tryAppendAccumulate(plan);
        }
        if (hasOnlyNativeTables(*clientContext, *node)) {
            appendFlattens(LogicalQueryPrimaryKeyLookup::getGroupsPosToFlatten(nodeID,
                               true /* batchKeys */, *plan.getSchema()),
                plan);
            auto lookup = std::make_shared<LogicalQueryPrimaryKeyLookup>(node->getTableIDs(),
                nodeID, missing, nodeID, plan.getSchema()->getGroupPos(*nodeID),
                plan.getLastOperator(), true /* batchKeys */, true /* keepUnmatched */);
            lookup->computeFactorizedSchema();
            lookup->setCardinality(plan.getCardinality());
            plan.setLastOperator(std::move(lookup));
            continue;
        }
        cardinalityEstimator.init(*node);
        auto scanPlan = getNodePropertyScanPlan(*node);
        appendHashJoin(expression_vector{nodeID}, JoinType::LEFT, plan, scanPlan, plan);
    }
}

class PredicatesDependencyAnalyzer {
public:
    explicit PredicatesDependencyAnalyzer(const expression_vector& outputColumns) {
        for (auto& column : outputColumns) {
            columnNameSet.insert(column->getUniqueName());
        }
    }

    void analyze(const expression_vector& predicates) {
        predicatesDependsOnlyOnOutputColumns.clear();
        predicatesWithOtherDependencies.clear();
        for (auto& predicate : predicates) {
            if (hasExternalDependency(predicate)) {
                predicatesWithOtherDependencies.push_back(predicate);
            } else {
                predicatesDependsOnlyOnOutputColumns.push_back(predicate);
            }
        }
    }

private:
    bool hasExternalDependency(const std::shared_ptr<Expression>& expression) {
        auto collector = DependentVarNameCollector();
        collector.visit(expression);
        for (auto& name : collector.getVarNames()) {
            if (!columnNameSet.contains(name)) {
                return true;
            }
        }
        return false;
    }

public:
    expression_vector predicatesDependsOnlyOnOutputColumns;
    expression_vector predicatesWithOtherDependencies;

private:
    std::unordered_set<std::string> columnNameSet;
};

void Planner::planTableFunctionCall(const BoundReadingClause& readingClause, LogicalPlan& plan) {
    auto& boundCall = readingClause.constCast<BoundTableFunctionCall>();
    auto analyzer = PredicatesDependencyAnalyzer(boundCall.getBindData()->columns);
    analyzer.analyze(boundCall.getConjunctivePredicates());
    DASSERT(boundCall.getTableFunc().getLogicalPlanFunc);
    boundCall.getTableFunc().getLogicalPlanFunc(this, readingClause,
        analyzer.predicatesDependsOnlyOnOutputColumns, plan);
    if (!analyzer.predicatesWithOtherDependencies.empty()) {
        appendFilters(analyzer.predicatesWithOtherDependencies, plan);
    }
}

void Planner::planLoadFrom(const BoundReadingClause& readingClause, LogicalPlan& plan) {
    auto& loadFrom = readingClause.constCast<BoundLoadFrom>();
    auto analyzer = PredicatesDependencyAnalyzer(loadFrom.getInfo()->bindData->columns);
    analyzer.analyze(loadFrom.getConjunctivePredicates());
    auto op = getTableFunctionCall(*loadFrom.getInfo());
    planReadOp(std::move(op), analyzer.predicatesDependsOnlyOnOutputColumns, plan);
    if (!analyzer.predicatesWithOtherDependencies.empty()) {
        appendFilters(analyzer.predicatesWithOtherDependencies, plan);
    }
}

void Planner::planReadOp(std::shared_ptr<LogicalOperator> op, const expression_vector& predicates,
    LogicalPlan& plan) {
    if (!plan.isEmpty()) {
        auto tmpPlan = LogicalPlan();
        tmpPlan.setLastOperator(std::move(op));
        if (!predicates.empty()) {
            appendFilters(predicates, tmpPlan);
        }
        appendCrossProduct(plan, tmpPlan, plan);
    } else {
        plan.setLastOperator(std::move(op));
        if (!predicates.empty()) {
            appendFilters(predicates, plan);
        }
    }
}

} // namespace planner
} // namespace lbug
