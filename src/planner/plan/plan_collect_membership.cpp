#include "binder/binder.h"
#include "binder/expression/aggregate_function_expression.h"
#include "binder/expression/expression_util.h"
#include "binder/expression/property_expression.h"
#include "binder/expression_binder.h"
#include "binder/expression_visitor.h"
#include "binder/query/return_with_clause/bound_projection_body.h"
#include "main/client_context.h"
#include "planner/operator/logical_aggregate.h"
#include "planner/operator/logical_distinct.h"
#include "planner/operator/logical_unwind.h"
#include "planner/plan_subquery_helpers.h"
#include "planner/planner.h"

using namespace lbug::binder;
using namespace lbug::common;

namespace lbug {
namespace planner {

// ---- Collect-membership unnest: WITH k, COLLECT(x) AS C ... WHERE y IN C ----
// Rewrites an IN-membership test over an outer COLLECT-built node list (y bound
// inside the OPTIONAL MATCH leg) into (group key, element) rows plus an equality
// predicate: WITH DISTINCT k, x._ID plus y._ID = x._ID. The list form forces per-row
// list scans/copies/hashes; the row form hash-joins instead. Needs every collect
// group non-empty (collect input is inner, so groups form from actual rows and x
// is non-null), the rows reaching the leg without fanning out (only
// pass-through/reducing ops between), and an aggregation after the clause that hides the
// padding rows (see below). Implemented append-natively: UNWIND (with
// idExpr, so x._ID is materialized into scope like a bound node-list UNWIND) +
// DISTINCT are appended to the outer plan (schemas maintained by the append helpers)
// and the predicate is rebuilt with the expression binder, so downstream planning
// (including unnest analysis, which turns the equality into a hash-join key) proceeds
// unchanged.
// The LEFT join then pads a NULL row for every element the leg does not match, where OPTIONAL
// MATCH pads one per outer row and only when nothing matches. So the clause's rows must go
// straight into an aggregation that cannot see the padding rows: it groups by values from before
// the clause, and aggregates only leg values that are NULL on padding rows (aggregates skip
// NULLs), as LDBC SNB complex-5's COUNT(post) does.

// The leg's own variables, which are NULL on a padding row. The binder rejects binding a
// relationship variable a second time, so every relationship of the leg is its own.
static std::unordered_set<std::string> collectLegOnlyVarNames(
    const QueryGraphCollection& collection, const Schema& outerSchema) {
    std::unordered_set<std::string> names;
    for (auto& node : collection.getQueryNodes()) {
        if (!outerSchema.isExpressionInScope(*node->getInternalID())) {
            names.insert(node->getUniqueName());
        }
    }
    for (auto& rel : collection.getQueryRels()) {
        names.insert(rel->getUniqueName());
    }
    return names;
}

static bool isNullOnPaddingRows(const Expression& expr,
    const std::unordered_set<std::string>& legOnlyVars) {
    if (expr.expressionType == ExpressionType::PROPERTY) {
        return legOnlyVars.contains(expr.constCast<PropertyExpression>().getVariableName());
    }
    return expr.expressionType == ExpressionType::PATTERN &&
           legOnlyVars.contains(expr.getUniqueName());
}

// Whether `expr`, computed by the projection after the clause, has the same value with and
// without the padding rows. Values from before the clause qualify, except the list, which the
// rewrite drops. The leg's variables may only be read by an aggregate whose argument is NULL on
// padding rows.
static bool ignoresPaddingRows(const std::shared_ptr<Expression>& expr,
    const std::unordered_set<std::string>& outerScope,
    const std::unordered_set<std::string>& legOnlyVars, const std::string& listName) {
    if (outerScope.contains(expr->getUniqueName())) {
        return expr->getUniqueName() != listName;
    }
    switch (expr->expressionType) {
    case ExpressionType::AGGREGATE_FUNCTION:
        // Every aggregate skips NULL input: AggregateHashTable and SimpleAggregate skip a flat
        // NULL, and each function's updateAll an unflat one.
        return expr->getNumChildren() == 1 && isNullOnPaddingRows(*expr->getChild(0), legOnlyVars);
    case ExpressionType::PROPERTY:
        return !legOnlyVars.contains(expr->constCast<PropertyExpression>().getVariableName());
    case ExpressionType::PATTERN:
        return !legOnlyVars.contains(expr->getUniqueName());
    case ExpressionType::FUNCTION:
        // A volatile value differs on every row, padding rows included.
        if (ExpressionVisitor::isVolatile(*expr)) {
            return false;
        }
        break;
    case ExpressionType::OR:
    case ExpressionType::XOR:
    case ExpressionType::AND:
    case ExpressionType::NOT:
    case ExpressionType::EQUALS:
    case ExpressionType::NOT_EQUALS:
    case ExpressionType::GREATER_THAN:
    case ExpressionType::GREATER_THAN_EQUALS:
    case ExpressionType::LESS_THAN:
    case ExpressionType::LESS_THAN_EQUALS:
    case ExpressionType::IS_NULL:
    case ExpressionType::IS_NOT_NULL:
    case ExpressionType::LITERAL:
    case ExpressionType::PARAMETER:
    case ExpressionType::CASE_ELSE:
        break;
    // Variables the clause binds, such as its matched flag (NULL on padding rows) and paths over
    // it, and expressions that read values their children do not show.
    case ExpressionType::VARIABLE:
    case ExpressionType::PATH:
    case ExpressionType::STAR:
    case ExpressionType::SUBQUERY:
    case ExpressionType::GRAPH:
    case ExpressionType::LAMBDA:
    case ExpressionType::INVALID:
        return false;
    }
    for (auto& child : ExpressionChildrenCollector::collectChildren(*expr)) {
        if (!ignoresPaddingRows(child, outerScope, legOnlyVars, listName)) {
            return false;
        }
    }
    return true;
}

static bool hidesPaddingRows(const BoundProjectionBody* projection,
    const std::unordered_set<std::string>& outerScope,
    const std::unordered_set<std::string>& legOnlyVars, const std::string& listName) {
    if (projection == nullptr || !projection->hasAggregateExpressions()) {
        return false;
    }
    auto expressions = projection->getProjectionExpressions();
    // ORDER BY runs after the aggregation and reads only its columns today; checked in case that
    // changes.
    auto& orderBy = projection->getOrderByExpressions();
    expressions.insert(expressions.end(), orderBy.begin(), orderBy.end());
    for (auto& expr : expressions) {
        if (!ignoresPaddingRows(expr, outerScope, legOnlyVars, listName)) {
            return false;
        }
    }
    return true;
}

// Top-down search for the nearest AGGREGATE producing the collect variable (by unique
// name) via a single-arg COLLECT. Read-only; other aggregates in the same op ride along
// as payloads. Returns the op, or nullptr.
static planner::LogicalOperator* findCollectAggregate(planner::LogicalOperator* op,
    const std::string& collectVarName, std::shared_ptr<Expression>& collectArg,
    expression_vector& groupKeys) {
    if (op->getOperatorType() == LogicalOperatorType::AGGREGATE) {
        auto& aggregate = op->constCast<LogicalAggregate>();
        for (auto& aggExpr : aggregate.getAggregates()) {
            if (aggExpr->expressionType != ExpressionType::AGGREGATE_FUNCTION) {
                continue;
            }
            auto& aggFunc = aggExpr->constCast<AggregateFunctionExpression>();
            if (aggFunc.getFunction().name != function::CollectFunction::name ||
                aggFunc.getNumChildren() != 1) {
                continue;
            }
            if (aggExpr->getUniqueName() == collectVarName) {
                collectArg = aggFunc.getChild(0);
                groupKeys = aggregate.getKeys();
                return groupKeys.empty() ? nullptr : op;
            }
        }
    }
    for (auto i = 0u; i < op->getNumChildren(); ++i) {
        if (auto found = findCollectAggregate(op->getChild(i).get(), collectVarName, collectArg,
                groupKeys)) {
            return found;
        }
    }
    return nullptr;
}

bool Planner::tryUnnestCollectMembership(const QueryGraphCollection& queryGraphCollection,
    expression_vector& predicates, const BoundProjectionBody* nextProjection,
    LogicalPlan& leftPlan) {
    if (!clientContext->getClientConfig()->enablePlanOptimizer) {
        return false;
    }
    // Fast path: no list-membership predicate, nothing to do.
    bool anyContains = false;
    for (auto& pred : predicates) {
        if (isListContainsFunc(pred)) {
            anyContains = true;
            break;
        }
    }
    if (!anyContains || leftPlan.isEmpty()) {
        return false;
    }
    auto outerScope = collectOuterScopeNames(*leftPlan.getSchema());
    auto legVars = collectGraphVarNames(queryGraphCollection);
    struct Convertible {
        size_t predIdx;
        std::shared_ptr<Expression> elemNode;
    };
    std::vector<Convertible> convertibles;
    std::string collectName;
    for (auto i = 0u; i < predicates.size(); ++i) {
        auto& pred = predicates[i];
        if (!isListContainsFunc(pred) || pred->getNumChildren() != 2) {
            continue;
        }
        // Determine roles order-agnostically: the list side lives in the outer scope,
        // the element side is a leg-local node/rel pattern (bound by the leg's MATCH).
        auto c0 = pred->getChild(0);
        auto c1 = pred->getChild(1);
        auto c0Outer = outerScope.contains(c0->getUniqueName());
        auto c1Outer = outerScope.contains(c1->getUniqueName());
        std::shared_ptr<Expression> listObj;
        std::shared_ptr<Expression> elemObj;
        if (c0Outer && !c1Outer) {
            listObj = c0;
            elemObj = c1;
        } else if (c1Outer && !c0Outer) {
            listObj = c1;
            elemObj = c0;
        } else {
            return false;
        }
        if (!ExpressionUtil::isNodePattern(*elemObj) && !ExpressionUtil::isRelPattern(*elemObj)) {
            return false;
        }
        if (!legVars.contains(elemObj->getUniqueName()) ||
            legVars.contains(listObj->getUniqueName())) {
            return false;
        }
        if (collectName.empty()) {
            collectName = listObj->getUniqueName();
        } else if (collectName != listObj->getUniqueName()) {
            return false;
        }
        convertibles.push_back({i, elemObj});
    }
    // Each converted test becomes y = x over the same element x, so two of them would also force
    // their elements to be equal.
    if (convertibles.size() != 1) {
        return false;
    }
    // Every remaining reference to the list must vanish with the rewrite: no other uses
    // (which would dangle once the list is dropped below), and no subqueries/lambdas
    // that could hide references from the tree walk.
    std::unordered_set<size_t> convertedIdxs;
    for (auto& conv : convertibles) {
        convertedIdxs.insert(conv.predIdx);
    }
    for (auto i = 0u; i < predicates.size(); ++i) {
        if (convertedIdxs.contains(i)) {
            continue;
        }
        if (containsSubqueryOrLambda(predicates[i]) || containsRef(predicates[i], collectName)) {
            return false;
        }
    }
    if (!hidesPaddingRows(nextProjection, outerScope,
            collectLegOnlyVarNames(queryGraphCollection, *leftPlan.getSchema()), collectName)) {
        return false;
    }
    // Locate the producing aggregate and validate the shape: single-arg COLLECT over a
    // node pattern, non-empty group keys, and an inner (null-free) build subtree, so
    // every group yields at least one (group key, element) row. Rel elements are skipped:
    // the UNWIND below materializes the element's internal ID into its own vector, which
    // UNWIND only supports for node lists (and the binder likewise only sets an UNWIND
    // idExpr for node lists).
    std::shared_ptr<Expression> collectArg;
    expression_vector groupKeys;
    auto aggOp =
        findCollectAggregate(leftPlan.getLastOperator().get(), collectName, collectArg, groupKeys);
    if (aggOp == nullptr || collectArg == nullptr || !ExpressionUtil::isNodePattern(*collectArg)) {
        return false;
    }
    // The element's internal ID. The rewritten equality (node comparison, which the
    // binder lowers to an _ID comparison) references this object, so it must be a
    // first-class in-scope expression in the outer plan: that is what lets correlated
    // planning carry it into the leg (EXPRESSIONS_SCAN) and what lets the unnest
    // analyzer turn the equality into a hash-join key. A bare _ID property has no
    // expression children, so no analyzer can derive it from the element struct.
    // A collected node still in scope (e.g. WITH a, COLLECT(a)) cannot be unwound into
    // scope again.
    auto elementID = collectArg->constCast<NodeExpression>().getInternalID();
    if (leftPlan.getSchema()->isExpressionInScope(*elementID)) {
        return false;
    }
    if (subtreeHasNullSupply(aggOp)) {
        return false;
    }
    std::vector<planner::LogicalOperator*> path;
    if (!findPath(leftPlan.getLastOperator().get(), aggOp, path) || pathHasFanOut(path)) {
        return false;
    }
    // Resolve the (group key, element) components in the current (top) scope.
    auto& schema = *leftPlan.getSchema();
    auto listObj = findInScope(schema, collectName);
    if (listObj == nullptr) {
        return false;
    }
    expression_vector distinctKeys;
    for (auto& key : groupKeys) {
        auto scoped = findInScope(schema, key->getUniqueName());
        if (scoped == nullptr) {
            return false;
        }
        distinctKeys.push_back(scoped);
    }
    // Build the equality predicates first so leftPlan is untouched on failure.
    Binder binder(clientContext);
    ExpressionBinder expressionBinder(&binder, clientContext);
    expression_vector newPreds;
    for (auto& conv : convertibles) {
        newPreds.push_back(
            expressionBinder.createEqualityComparisonExpression(conv.elemNode, collectArg));
    }
    // Append UNWIND (list -> element rows, materializing the element ID vector via
    // the UNWIND idExpr exactly like a bound UNWIND of a node list) + DISTINCT
    // (deduplicated (group key, element) rows keyed by group keys + element ID; list
    // and element struct dropped, neither is needed downstream). The ID lands in the same
    // factorized group as the element with its own vector, so all downstream consumers map it as an
    // ordinary in-scope reference.
    auto unwind =
        std::make_shared<LogicalUnwind>(listObj, collectArg, elementID, leftPlan.getLastOperator());
    appendFlattens(unwind->getGroupsPosToFlatten(), leftPlan);
    unwind->setChild(0, leftPlan.getLastOperator());
    unwind->computeFactorizedSchema();
    leftPlan.setLastOperator(unwind);
    expression_vector payloads;
    for (auto& expr : leftPlan.getSchema()->getExpressionsInScope()) {
        auto name = expr->getUniqueName();
        if (name == collectName || name == collectArg->getUniqueName()) {
            continue;
        }
        bool isKey = name == elementID->getUniqueName();
        for (auto& key : distinctKeys) {
            isKey = isKey || name == key->getUniqueName();
        }
        if (!isKey) {
            payloads.push_back(expr);
        }
    }
    distinctKeys.push_back(elementID);
    auto distinct = std::make_shared<LogicalDistinct>(distinctKeys, leftPlan.getLastOperator());
    distinct->setPayloads(std::move(payloads));
    appendFlattens(distinct->getGroupsPosToFlatten(), leftPlan);
    distinct->setChild(0, leftPlan.getLastOperator());
    distinct->computeFactorizedSchema();
    leftPlan.setLastOperator(distinct);
    for (auto i = 0u; i < convertibles.size(); ++i) {
        predicates[convertibles[i].predIdx] = newPreds[i];
    }
    return true;
}

} // namespace planner
} // namespace lbug
