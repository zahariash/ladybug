#include "optimizer/filter_push_down_optimizer.h"

#include <algorithm>
#include <array>
#include <functional>
#include <optional>
#include <unordered_set>

#include "binder/expression/literal_expression.h"
#include "binder/expression/parameter_expression.h"
#include "binder/expression/property_expression.h"
#include "binder/expression/scalar_function_expression.h"
#include "binder/expression_visitor.h"
#include "catalog/catalog.h"
#include "catalog/catalog_entry/index_catalog_entry.h"
#include "catalog/catalog_entry/table_catalog_entry.h"
#include "common/data_chunk/data_chunk_state.h"
#include "common/string_utils.h"
#include "common/types/value/nested.h"
#include "common/vector/value_vector.h"
#include "expression_evaluator/expression_evaluator_utils.h"
#include "function/list/vector_list_functions.h"
#include "main/attached_database.h"
#include "main/client_context.h"
#include "main/database_manager.h"
#include "planner/join_order/cardinality_estimator.h"
#include "planner/operator/extend/logical_extend.h"
#include "planner/operator/logical_empty_result.h"
#include "planner/operator/logical_filter.h"
#include "planner/operator/logical_hash_join.h"
#include "planner/operator/logical_projection.h"
#include "planner/operator/logical_table_function_call.h"
#include "planner/operator/scan/logical_scan_node_table.h"
#include "storage/buffer_manager/memory_manager.h"
#include "storage/index/art_index.h"
#include "storage/local_storage/local_storage.h"
#include "storage/local_storage/local_table.h"
#include "storage/storage_manager.h"
#include "storage/table/columnar_node_table_base.h"
#include "storage/table/node_table.h"

using namespace lbug::binder;
using namespace lbug::common;
using namespace lbug::planner;
using namespace lbug::storage;
using namespace lbug::catalog;

namespace lbug {
namespace optimizer {

void FilterPushDownOptimizer::rewrite(LogicalPlan* plan) {
    visitOperator(plan->getLastOperator());
}

std::shared_ptr<LogicalOperator> FilterPushDownOptimizer::visitOperator(
    const std::shared_ptr<LogicalOperator>& op) {
    switch (op->getOperatorType()) {
    case LogicalOperatorType::FILTER: {
        return visitFilterReplace(op);
    }
    case LogicalOperatorType::CROSS_PRODUCT: {
        return visitCrossProductReplace(op);
    }
    case LogicalOperatorType::EXTEND: {
        return visitExtendReplace(op);
    }
    case LogicalOperatorType::SCAN_NODE_TABLE: {
        return visitScanNodeTableReplace(op);
    }
    case LogicalOperatorType::TABLE_FUNCTION_CALL: {
        return visitTableFunctionCallReplace(op);
    }
    default: { // Stop current push down for unhandled operator.
        return visitChildren(op);
    }
    }
}

std::shared_ptr<LogicalOperator> FilterPushDownOptimizer::visitChildren(
    const std::shared_ptr<LogicalOperator>& op) {
    for (auto i = 0u; i < op->getNumChildren(); ++i) {
        // Start new push down for child.
        auto optimizer = FilterPushDownOptimizer(context, cardinalityEstimator);
        op->setChild(i, optimizer.visitOperator(op->getChild(i)));
    }
    op->computeFlatSchema();
    return finishPushDown(op);
}

std::shared_ptr<LogicalOperator> FilterPushDownOptimizer::visitFilterReplace(
    const std::shared_ptr<LogicalOperator>& op) {
    auto& filter = op->constCast<LogicalFilter>();
    auto predicate = filter.getPredicate();
    if (predicate->expressionType == ExpressionType::LITERAL) {
        // Avoid executing child plan if literal is Null or False.
        auto& literalExpr = predicate->constCast<LiteralExpression>();
        if (literalExpr.isNull() || !literalExpr.getValue().getValue<bool>()) {
            // Keep the filter over writes: an empty result would skip them.
            if (filter.getChild(0)->hasUpdateRecursive()) {
                return visitChildren(op);
            }
            return std::make_shared<LogicalEmptyResult>(*op->getSchema());
        }
        // Ignore if literal is True.
    } else {
        predicateSet.addPredicate(predicate);
    }
    return visitOperator(filter.getChild(0));
}

// A join key is a column of its own input, or an expression that only its own input can evaluate
// and that is not volatile: a computed key runs once per row of its input, while a filter over two
// flat inputs runs once per pair. A computed key must not be nested: the hash table compares NODE
// and REL values by internal ID, while `=` compares all their fields.
static bool isJoinKeyOf(const std::shared_ptr<Expression>& key, const Schema& own,
    const Schema& other) {
    if (own.isExpressionInScope(*key)) {
        return true;
    }
    return !LogicalTypeUtils::isNested(key->dataType) && own.evaluable(*key) &&
           !other.evaluable(*key) && !ExpressionVisitor::isVolatile(*key);
}

// Computes the keys that are not columns of the child yet, keeping the child's columns.
static std::shared_ptr<LogicalOperator> projectMissingKeys(
    const std::shared_ptr<LogicalOperator>& child, const expression_vector& keys) {
    auto schema = child->getSchema();
    auto expressions = schema->getExpressionsInScope();
    auto numColumns = expressions.size();
    std::unordered_set<std::string> projectedKeys;
    for (auto& key : keys) {
        if (!schema->isExpressionInScope(*key) &&
            projectedKeys.insert(key->getUniqueName()).second) {
            expressions.push_back(key);
        }
    }
    if (expressions.size() == numColumns) {
        return child;
    }
    auto projection = std::make_shared<LogicalProjection>(std::move(expressions), child);
    projection->computeFlatSchema();
    projection->setCardinality(child->getCardinality());
    return projection;
}

std::shared_ptr<LogicalOperator> FilterPushDownOptimizer::visitCrossProductReplace(
    const std::shared_ptr<LogicalOperator>& op) {
    auto remainingPSet = PredicateSet();
    auto probePSet = PredicateSet();
    auto buildPSet = PredicateSet();
    for (auto& p : predicateSet.getAllPredicates()) {
        auto inProbe = op->getChild(0)->getSchema()->evaluable(*p);
        auto inBuild = op->getChild(1)->getSchema()->evaluable(*p);
        if (inProbe && !inBuild) {
            probePSet.addPredicate(p);
        } else if (!inProbe && inBuild) {
            buildPSet.addPredicate(p);
        } else {
            remainingPSet.addPredicate(p);
        }
    }
    DASSERT(op->getNumChildren() == 2);
    // Push probe side
    auto probeOptimizer =
        FilterPushDownOptimizer(context, cardinalityEstimator, std::move(probePSet));
    op->setChild(0, probeOptimizer.visitOperator(op->getChild(0)));
    // Push build side
    auto buildOptimizer =
        FilterPushDownOptimizer(context, cardinalityEstimator, std::move(buildPSet));
    op->setChild(1, buildOptimizer.visitOperator(op->getChild(1)));

    auto probeSchema = op->getChild(0)->getSchema();
    auto buildSchema = op->getChild(1)->getSchema();
    expression_vector predicates;
    std::vector<join_condition_t> joinConditions;
    std::vector<join_condition_t> computedJoinConditions;
    expression_vector computedJoinPredicates;
    for (auto& predicate : remainingPSet.equalityPredicates) {
        auto left = predicate->getChild(0);
        auto right = predicate->getChild(1);
        if (probeSchema->isExpressionInScope(*left) && buildSchema->isExpressionInScope(*right)) {
            joinConditions.emplace_back(left, right);
        } else if (probeSchema->isExpressionInScope(*right) &&
                   buildSchema->isExpressionInScope(*left)) {
            joinConditions.emplace_back(right, left);
        } else if (isJoinKeyOf(left, *probeSchema, *buildSchema) &&
                   isJoinKeyOf(right, *buildSchema, *probeSchema)) {
            computedJoinConditions.emplace_back(left, right);
            computedJoinPredicates.push_back(predicate);
        } else if (isJoinKeyOf(right, *probeSchema, *buildSchema) &&
                   isJoinKeyOf(left, *buildSchema, *probeSchema)) {
            computedJoinConditions.emplace_back(right, left);
            computedJoinPredicates.push_back(predicate);
        } else {
            // Collect predicates that cannot be rewritten as join conditions.
            predicates.push_back(predicate);
        }
    }
    // Computed keys only replace a cross product. Added to a join that has column keys, they can
    // force a factorized build side to be flattened.
    auto computedKeys = joinConditions.empty();
    if (computedKeys) {
        joinConditions = std::move(computedJoinConditions);
    } else {
        predicates.insert(predicates.end(), computedJoinPredicates.begin(),
            computedJoinPredicates.end());
    }
    if (joinConditions.empty()) { // Nothing to push down. Terminate.
        return finishPushDown(op);
    }
    auto probeChild = op->getChild(0);
    auto buildChild = op->getChild(1);
    expression_vector columns;
    if (computedKeys) {
        columns = probeSchema->getExpressionsInScope();
        auto buildColumns = buildSchema->getExpressionsInScope();
        columns.insert(columns.end(), buildColumns.begin(), buildColumns.end());
        expression_vector probeKeys, buildKeys;
        for (auto& [probeKey, buildKey] : joinConditions) {
            probeKeys.push_back(probeKey);
            buildKeys.push_back(buildKey);
        }
        // Keys are evaluated for every row of their input, so a key that fails to evaluate, e.g. a
        // failed cast, fails the query even when the other input is empty.
        probeChild = projectMissingKeys(probeChild, probeKeys);
        buildChild = projectMissingKeys(buildChild, buildKeys);
    }
    auto hashJoin = std::make_shared<LogicalHashJoin>(joinConditions, JoinType::INNER,
        nullptr /* mark */, std::move(probeChild), std::move(buildChild), 0 /* cardinality */);
    // For non-id based joins, we disable side way information passing.
    hashJoin->getSIPInfoUnsafe().position = SemiMaskPosition::PROHIBIT;
    hashJoin->computeFlatSchema();
    if (cardinalityEstimator != nullptr) {
        hashJoin->setCardinality(cardinalityEstimator->estimateHashJoin(joinConditions,
            *hashJoin->getChild(0), *hashJoin->getChild(1)));
    }
    // Apply remaining predicates.
    predicates.insert(predicates.end(), remainingPSet.nonEqualityPredicates.begin(),
        remainingPSet.nonEqualityPredicates.end());
    std::shared_ptr<LogicalOperator> root = hashJoin;
    if (!predicates.empty()) {
        root = appendFiltersStatsAware(std::move(predicates), hashJoin);
    }
    if (!computedKeys) {
        return root;
    }
    // A computed key must not become a column above the join: an operator there that evaluates
    // the same expression, e.g. after an optional join that nulls the key, would read it instead.
    auto projection = std::make_shared<LogicalProjection>(std::move(columns), root);
    projection->computeFlatSchema();
    projection->setCardinality(root->getCardinality());
    return projection;
}

static ColumnPredicateSet getPredicateSet(const Expression& column,
    const binder::expression_vector& predicates) {
    auto predicateSet = ColumnPredicateSet();
    for (auto& predicate : predicates) {
        auto columnPredicate = ColumnPredicateUtil::tryConvert(column, *predicate);
        if (columnPredicate == nullptr) {
            continue;
        }
        predicateSet.addPredicate(std::move(columnPredicate));
    }
    return predicateSet;
}

static std::vector<ColumnPredicateSet> getColumnPredicateSets(const expression_vector& columns,
    const expression_vector& predicates) {
    std::vector<ColumnPredicateSet> predicateSets;
    for (auto& column : columns) {
        predicateSets.push_back(getPredicateSet(*column, predicates));
    }
    return predicateSets;
}

static bool isConstantExpression(const std::shared_ptr<Expression> expression) {
    switch (expression->expressionType) {
    case ExpressionType::LITERAL:
    case ExpressionType::PARAMETER: {
        return true;
    }
    // TODO(Xiyang): fold parameter expression in binder.
    case ExpressionType::FUNCTION: {
        auto& func = expression->constCast<ScalarFunctionExpression>();
        if (func.isCast()) {
            return isConstantExpression(func.getChild(0));
        } else {
            return false;
        }
    }
    default:
        return false;
    }
}

static bool isNodeProperty(const Expression& expression, const Expression& nodeID) {
    if (expression.expressionType != ExpressionType::PROPERTY) {
        return false;
    }
    auto& property = expression.constCast<PropertyExpression>();
    return property.getVariableName() == nodeID.constCast<PropertyExpression>().getVariableName();
}

// Returns the name of a secondary ART index on the property, or an empty string if none exists.
static std::string getSecondaryARTIndexName(const PropertyExpression& property, table_id_t tableID,
    main::ClientContext* context, const std::string& dbName) {
    if (property.isPrimaryKey(tableID) || !property.hasProperty(tableID)) {
        return {};
    }
    auto [cat, sm] = main::DatabaseManager::resolveTableStorage(*context, tableID, dbName);
    auto transaction = transaction::Transaction::Get(*context);
    auto tableEntry = cat->getTableCatalogEntry(transaction, tableID);
    // Bind-time property presence (hasProperty) can disagree with the catalog entry
    // resolved here (e.g. ANY-graph tables share IDs with main-catalog tables and
    // resolveTableStorage with an empty dbName prefers the main catalog). Never throw
    // from the optimizer on that mismatch; skip the rewrite and keep scan + filter.
    if (!tableEntry->containsProperty(property.getPropertyName())) {
        return {};
    }
    const auto propertyID = tableEntry->getPropertyID(property.getPropertyName());
    auto* table = sm->getTable(tableID)->ptrCast<NodeTable>();
    for (auto* indexEntry : cat->getIndexEntries(transaction, tableID)) {
        if (!indexEntry->containsPropertyID(propertyID) ||
            !StringUtils::caseInsensitiveEquals(indexEntry->getIndexType(),
                ArtPrimaryKeyIndex::getIndexType().typeName)) {
            continue;
        }
        auto index = table->getIndex(indexEntry->getIndexName());
        if (!index.has_value() || index.value()->isPrimary()) {
            continue;
        }
        return indexEntry->getIndexName();
    }
    return {};
}

static const TableStats* getStorageStats(const CardinalityEstimator* cardinalityEstimator,
    table_id_t tableID) {
    if (cardinalityEstimator == nullptr) {
        return nullptr;
    }
    auto* stats = cardinalityEstimator->getTableStats(tableID);
    return stats != nullptr && stats->storageStats.has_value() ? &*stats->storageStats : nullptr;
}

double FilterPushDownOptimizer::estimateScanCost(double numRows, uint64_t numListKeys) const {
    const auto numThreads = std::max<uint64_t>(1, context->getClientConfig()->numThreads);
    if (numListKeys == 0) {
        return PlannerKnobs::SCAN_STARTUP_COST + numRows * PlannerKnobs::SCAN_ROW_COST / numThreads;
    }
    return PlannerKnobs::SCAN_STARTUP_COST +
           numRows * PlannerKnobs::IN_LIST_SCAN_ROW_COST / numThreads +
           static_cast<double>(numListKeys) * PlannerKnobs::IN_LIST_SCAN_KEY_COST;
}

bool FilterPushDownOptimizer::isPrimaryKeyLookupCheaper(table_id_t tableID,
    uint64_t numKeys) const {
    auto* stats = getStorageStats(cardinalityEstimator, tableID);
    if (stats == nullptr) {
        return true;
    }
    const auto indexCost =
        numKeys * (PlannerKnobs::ART_INDEX_KEY_LOOKUP_COST + PlannerKnobs::INDEX_ROW_FETCH_COST);
    return indexCost < PlannerKnobs::INDEX_SCAN_COST_MARGIN *
                           estimateScanCost(static_cast<double>(stats->getTableCard()), numKeys);
}

// Number of keys in a constant key list: a literal, a parameter, or a cast of either.
static uint64_t getNumKeys(const Expression& keys) {
    if (keys.expressionType == ExpressionType::FUNCTION) {
        return getNumKeys(*keys.getChild(0));
    }
    if (keys.expressionType != ExpressionType::LITERAL &&
        keys.expressionType != ExpressionType::PARAMETER) {
        return 1;
    }
    const auto value = keys.expressionType == ExpressionType::LITERAL ?
                           keys.constCast<LiteralExpression>().getValue() :
                           keys.constCast<ParameterExpression>().getValue();
    return value.getDataType().getLogicalTypeID() == LogicalTypeID::LIST ? value.getChildrenSize() :
                                                                           1;
}

// The index-or-scan choice for a rewritten key list depends on its size, so a plan that took the
// index can't be reused for other values of a parameter in the list.
static void markParameterBakedIntoPlan(const Expression& keys) {
    if (keys.expressionType == ExpressionType::PARAMETER) {
        keys.constCast<ParameterExpression>().markBakedIntoPlan();
    } else if (keys.expressionType == ExpressionType::FUNCTION && keys.getNumChildren() > 0) {
        markParameterBakedIntoPlan(*keys.getChild(0));
    }
}

// Adds the number of index entries under each literal key, for up to MAX_PROBED_INDEX_KEYS keys,
// to numMatchedRows and returns how many keys were counted.
static uint64_t countLiteralKeyEntries(ArtPrimaryKeyIndex& index, const Expression& keys,
    bool isKeyList, const LogicalType& keyType, MemoryManager* memoryManager,
    double& numMatchedRows) {
    if (keys.expressionType != ExpressionType::LITERAL) {
        return 0;
    }
    auto value = keys.constCast<LiteralExpression>().getValue();
    std::vector<const Value*> keyValues;
    if (isKeyList) {
        const auto numKeys =
            std::min<uint64_t>(value.getChildrenSize(), PlannerKnobs::MAX_PROBED_INDEX_KEYS);
        for (auto i = 0u; i < numKeys; ++i) {
            keyValues.push_back(NestedVal::getChildVal(&value, i));
        }
    } else {
        keyValues.push_back(&value);
    }
    ValueVector keyVector(keyType.copy(), memoryManager);
    keyVector.state = DataChunkState::getSingleValueDataChunkState();
    double numEntries = 0;
    for (auto* keyValue : keyValues) {
        if (keyValue->getDataType() != keyType) {
            return 0;
        }
        if (keyValue->isNull()) {
            continue;
        }
        keyVector.copyFromValue(0, *keyValue);
        numEntries += static_cast<double>(index.countKey(&keyVector, 0));
    }
    numMatchedRows += numEntries;
    return keyValues.size();
}

bool FilterPushDownOptimizer::isSecondaryARTLookupCheaper(table_id_t tableID,
    const std::string& dbName, const PropertyExpression& property, const std::string& indexName,
    const Expression& keys, bool isKeyList) const {
    auto* stats = getStorageStats(cardinalityEstimator, tableID);
    if (stats == nullptr) {
        return true;
    }
    const auto numKeys = isKeyList ? getNumKeys(keys) : 1;
    const auto numRows = static_cast<double>(stats->getTableCard());
    auto* sm = main::DatabaseManager::resolveTableStorage(*context, tableID, dbName).second;
    auto index = sm->getTable(tableID)->ptrCast<NodeTable>()->getIndex(indexName);
    if (!index.has_value()) {
        return true;
    }
    auto& artIndex = index.value()->cast<ArtPrimaryKeyIndex>();
    // Literal keys are counted in the index: a per-key average misjudges hot keys and columns
    // whose distinct-value estimate is stale.
    double numMatchedRows = 0;
    const auto numCountedKeys = countLiteralKeyEntries(artIndex, keys, isKeyList,
        property.getDataType(), MemoryManager::Get(*context), numMatchedRows);
    if (numCountedKeys < numKeys) {
        const auto numDistinct = stats->getNumDistinctValues(artIndex.getIndexInfo().columnIDs[0]);
        if (numDistinct == 0) {
            return true;
        }
        const auto rowsPerKey = std::max(1.0, numRows / static_cast<double>(numDistinct));
        numMatchedRows += static_cast<double>(numKeys - numCountedKeys) * rowsPerKey;
    }
    numMatchedRows = std::min(numRows, numMatchedRows);
    const auto indexCost =
        numKeys * PlannerKnobs::ART_INDEX_KEY_LOOKUP_COST +
        numMatchedRows * PlannerKnobs::INDEX_ROW_FETCH_COST +
        getNumUncommittedRows(tableID) * PlannerKnobs::UNCOMMITTED_ROW_MATCH_COST;
    return indexCost < PlannerKnobs::INDEX_SCAN_COST_MARGIN *
                           estimateScanCost(numRows, isKeyList ? numKeys : 0);
}

// The ART index lacks this transaction's inserts, so each lookup also checks all of the
// transaction's uncommitted rows.
double FilterPushDownOptimizer::getNumUncommittedRows(table_id_t tableID) const {
    auto* localStorage = transaction::Transaction::Get(*context)->getLocalStorage();
    if (localStorage == nullptr) {
        return 0;
    }
    auto* localTable = localStorage->getLocalTable(tableID);
    return localTable == nullptr ? 0 : static_cast<double>(localTable->getNumTotalRows());
}

// A constant range bound (a literal, a parameter, or a cast of a literal, as the binder writes a
// bound on a SERIAL key) as a single-value vector, or nullptr if its value isn't known while
// planning or is NULL (a NULL bound matches no rows, and the index returns none at once).
static std::unique_ptr<ValueVector> evaluateRangeBound(const std::shared_ptr<Expression>& bound,
    main::ClientContext* context, MemoryManager* memoryManager) {
    std::optional<Value> value;
    if (bound->expressionType == ExpressionType::PARAMETER) {
        value = bound->constCast<ParameterExpression>().getValue();
    } else {
        // The constant evaluator has no parameter values, so a cast of a parameter stays unknown.
        try {
            value = evaluator::ExpressionEvaluatorUtils::evaluateConstantExpression(bound, context);
        } catch (const Exception&) {
            return nullptr;
        }
    }
    if (value->isNull() || value->getDataType() != bound->getDataType()) {
        return nullptr;
    }
    auto vector = std::make_unique<ValueVector>(bound->getDataType().copy(), memoryManager);
    vector->state = DataChunkState::getSingleValueDataChunkState();
    vector->copyFromValue(0, *value);
    return vector;
}

bool FilterPushDownOptimizer::isPrimaryKeyRangeLookupCheaper(table_id_t tableID, Index& index,
    const PrimaryKeyRangePredicate& range) const {
    // A FLOAT or DOUBLE range keeps its index lookup, as on main: moving it to a filter would drop
    // the NaN rows the lookup returns (see hasFloatingPointKey).
    const auto keyType = index.getIndexInfo().keyDataTypes[0];
    if (keyType == PhysicalTypeID::FLOAT || keyType == PhysicalTypeID::DOUBLE) {
        return true;
    }
    auto* stats = getStorageStats(cardinalityEstimator, tableID);
    if (stats == nullptr) {
        return true;
    }
    auto* memoryManager = MemoryManager::Get(*context);
    std::unique_ptr<ValueVector> lowerBound, upperBound;
    if (range.lowerBound != nullptr) {
        lowerBound = evaluateRangeBound(range.lowerBound, context, memoryManager);
        if (lowerBound == nullptr) {
            return true;
        }
    }
    if (range.upperBound != nullptr) {
        upperBound = evaluateRangeBound(range.upperBound, context, memoryManager);
        if (upperBound == nullptr) {
            return true;
        }
    }
    const auto maxIndexCost =
        PlannerKnobs::INDEX_SCAN_COST_MARGIN *
        estimateScanCost(static_cast<double>(stats->getTableCard()), 0 /* numListKeys */);
    const auto fixedCost =
        PlannerKnobs::ART_INDEX_KEY_LOOKUP_COST +
        getNumUncommittedRows(tableID) * PlannerKnobs::UNCOMMITTED_ROW_MATCH_COST;
    if (fixedCost >= maxIndexCost) {
        return false;
    }
    const auto maxRows =
        static_cast<uint64_t>((maxIndexCost - fixedCost) / PlannerKnobs::INDEX_ROW_FETCH_COST);
    // Counting stops at MAX_PROBED_RANGE_ENTRIES and a longer range is scanned, which caps the
    // planning cost.
    const auto probeLimit = std::min<uint64_t>(maxRows, PlannerKnobs::MAX_PROBED_RANGE_ENTRIES);
    std::vector<offset_t> entries;
    index.scanPrimaryKeyRange(lowerBound.get(), 0, range.lowerInclusive, upperBound.get(), 0,
        range.upperInclusive, probeLimit + 1, entries, [](offset_t) { return true; });
    return entries.size() <= probeLimit;
}

static std::optional<std::pair<std::shared_ptr<Expression>, std::string>>
popSecondaryARTEqualityComparison(PredicateSet& predicateSet, const Expression& nodeID,
    table_id_t tableID, main::ClientContext* context, const std::string& dbName,
    const std::function<bool(const PropertyExpression&, const Expression&, const std::string&)>&
        isIndexCheaper) {
    for (auto i = 0u; i < predicateSet.equalityPredicates.size(); ++i) {
        auto predicate = predicateSet.equalityPredicates[i];
        auto lhs = predicate->getChild(0);
        auto rhs = predicate->getChild(1);
        if (!isNodeProperty(*lhs, nodeID) && isNodeProperty(*rhs, nodeID)) {
            std::swap(lhs, rhs);
        }
        if (!isNodeProperty(*lhs, nodeID) || !isConstantExpression(rhs)) {
            continue;
        }
        auto& property = lhs->constCast<PropertyExpression>();
        auto indexName = getSecondaryARTIndexName(property, tableID, context, dbName);
        if (indexName.empty() || !isIndexCheaper(property, *rhs, indexName)) {
            continue;
        }
        predicateSet.equalityPredicates.erase(predicateSet.equalityPredicates.begin() + i);
        return std::make_pair(rhs, indexName);
    }
    return std::nullopt;
}

static bool isListContains(const Expression& expression) {
    if (expression.expressionType != ExpressionType::FUNCTION) {
        return false;
    }
    auto& name = expression.constCast<ScalarFunctionExpression>().getFunction().name;
    return name == function::ListContainsFunction::name || name == function::ListHasFunction::name;
}

// The ART index stores FLOAT and DOUBLE NaNs as ordinary keys, while a filter never matches NaN, so
// an ART lookup returns NaN rows a scan doesn't. IN on such a key stays a scan; the hash index
// compares keys by IEEE rules.
static bool hasFloatingPointKey(const PropertyExpression& property) {
    const auto type = property.getDataType().getPhysicalType();
    return type == PhysicalTypeID::FLOAT || type == PhysicalTypeID::DOUBLE;
}

// Pops `n.property IN <constant list>` for which canUseIndex(property, list) holds and returns the
// list. The list must already have the property's type, so its elements are usable as index keys.
static std::shared_ptr<Expression> popInListComparison(PredicateSet& predicateSet,
    const Expression& nodeID,
    const std::function<bool(const PropertyExpression&, const Expression&)>& canUseIndex) {
    auto& predicates = predicateSet.nonEqualityPredicates;
    for (auto i = 0u; i < predicates.size(); ++i) {
        if (!isListContains(*predicates[i])) {
            continue;
        }
        auto list = predicates[i]->getChild(0);
        auto element = predicates[i]->getChild(1);
        if (!isNodeProperty(*element, nodeID) || !isConstantExpression(list) ||
            list->getDataType().getLogicalTypeID() != LogicalTypeID::LIST ||
            ListType::getChildType(list->getDataType()) != element->getDataType() ||
            !canUseIndex(element->constCast<PropertyExpression>(), *list)) {
            continue;
        }
        predicates.erase(predicates.begin() + i);
        return list;
    }
    return nullptr;
}

std::shared_ptr<LogicalOperator> FilterPushDownOptimizer::visitScanNodeTableReplace(
    const std::shared_ptr<LogicalOperator>& op) {
    auto& scan = op->cast<LogicalScanNodeTable>();
    prunePartitions(scan);
    if (scan.getTableIDs().empty()) {
        return std::make_shared<LogicalEmptyResult>(*scan.getSchema());
    }
    auto nodeID = scan.getNodeID();
    // Apply column predicates.
    if (context->getClientConfig()->enableZoneMap) {
        scan.setPropertyPredicates(
            getColumnPredicateSets(scan.getProperties(), predicateSet.getAllPredicates()));
    }
    // Apply index scan
    auto tableIDs = scan.getTableIDs();
    std::shared_ptr<Expression> primaryKeyEqualityComparison = nullptr;
    auto& dbMap = scan.getTableDBMap();
    auto getResolvedTable = [&](table_id_t id) -> storage::NodeTable* {
        auto dbIt = dbMap.find(id);
        auto dbName = dbIt != dbMap.end() ? dbIt->second : std::string{};
        auto [cat, sm] = main::DatabaseManager::resolveTableStorage(*context, id, dbName);
        return sm->getTable(id)->ptrCast<storage::NodeTable>();
    };
    std::string dbName;
    // Set when the cost guard turns down a secondary `=` lookup or a primary-key range: a FLOAT or
    // DOUBLE equality after it then stays a filter, as on main, since its lookup could return NaN
    // rows (see
    // hasFloatingPointKey).
    bool rejectedIndexLookup = false;
    if (tableIDs.size() == 1) {
        primaryKeyEqualityComparison =
            predicateSet.popNodePKEqualityComparison(*nodeID, tableIDs[0]);
        auto dbIt = dbMap.find(tableIDs[0]);
        dbName = dbIt != dbMap.end() ? dbIt->second : std::string{};
    }
    if (primaryKeyEqualityComparison != nullptr) { // Try rewrite index scan
        auto* table = getResolvedTable(tableIDs[0]);
        // Columnar-backed tables (icebug-disk, Arrow) have no usable primary key index;
        // keep the scan + filter instead of rewriting to an index lookup that misses.
        auto rhs = primaryKeyEqualityComparison->getChild(1);
        if (dynamic_cast<storage::ColumnarNodeTableBase*>(table) != nullptr) {
            predicateSet.addPredicate(primaryKeyEqualityComparison);
        } else if (table->tryGetPrimaryKeyIndex() != nullptr && isConstantExpression(rhs)) {
            auto extraInfo = std::make_unique<PrimaryKeyScanInfo>(rhs);
            scan.setScanType(LogicalScanNodeTableType::PRIMARY_KEY_SCAN);
            scan.setExtraInfo(std::move(extraInfo));
            scan.computeFlatSchema();
        } else {
            // Cannot rewrite and add predicate back.
            predicateSet.addPredicate(primaryKeyEqualityComparison);
        }
    } else if (tableIDs.size() == 1) {
        auto* table = getResolvedTable(tableIDs[0]);
        auto* pkIndex = table->tryGetPrimaryKeyIndex();
        std::shared_ptr<Expression> primaryKeyList = nullptr;
        if (pkIndex != nullptr && dynamic_cast<storage::ColumnarNodeTableBase*>(table) == nullptr) {
            const auto isHashIndex = pkIndex->getIndexInfo().indexType !=
                                     storage::ArtPrimaryKeyIndex::getIndexType().typeName;
            primaryKeyList = popInListComparison(predicateSet, *nodeID,
                [&](const PropertyExpression& property, const Expression& list) {
                    return property.isPrimaryKey(tableIDs[0]) &&
                           (isHashIndex ||
                               (!hasFloatingPointKey(property) &&
                                   isPrimaryKeyLookupCheaper(tableIDs[0], getNumKeys(list))));
                });
        }
        if (primaryKeyList != nullptr) {
            markParameterBakedIntoPlan(*primaryKeyList);
            scan.setScanType(LogicalScanNodeTableType::PRIMARY_KEY_SCAN);
            scan.setExtraInfo(PrimaryKeyScanInfo::createKeyList(std::move(primaryKeyList)));
            scan.computeFlatSchema();
        } else if (pkIndex != nullptr && pkIndex->getIndexInfo().indexType ==
                                             storage::ArtPrimaryKeyIndex::getIndexType().typeName) {
            auto remainingPredicates = predicateSet.copy();
            auto primaryKeyRangeComparison =
                remainingPredicates.popNodePKRangeComparison(*nodeID, tableIDs[0]);
            if (primaryKeyRangeComparison.hasBound() &&
                isPrimaryKeyRangeLookupCheaper(tableIDs[0], *pkIndex, primaryKeyRangeComparison)) {
                predicateSet = std::move(remainingPredicates);
                auto extraInfo = std::make_unique<PrimaryKeyScanInfo>(
                    primaryKeyRangeComparison.lowerBound, primaryKeyRangeComparison.lowerInclusive,
                    primaryKeyRangeComparison.upperBound, primaryKeyRangeComparison.upperInclusive);
                scan.setScanType(LogicalScanNodeTableType::PRIMARY_KEY_SCAN);
                scan.setExtraInfo(std::move(extraInfo));
                scan.computeFlatSchema();
            } else if (primaryKeyRangeComparison.hasBound()) {
                // A plan that keeps the index serves every parameter value; one that scans holds
                // only for the values it was planned with.
                for (const auto& bound :
                    {primaryKeyRangeComparison.lowerBound, primaryKeyRangeComparison.upperBound}) {
                    if (bound != nullptr) {
                        markParameterBakedIntoPlan(*bound);
                    }
                }
                rejectedIndexLookup = true;
            }
        }
    }
    if (scan.getScanType() == LogicalScanNodeTableType::SCAN && tableIDs.size() == 1) {
        auto secondaryIndexComparison =
            popSecondaryARTEqualityComparison(predicateSet, *nodeID, tableIDs[0], context, dbName,
                [&](const PropertyExpression& property, const Expression& key,
                    const std::string& indexName) {
                    if (hasFloatingPointKey(property)) {
                        return !rejectedIndexLookup;
                    }
                    if (isSecondaryARTLookupCheaper(tableIDs[0], dbName, property, indexName, key,
                            false /* isKeyList */)) {
                        return true;
                    }
                    rejectedIndexLookup = true;
                    return false;
                });
        if (secondaryIndexComparison.has_value()) {
            scan.setScanType(LogicalScanNodeTableType::SECONDARY_INDEX_SCAN);
            scan.setExtraInfo(std::make_unique<SecondaryIndexScanInfo>(
                secondaryIndexComparison->second, secondaryIndexComparison->first));
            scan.computeFlatSchema();
        } else {
            std::string indexName;
            auto keyList = popInListComparison(predicateSet, *nodeID,
                [&](const PropertyExpression& property, const Expression& list) {
                    indexName = getSecondaryARTIndexName(property, tableIDs[0], context, dbName);
                    return !indexName.empty() && !hasFloatingPointKey(property) &&
                           isSecondaryARTLookupCheaper(tableIDs[0], dbName, property, indexName,
                               list, true /* isKeyList */);
                });
            if (keyList != nullptr) {
                markParameterBakedIntoPlan(*keyList);
                scan.setScanType(LogicalScanNodeTableType::SECONDARY_INDEX_SCAN);
                scan.setExtraInfo(std::make_unique<SecondaryIndexScanInfo>(indexName,
                    std::move(keyList), true /* isKeyList */));
                scan.computeFlatSchema();
            }
        }
    }
    return finishPushDown(op);
}

std::shared_ptr<LogicalOperator> FilterPushDownOptimizer::visitTableFunctionCallReplace(
    const std::shared_ptr<LogicalOperator>& op) {
    auto& tableFunctionCall = op->cast<LogicalTableFunctionCall>();
    if (!tableFunctionCall.getTableFunc().supportsPushDownFunc()) {
        return finishPushDown(op);
    }
    std::vector<ColumnPredicateSet> columnPredicates;
    std::unordered_set<const Expression*> pushedPredicates;
    auto predicates = predicateSet.getAllPredicates();
    for (auto& column : tableFunctionCall.getBindData()->columns) {
        auto columnPredicateSet = ColumnPredicateSet();
        for (auto& predicate : predicates) {
            auto columnPredicate = ColumnPredicateUtil::tryConvert(*column, *predicate);
            if (columnPredicate == nullptr) {
                continue;
            }
            columnPredicateSet.addPredicate(std::move(columnPredicate));
            pushedPredicates.insert(predicate.get());
        }
        columnPredicates.push_back(std::move(columnPredicateSet));
    }
    tableFunctionCall.setColumnPredicates(std::move(columnPredicates));
    auto remainingPredicates = PredicateSet();
    for (auto& predicate : predicates) {
        if (!pushedPredicates.contains(predicate.get())) {
            remainingPredicates.addPredicate(predicate);
        }
    }
    predicateSet = std::move(remainingPredicates);
    return finishPushDown(op);
}

std::shared_ptr<LogicalOperator> FilterPushDownOptimizer::visitExtendReplace(
    const std::shared_ptr<LogicalOperator>& op) {
    if (op->ptrCast<BaseLogicalExtend>()->isRecursive() ||
        !context->getClientConfig()->enableZoneMap) {
        return visitChildren(op);
    }
    auto& extend = op->cast<LogicalExtend>();
    // Apply column predicates.
    auto columnPredicates =
        getColumnPredicateSets(extend.getProperties(), predicateSet.getAllPredicates());
    extend.setPropertyPredicates(std::move(columnPredicates));
    return visitChildren(op);
}

std::shared_ptr<LogicalOperator> FilterPushDownOptimizer::finishPushDown(
    std::shared_ptr<LogicalOperator> op) {
    if (predicateSet.isEmpty()) {
        return op;
    }
    auto predicates = predicateSet.getAllPredicates();
    auto root = appendFiltersStatsAware(std::move(predicates), op);
    predicateSet.clear();
    return root;
}

std::shared_ptr<LogicalOperator> FilterPushDownOptimizer::appendFilters(
    const expression_vector& predicates, std::shared_ptr<LogicalOperator> child) {
    if (predicates.empty()) {
        return child;
    }
    auto root = child;
    for (auto& p : predicates) {
        root = appendFilter(p, root);
    }
    return root;
}

std::shared_ptr<LogicalOperator> FilterPushDownOptimizer::appendFiltersStatsAware(
    expression_vector predicates, std::shared_ptr<LogicalOperator> child) {
    if (predicates.empty() || cardinalityEstimator == nullptr) {
        return appendFilters(predicates, std::move(child));
    }
    auto root = child;
    while (!predicates.empty()) {
        auto bestIdx = 0u;
        auto bestCardinality = cardinalityEstimator->estimateFilter(*root, *predicates[bestIdx]);
        for (auto i = 1u; i < predicates.size(); ++i) {
            const auto cardinality = cardinalityEstimator->estimateFilter(*root, *predicates[i]);
            if (cardinality < bestCardinality) {
                bestCardinality = cardinality;
                bestIdx = i;
            }
        }
        auto predicate = predicates[bestIdx];
        predicates.erase(predicates.begin() + bestIdx);
        root = appendFilter(std::move(predicate), root);
        root->setCardinality(bestCardinality);
    }
    return root;
}

std::shared_ptr<LogicalOperator> FilterPushDownOptimizer::appendFilter(
    std::shared_ptr<Expression> predicate, std::shared_ptr<LogicalOperator> child) {
    auto printInfo = std::make_unique<OPPrintInfo>();
    auto filter = std::make_shared<LogicalFilter>(std::move(predicate), std::move(child));
    filter->computeFlatSchema();
    return filter;
}

void PredicateSet::addPredicate(std::shared_ptr<Expression> predicate) {
    if (predicate->expressionType == ExpressionType::EQUALS) {
        equalityPredicates.push_back(std::move(predicate));
    } else {
        nonEqualityPredicates.push_back(std::move(predicate));
    }
}

static bool isNodePrimaryKey(const Expression& expression, const Expression& nodeID,
    table_id_t tableID) {
    if (expression.expressionType != ExpressionType::PROPERTY) {
        // not property
        return false;
    }
    auto& property = expression.constCast<PropertyExpression>();
    if (property.getVariableName() != nodeID.constCast<PropertyExpression>().getVariableName()) {
        // not property for node
        return false;
    }
    // A primary key identifies a row only within its own table. After partition pruning the
    // scan may cover a single partition child of a multi-table variable, so ask the per-table
    // question for the remaining table instead of the cross-table uniqueness guarantee.
    return property.isPrimaryKey(tableID);
}

std::shared_ptr<Expression> PredicateSet::popNodePKEqualityComparison(const Expression& nodeID,
    table_id_t tableID) {
    // We pop when the first primary key equality comparison is found.
    auto resultPredicateIdx = INVALID_IDX;
    for (auto i = 0u; i < equalityPredicates.size(); ++i) {
        auto predicate = equalityPredicates[i];
        if (isNodePrimaryKey(*predicate->getChild(0), nodeID, tableID)) {
            resultPredicateIdx = i;
            break;
        } else if (isNodePrimaryKey(*predicate->getChild(1), nodeID, tableID)) {
            // Normalize primary key to LHS.
            auto leftChild = predicate->getChild(0);
            auto rightChild = predicate->getChild(1);
            predicate->setChild(1, leftChild);
            predicate->setChild(0, rightChild);
            resultPredicateIdx = i;
            break;
        }
    }
    if (resultPredicateIdx != INVALID_IDX) {
        auto result = equalityPredicates[resultPredicateIdx];
        equalityPredicates.erase(equalityPredicates.begin() + resultPredicateIdx);
        return result;
    }
    return nullptr;
}

PrimaryKeyRangePredicate PredicateSet::popNodePKRangeComparison(const Expression& nodeID,
    table_id_t tableID) {
    PrimaryKeyRangePredicate result;
    auto lowerPredicateIdx = INVALID_IDX;
    auto upperPredicateIdx = INVALID_IDX;
    for (auto i = 0u; i < nonEqualityPredicates.size(); ++i) {
        auto predicate = nonEqualityPredicates[i];
        if (!ExpressionTypeUtil::isComparison(predicate->expressionType) ||
            predicate->expressionType == ExpressionType::NOT_EQUALS) {
            continue;
        }
        auto comparisonType = predicate->expressionType;
        std::shared_ptr<Expression> bound;
        if (isNodePrimaryKey(*predicate->getChild(0), nodeID, tableID)) {
            bound = predicate->getChild(1);
        } else if (isNodePrimaryKey(*predicate->getChild(1), nodeID, tableID)) {
            bound = predicate->getChild(0);
            comparisonType = ExpressionTypeUtil::reverseComparisonDirection(comparisonType);
        } else {
            continue;
        }
        if (!isConstantExpression(bound)) {
            continue;
        }
        switch (comparisonType) {
        case ExpressionType::GREATER_THAN:
            if (lowerPredicateIdx != INVALID_IDX) {
                return {};
            }
            result.lowerBound = bound;
            result.lowerInclusive = false;
            lowerPredicateIdx = i;
            break;
        case ExpressionType::GREATER_THAN_EQUALS:
            if (lowerPredicateIdx != INVALID_IDX) {
                return {};
            }
            result.lowerBound = bound;
            result.lowerInclusive = true;
            lowerPredicateIdx = i;
            break;
        case ExpressionType::LESS_THAN:
            if (upperPredicateIdx != INVALID_IDX) {
                return {};
            }
            result.upperBound = bound;
            result.upperInclusive = false;
            upperPredicateIdx = i;
            break;
        case ExpressionType::LESS_THAN_EQUALS:
            if (upperPredicateIdx != INVALID_IDX) {
                return {};
            }
            result.upperBound = bound;
            result.upperInclusive = true;
            upperPredicateIdx = i;
            break;
        default:
            break;
        }
    }
    std::array<idx_t, 2> predicateIndices{lowerPredicateIdx, upperPredicateIdx};
    std::sort(predicateIndices.begin(), predicateIndices.end(), std::greater<>());
    for (auto predicateIdx : predicateIndices) {
        if (predicateIdx != INVALID_IDX) {
            nonEqualityPredicates.erase(nonEqualityPredicates.begin() + predicateIdx);
        }
    }
    return result;
}

expression_vector PredicateSet::getAllPredicates() {
    expression_vector result;
    result.insert(result.end(), equalityPredicates.begin(), equalityPredicates.end());
    result.insert(result.end(), nonEqualityPredicates.begin(), nonEqualityPredicates.end());
    return result;
}

} // namespace optimizer
} // namespace lbug
