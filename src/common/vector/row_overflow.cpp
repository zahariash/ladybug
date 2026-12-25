#include "common/vector/row_overflow.h"

#include <algorithm>
#include <cstring>

#include "common/assert.h"
#include "common/null_buffer.h"
#include "common/type_utils.h"
#include "common/types/list_t.h"
#include "common/types/string_t.h"
#include "common/types/types.h"

namespace lbug {
namespace common {

static const LogicalType& getElementType(const LogicalType& type) {
    return type.getPhysicalType() == PhysicalTypeID::ARRAY ? ArrayType::getChildType(type) :
                                                             ListType::getChildType(type);
}

bool RowOverflow::isSupported(const LogicalType& type) {
    switch (type.getPhysicalType()) {
    case PhysicalTypeID::BOOL:
    case PhysicalTypeID::INT8:
    case PhysicalTypeID::INT16:
    case PhysicalTypeID::INT32:
    case PhysicalTypeID::INT64:
    case PhysicalTypeID::INT128:
    case PhysicalTypeID::UINT8:
    case PhysicalTypeID::UINT16:
    case PhysicalTypeID::UINT32:
    case PhysicalTypeID::UINT64:
    case PhysicalTypeID::UINT128:
    case PhysicalTypeID::DOUBLE:
    case PhysicalTypeID::FLOAT:
    case PhysicalTypeID::INTERVAL:
    case PhysicalTypeID::INTERNAL_ID:
    case PhysicalTypeID::STRING:
    case PhysicalTypeID::JSON:
        return true;
    case PhysicalTypeID::LIST:
    case PhysicalTypeID::ARRAY:
        return isSupported(getElementType(type));
    case PhysicalTypeID::STRUCT:
        return std::ranges::all_of(StructType::getFieldTypes(type),
            [](const auto* fieldType) { return isSupported(*fieldType); });
    case PhysicalTypeID::ANY:
    case PhysicalTypeID::ALP_EXCEPTION_FLOAT:
    case PhysicalTypeID::ALP_EXCEPTION_DOUBLE:
    case PhysicalTypeID::POINTER:
        return false;
    }
    UNREACHABLE_CODE;
}

bool RowOverflow::mayHaveOverflow(const LogicalType& type) {
    switch (type.getPhysicalType()) {
    case PhysicalTypeID::STRING:
    case PhysicalTypeID::JSON:
    case PhysicalTypeID::LIST:
    case PhysicalTypeID::ARRAY:
        return true;
    case PhysicalTypeID::STRUCT:
        return std::ranges::any_of(StructType::getFieldTypes(type),
            [](const auto* fieldType) { return mayHaveOverflow(*fieldType); });
    default:
        return false;
    }
}

// Calls func(type, value) for the elements that can have overflow and are not null.
template<typename BYTE, typename FUNC>
static void forEachElement(const LogicalType& elementType, BYTE* nullBytes, uint64_t numElements,
    FUNC&& func) {
    if (!RowOverflow::mayHaveOverflow(elementType)) {
        return;
    }
    const auto elementSize = LogicalTypeUtils::getRowLayoutSize(elementType);
    auto* element = nullBytes + NullBuffer::getNumBytesForNullValues(numElements);
    for (uint64_t i = 0; i < numElements; i++) {
        if (!NullBuffer::isNull(nullBytes, i)) {
            func(elementType, element);
        }
        element += elementSize;
    }
}

template<typename BYTE, typename FUNC>
static void forEachField(const LogicalType& structType, BYTE* nullBytes, FUNC&& func) {
    const auto fieldTypes = StructType::getFieldTypes(structType);
    auto* field = nullBytes + NullBuffer::getNumBytesForNullValues(fieldTypes.size());
    for (uint64_t i = 0; i < fieldTypes.size(); i++) {
        if (!NullBuffer::isNull(nullBytes, i)) {
            func(*fieldTypes[i], field);
        }
        field += LogicalTypeUtils::getRowLayoutSize(*fieldTypes[i]);
    }
}

static uint64_t getListOverflowSize(const LogicalType& elementType, uint64_t numElements) {
    return NullBuffer::getNumBytesForNullValues(numElements) +
           numElements * LogicalTypeUtils::getRowLayoutSize(elementType);
}

void RowOverflow::write(const LogicalType& type, const uint8_t* value, RowOverflowWriter& writer) {
    const auto writeNested = [&](const LogicalType& nestedType, const uint8_t* nestedValue) {
        write(nestedType, nestedValue, writer);
    };
    switch (type.getPhysicalType()) {
    case PhysicalTypeID::STRING:
    case PhysicalTypeID::JSON: {
        string_t str;
        memcpy(&str, value, sizeof(str));
        if (!string_t::isShortString(str.len)) {
            writer.write(str.getData(), str.len);
        }
    } break;
    case PhysicalTypeID::LIST:
    case PhysicalTypeID::ARRAY: {
        const auto& elementType = getElementType(type);
        list_t list;
        memcpy(&list, value, sizeof(list));
        const auto* overflow = reinterpret_cast<const uint8_t*>(list.overflowPtr);
        writer.write(overflow, getListOverflowSize(elementType, list.size));
        forEachElement(elementType, overflow, list.size, writeNested);
    } break;
    case PhysicalTypeID::STRUCT: {
        forEachField(type, value, writeNested);
    } break;
    default:
        break;
    }
}

void RowOverflow::read(const LogicalType& type, uint8_t* value, RowOverflowReader& reader) {
    const auto readNested = [&](const LogicalType& nestedType, uint8_t* nestedValue) {
        read(nestedType, nestedValue, reader);
    };
    switch (type.getPhysicalType()) {
    case PhysicalTypeID::STRING:
    case PhysicalTypeID::JSON: {
        string_t str;
        memcpy(&str, value, sizeof(str));
        if (!string_t::isShortString(str.len)) {
            str.overflowPtr = reinterpret_cast<uint64_t>(reader.read(str.len));
            memcpy(value, &str, sizeof(str));
        }
    } break;
    case PhysicalTypeID::LIST:
    case PhysicalTypeID::ARRAY: {
        const auto& elementType = getElementType(type);
        list_t list;
        memcpy(&list, value, sizeof(list));
        auto* overflow = reader.read(getListOverflowSize(elementType, list.size));
        list.overflowPtr = reinterpret_cast<uint64_t>(overflow);
        memcpy(value, &list, sizeof(list));
        forEachElement(elementType, overflow, list.size, readNested);
    } break;
    case PhysicalTypeID::STRUCT: {
        forEachField(type, value, readNested);
    } break;
    default:
        break;
    }
}

} // namespace common
} // namespace lbug
