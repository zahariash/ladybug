#pragma once

#include <cstdint>

#include "common/api.h"

namespace lbug {
namespace common {

class LogicalType;

class LBUG_API RowOverflowWriter {
public:
    virtual ~RowOverflowWriter() = default;
    virtual void write(const uint8_t* data, uint64_t numBytes) = 0;
};

class LBUG_API RowOverflowReader {
public:
    virtual ~RowOverflowReader() = default;
    // Returns a copy of the next bytes that stays valid as long as the row.
    virtual uint8_t* read(uint64_t numBytes) = 0;
};

// Values in the row layout (see ValueVector::copyToRowData) can point to memory outside of the row,
// their overflow. This moves the overflow of single values, none of which may be null, out of and
// back into memory.
struct LBUG_API RowOverflow {
    static bool isSupported(const LogicalType& type);
    static bool mayHaveOverflow(const LogicalType& type);

    static void write(const LogicalType& type, const uint8_t* value, RowOverflowWriter& writer);
    // Reads what write has written, and updates the pointers in the value.
    static void read(const LogicalType& type, uint8_t* value, RowOverflowReader& reader);
};

} // namespace common
} // namespace lbug
