#pragma once

#include <cstdint>
#include <mutex>
#include <string>

namespace lbug {
namespace storage {

// Limits the disk space that the temporary files of all queries take together, so that a query
// that writes far too much fails instead of filling the disk.
class SpillSpace {
public:
    // The default limit is a part of the disk space that is free before the first file is written.
    static constexpr uint64_t DEFAULT_MAX_SIZE = 0;

    void setMaxSize(uint64_t numBytes);
    uint64_t getMaxSize() const;

    // Has to be called before writing to a file. Throws if that would exceed the limit.
    void reserve(uint64_t numBytes, const std::string& filePath);
    // Has to be called after files with that many bytes have been removed.
    void release(uint64_t numBytes);

private:
    mutable std::mutex mtx;
    uint64_t maxSize = DEFAULT_MAX_SIZE;
    uint64_t maxSizeOfFreeSpace = 0;
    uint64_t usedSize = 0;
};

} // namespace storage
} // namespace lbug
