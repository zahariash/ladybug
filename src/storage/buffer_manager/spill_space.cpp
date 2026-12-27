#include "storage/buffer_manager/spill_space.h"

#include <filesystem>

#include "common/exception/runtime.h"
#include <format>

using namespace lbug::common;

namespace lbug {
namespace storage {

static constexpr uint64_t MAX_PERCENTAGE_OF_FREE_SPACE = 90;

static uint64_t getMaxSizeOfFreeSpace(const std::string& filePath) {
    std::error_code error;
    const auto folder = std::filesystem::absolute(filePath, error).parent_path();
    const auto space = std::filesystem::space(folder, error);
    return error ? UINT64_MAX : space.available / 100 * MAX_PERCENTAGE_OF_FREE_SPACE;
}

void SpillSpace::setMaxSize(uint64_t numBytes) {
    std::lock_guard lock{mtx};
    maxSize = numBytes;
}

uint64_t SpillSpace::getMaxSize() const {
    std::lock_guard lock{mtx};
    return maxSize;
}

void SpillSpace::reserve(uint64_t numBytes, const std::string& filePath) {
    std::lock_guard lock{mtx};
    if (usedSize == 0) {
        maxSizeOfFreeSpace = getMaxSizeOfFreeSpace(filePath);
    }
    const auto isDefault = maxSize == DEFAULT_MAX_SIZE;
    const auto limit = isDefault ? maxSizeOfFreeSpace : maxSize;
    if (usedSize + numBytes > limit) {
        throw RuntimeException(std::format(
            "The temporary files of all queries would take more than {} bytes{}. Use CALL "
            "max_spill_size=<number of bytes> to change this limit.",
            limit,
            isDefault ? std::format(", {}% of the free disk space", MAX_PERCENTAGE_OF_FREE_SPACE) :
                        ""));
    }
    usedSize += numBytes;
}

void SpillSpace::release(uint64_t numBytes) {
    std::lock_guard lock{mtx};
    usedSize -= numBytes;
}

} // namespace storage
} // namespace lbug
