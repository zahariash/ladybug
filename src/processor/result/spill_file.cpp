#include "processor/result/spill_file.h"

#include <algorithm>
#include <cstring>
#include <random>

#include "common/exception/exception.h"
#include "common/file_system/virtual_file_system.h"
#include "storage/buffer_manager/buffer_manager.h"
#include "storage/buffer_manager/memory_manager.h"
#include "storage/storage_utils.h"
#include <format>

using namespace lbug::common;
using namespace lbug::storage;

namespace lbug {
namespace processor {

std::unique_ptr<SpillFile> SpillFile::tryCreate(MemoryManager& memoryManager,
    VirtualFileSystem& vfs, const std::string& databasePath) {
    // Several processes can have the database open for reading.
    const auto path =
        std::format("{}.{}", StorageUtils::getTmpFilePath(databasePath), std::random_device{}());
    std::unique_ptr<FileInfo> file;
    try {
        file = vfs.openFile(path, FileOpenFlags(FileFlags::READ_ONLY | FileFlags::WRITE |
                                                FileFlags::CREATE_AND_TRUNCATE_IF_EXISTS));
#ifndef _WIN32
        // An unlinked file disappears with the process, also after a crash.
        vfs.removeFileIfExists(path);
#endif
    } catch (const Exception&) {
        return nullptr;
    }
    return std::unique_ptr<SpillFile>(new SpillFile(memoryManager, vfs, std::move(file)));
}

SpillFile::SpillFile(MemoryManager& memoryManager, VirtualFileSystem& vfs,
    std::unique_ptr<FileInfo> file)
    : memoryManager{memoryManager}, vfs{vfs}, file{std::move(file)} {}

SpillFile::~SpillFile() {
    close();
}

void SpillFile::close() {
    if (!file) {
        return;
    }
#ifdef _WIN32
    const auto path = file->path;
    file.reset();
    try {
        vfs.removeFileIfExists(path);
    } catch (const Exception&) {} // NOLINT(bugprone-empty-catch): Nothing else can be done.
#else
    file.reset();
#endif
    memoryManager.getBufferManager()->getSpillSpace().release(fileSize);
}

uint64_t SpillFile::write(const uint8_t* data, uint64_t numBytes) {
    memoryManager.getBufferManager()->getSpillSpace().reserve(numBytes, file->path);
    const auto fileOffset = fileSize.fetch_add(numBytes);
    file->writeFile(data, numBytes, fileOffset);
    return fileOffset;
}

void SpillFile::read(uint8_t* output, uint64_t numBytes, uint64_t fileOffset) const {
    file->readFromFile(output, numBytes, fileOffset);
}

SpilledStream::SpilledStream() = default;
SpilledStream::SpilledStream(SpilledStream&& other) noexcept = default;
SpilledStream::~SpilledStream() = default;

void SpilledStream::append(SpillFile& file, uint64_t bufferSize, const uint8_t* data,
    uint64_t numBytesToAppend) {
    numBytes += numBytesToAppend;
    while (numBytesToAppend > 0) {
        if (!buffer) {
            buffer = file.getMemoryManager().allocateBuffer(false, bufferSize);
        }
        const auto numBytesToCopy = std::min(numBytesToAppend, bufferSize - numBytesInBuffer);
        memcpy(buffer->getData() + numBytesInBuffer, data, numBytesToCopy);
        numBytesInBuffer += numBytesToCopy;
        data += numBytesToCopy;
        numBytesToAppend -= numBytesToCopy;
        if (numBytesInBuffer == bufferSize) {
            writeBuffer(file);
        }
    }
}

void SpilledStream::writeBuffer(SpillFile& file) {
    runs.push_back({file.write(buffer->getData(), numBytesInBuffer), numBytesInBuffer});
    numBytesInBuffer = 0;
}

void SpilledStream::flush(SpillFile& file) {
    if (numBytesInBuffer > 0) {
        writeBuffer(file);
    }
    buffer.reset();
}

void SpilledStream::moveRunsToFront(uint64_t firstRun) {
    std::rotate(runs.begin(), runs.begin() + static_cast<int64_t>(firstRun), runs.end());
}

uint64_t SpilledStream::Reader::read(uint8_t* output, uint64_t maxNumBytes) {
    uint64_t numBytesRead = 0;
    while (numBytesRead < maxNumBytes && nextRun < stream.runs.size()) {
        const auto& run = stream.runs[nextRun];
        const auto numBytesToRead = std::min(maxNumBytes - numBytesRead, run.numBytes - posInRun);
        file.read(output + numBytesRead, numBytesToRead, run.fileOffset + posInRun);
        numBytesRead += numBytesToRead;
        posInRun += numBytesToRead;
        if (posInRun == run.numBytes) {
            nextRun++;
            posInRun = 0;
        }
    }
    return numBytesRead;
}

} // namespace processor
} // namespace lbug
