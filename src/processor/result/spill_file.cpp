#include "processor/result/spill_file.h"

#include <algorithm>
#include <cstring>
#include <random>

#include "common/exception/runtime.h"
#include "common/file_system/virtual_file_system.h"
#include "main/db_config.h"
#include "storage/buffer_manager/buffer_manager.h"
#include "storage/buffer_manager/memory_manager.h"
#include "storage/storage_utils.h"
#include "zstd.h"
#include <format>

using namespace lbug::common;
using namespace lbug::storage;

namespace lbug {
namespace processor {

std::unique_ptr<SpillFile> SpillFile::tryCreate(MemoryManager& memoryManager,
    VirtualFileSystem& vfs, const std::string& databasePath) {
    if (main::DBConfig::isDBPathInMemory(databasePath)) {
        return nullptr;
    }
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
    } catch (const std::exception&) {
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
    } catch (const std::exception&) {} // NOLINT(bugprone-empty-catch): Nothing else can be done.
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

void SpilledStream::append(SpillFile& file, uint64_t blockSize, const uint8_t* data,
    uint64_t numBytesToAppend) {
    numBytes += numBytesToAppend;
    while (numBytesToAppend > 0) {
        if (!buffer) {
            buffer = file.getMemoryManager().allocateBuffer(false, blockSize);
        }
        const auto numBytesToCopy = std::min(numBytesToAppend, blockSize - numBytesInBuffer);
        memcpy(buffer->getData() + numBytesInBuffer, data, numBytesToCopy);
        numBytesInBuffer += numBytesToCopy;
        data += numBytesToCopy;
        numBytesToAppend -= numBytesToCopy;
        if (numBytesInBuffer == blockSize) {
            writeBuffer(file);
        }
    }
}

static constexpr int COMPRESSION_LEVEL = 1;

void SpilledStream::writeBuffer(SpillFile& file) {
    // A block that hardly gets smaller is not worth decompressing.
    const auto maxCompressedSize = numBytesInBuffer - numBytesInBuffer / 8;
    const auto compressed = file.getMemoryManager().allocateBuffer(false, maxCompressedSize);
    const auto compressedSize = ZSTD_compress(compressed->getData(), maxCompressedSize,
        buffer->getData(), numBytesInBuffer, COMPRESSION_LEVEL);
    if (ZSTD_isError(compressedSize)) {
        blocks.push_back(
            {file.write(buffer->getData(), numBytesInBuffer), numBytesInBuffer, numBytesInBuffer});
    } else {
        blocks.push_back(
            {file.write(compressed->getData(), compressedSize), numBytesInBuffer, compressedSize});
    }
    maxBlockSize = std::max(maxBlockSize, numBytesInBuffer);
    numBytesInBuffer = 0;
}

void SpilledStream::flush(SpillFile& file) {
    if (numBytesInBuffer > 0) {
        writeBuffer(file);
    }
    buffer.reset();
}

void SpilledStream::discardBuffer() {
    buffer.reset();
    numBytesInBuffer = 0;
}

void SpilledStream::moveBlocksToFront(uint64_t firstBlock) {
    std::rotate(blocks.begin(), blocks.begin() + static_cast<int64_t>(firstBlock), blocks.end());
}

uint64_t SpilledStream::Reader::read(uint8_t* output, uint64_t maxNumBytes) {
    uint64_t numBytesRead = 0;
    for (; nextBlock < stream.blocks.size(); nextBlock++) {
        const auto& block = stream.blocks[nextBlock];
        if (block.numBytes > maxNumBytes - numBytesRead) {
            break;
        }
        readBlock(block, output + numBytesRead);
        numBytesRead += block.numBytes;
    }
    return numBytesRead;
}

void SpilledStream::Reader::readBlock(const Block& block, uint8_t* output) const {
    if (block.numBytesInFile == block.numBytes) {
        file.read(output, block.numBytes, block.fileOffset);
        return;
    }
    const auto compressed = file.getMemoryManager().allocateBuffer(false, block.numBytesInFile);
    file.read(compressed->getData(), block.numBytesInFile, block.fileOffset);
    const auto numBytes =
        ZSTD_decompress(output, block.numBytes, compressed->getData(), block.numBytesInFile);
    if (ZSTD_isError(numBytes) || numBytes != block.numBytes) {
        throw RuntimeException("Cannot decompress a temporary file.");
    }
}

} // namespace processor
} // namespace lbug
