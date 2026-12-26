#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lbug {
namespace common {
struct FileInfo;
class VirtualFileSystem;
} // namespace common
namespace storage {
class MemoryBuffer;
class MemoryManager;
} // namespace storage
namespace processor {

// A temporary file for data that outgrows the buffer pool. Several threads can write and read.
class SpillFile {
public:
    // Returns nullptr if the file cannot be created.
    static std::unique_ptr<SpillFile> tryCreate(storage::MemoryManager& memoryManager,
        common::VirtualFileSystem& vfs, const std::string& databasePath);
    ~SpillFile();

    // Returns the offset in the file.
    uint64_t write(const uint8_t* data, uint64_t numBytes);
    void read(uint8_t* output, uint64_t numBytes, uint64_t fileOffset) const;

    // Frees the disk space. Nothing can be read afterwards.
    void close();

    storage::MemoryManager& getMemoryManager() const { return memoryManager; }

private:
    SpillFile(storage::MemoryManager& memoryManager, common::VirtualFileSystem& vfs,
        std::unique_ptr<common::FileInfo> file);

    storage::MemoryManager& memoryManager;
    common::VirtualFileSystem& vfs;
    std::unique_ptr<common::FileInfo> file;
    std::atomic<uint64_t> fileSize = 0;
};

// Bytes that are appended to a spill file in compressed blocks and read back in the same order.
class SpilledStream {
    struct Block {
        uint64_t fileOffset;
        uint64_t numBytes;
        // The same as numBytes if the block is not compressed.
        uint64_t numBytesInFile;
    };

public:
    SpilledStream();
    SpilledStream(SpilledStream&& other) noexcept;
    ~SpilledStream();

    void append(SpillFile& file, uint64_t blockSize, const uint8_t* data, uint64_t numBytes);
    // Writes and frees the block that is not full yet.
    void flush(SpillFile& file);
    // Frees it without writing.
    void discardBuffer();

    uint64_t getNumBytes() const { return numBytes; }
    uint64_t getMaxBlockSize() const { return maxBlockSize; }
    uint64_t getNumBlocks() const { return blocks.size(); }
    // Moves the blocks from the given one on to the front.
    void moveBlocksToFront(uint64_t firstBlock);

    class Reader {
    public:
        Reader(const SpillFile& file, const SpilledStream& stream) : file{file}, stream{stream} {}

        // Reads as many blocks as fit, and returns their size. The largest one has to fit.
        uint64_t read(uint8_t* output, uint64_t maxNumBytes);

    private:
        void readBlock(const Block& block, uint8_t* output) const;

        const SpillFile& file;
        const SpilledStream& stream;
        uint64_t nextBlock = 0;
    };

private:
    void writeBuffer(SpillFile& file);

    std::unique_ptr<storage::MemoryBuffer> buffer;
    uint64_t numBytesInBuffer = 0;
    std::vector<Block> blocks;
    uint64_t numBytes = 0;
    uint64_t maxBlockSize = 0;
};

} // namespace processor
} // namespace lbug
