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

// Bytes that are appended to a spill file through a buffer and read back in the same order.
class SpilledStream {
public:
    SpilledStream();
    SpilledStream(SpilledStream&& other) noexcept;
    ~SpilledStream();

    void append(SpillFile& file, uint64_t bufferSize, const uint8_t* data, uint64_t numBytes);
    // Writes and frees the buffer.
    void flush(SpillFile& file);

    uint64_t getNumBytes() const { return numBytes; }
    uint64_t getNumRuns() const { return runs.size(); }
    // Moves the runs from the given one on to the front.
    void moveRunsToFront(uint64_t firstRun);

    class Reader {
    public:
        Reader(const SpillFile& file, const SpilledStream& stream) : file{file}, stream{stream} {}

        // Returns the number of bytes read, which is less than asked for only at the end.
        uint64_t read(uint8_t* output, uint64_t maxNumBytes);

    private:
        const SpillFile& file;
        const SpilledStream& stream;
        uint64_t nextRun = 0;
        uint64_t posInRun = 0;
    };

private:
    struct Run {
        uint64_t fileOffset;
        uint64_t numBytes;
    };

    void writeBuffer(SpillFile& file);

    std::unique_ptr<storage::MemoryBuffer> buffer;
    uint64_t numBytesInBuffer = 0;
    std::vector<Run> runs;
    uint64_t numBytes = 0;
};

} // namespace processor
} // namespace lbug
