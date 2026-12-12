// vllm.cpp original (portable read-only model-file mapping).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

namespace vllm::detail {

// One immutable, whole-file mapping. The platform handles and mapped view are
// released together when the last shared owner dies, which lets model tensors
// safely borrow data() without retaining their reader object.
class ReadOnlyFileMapping final {
 public:
  static std::shared_ptr<ReadOnlyFileMapping> Open(
      const std::filesystem::path& path);

  ReadOnlyFileMapping(const ReadOnlyFileMapping&) = delete;
  ReadOnlyFileMapping& operator=(const ReadOnlyFileMapping&) = delete;
  ~ReadOnlyFileMapping() noexcept;

  const uint8_t* data() const noexcept { return data_; }
  size_t size() const noexcept { return size_; }

#if !defined(_WIN32)
  // The descriptor the mapping was made from, for a caller that wants to READ
  // the file rather than fault it in through the mapping. Streaming an expert
  // slice is such a caller: a pread lands the bytes in one syscall, where a
  // memcpy from the mapping traps every 4 KiB page on the way. Negative when
  // the mapping is not backed by a descriptor.
  int fd() const noexcept { return fd_; }
#endif

  // Positional reads of the mapped file through the file itself rather than the
  // mapping, for a caller that moves gigabytes and would otherwise fault every
  // 4 KiB page in one at a time.
  //
  // One Reader per thread. Windows serializes synchronous I/O on a single file
  // object, so each Reader re-opens the file (ReOpenFile) and owns that handle;
  // several Readers on one mapping then read concurrently, which is what keeps
  // a slow disk's queue full. On POSIX pread on the shared descriptor is
  // already positional and thread-safe, so a Reader only borrows it. The
  // mapping must outlive its Readers.
  //
  // Measured on the 35B FP8 checkpoint (one 0.79 GiB shard per layer, NVMe in
  // a USB4 enclosure, Windows): memcpy from the mapping in 1 MiB pieces reads
  // 1.0 GiB/s from disk and 2.4 GiB/s from the file cache; eight Readers with
  // 8 MiB reads reach the disk's 2.8 GiB/s and 9.3 GiB/s from the cache.
  class Reader {
   public:
    Reader(Reader&& other) noexcept;
    Reader& operator=(Reader&&) = delete;
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    ~Reader() noexcept;

    // Reads exactly `bytes` bytes at `offset` into `dst`. Throws
    // std::runtime_error on an I/O error or when the range runs past the end
    // of the file.
    void ReadAt(uint64_t offset, void* dst, size_t bytes) const;

   private:
    friend class ReadOnlyFileMapping;
    Reader() = default;
    size_t file_size_ = 0;
#if defined(_WIN32)
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
  };

  Reader OpenReader() const;

 private:
  ReadOnlyFileMapping() = default;

  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
#if defined(_WIN32)
  void* file_handle_ = nullptr;
  void* mapping_handle_ = nullptr;
#else
  int fd_ = -1;
#endif
};

}  // namespace vllm::detail
