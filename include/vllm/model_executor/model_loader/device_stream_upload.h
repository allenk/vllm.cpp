// vllm.cpp original (checkpoint file -> device streaming upload).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "vllm/model_executor/model_loader/read_only_file_mapping.h"
#include "vt/backend.h"

namespace vllm {

// One range of a checkpoint file and the device address its bytes go to.
struct DeviceStreamPiece {
  std::shared_ptr<const detail::ReadOnlyFileMapping> file;
  uint64_t offset = 0;  // byte offset within the file
  size_t bytes = 0;
  void* dst = nullptr;  // device destination, `bytes` long
};

struct DeviceStreamOptions {
  int threads = 8;                    // concurrent file readers
  size_t chunk_bytes = 8u << 20;      // one read, and one staging buffer
  int staging_buffers = 16;           // page-locked buffers in flight
  // Ranges of one file closer than this are read as one span, gap included.
  // Safetensors puts a block scale (a few hundred bytes) between two expert
  // weights, and one read over the gap is cheaper than two reads around it.
  size_t max_gap_bytes = 64u << 10;
};

// Process environment overrides of the defaults above:
// VT_LOAD_STREAM_THREADS, VT_LOAD_STREAM_CHUNK_MIB, VT_LOAD_STREAM_BUFFERS.
DeviceStreamOptions DeviceStreamOptionsFromEnv();

struct DeviceStreamStats {
  uint64_t piece_bytes = 0;  // bytes that reached a destination
  uint64_t read_bytes = 0;   // bytes read from the files, gaps included
  size_t reads = 0;
  double seconds = 0.0;
};

// Copies every piece's file bytes to its device destination and returns once
// they are all there (the queue is synchronized before returning).
//
// The file bytes never become a host copy of the weight: worker threads read
// them with positional reads (ReadOnlyFileMapping::Reader) into a small pool of
// page-locked staging buffers, and the calling thread, the only one that
// touches the queue, issues the host-to-device copies and recycles a buffer
// once its copy event has completed. Host memory in use is the staging pool,
// `staging_buffers * chunk_bytes`, whatever the total.
//
// On a backend without page-locked memory or events (CPU) AllocPinned is an
// ordinary allocation, Copy is a memcpy and an event is complete at once, so
// the same code is a plain multi-threaded read.
//
// Pieces may come in any order and may share a file; each piece's bytes are
// copied exactly once. Throws if a read fails; destinations may then be
// partly written.
DeviceStreamStats StreamFileRangesToDevice(vt::Backend& backend, vt::Queue& queue,
                                           std::vector<DeviceStreamPiece> pieces,
                                           const DeviceStreamOptions& options);

}  // namespace vllm
