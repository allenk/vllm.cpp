// vllm.cpp original (checkpoint file -> device streaming upload).
#include "vllm/model_executor/model_loader/device_stream_upload.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace vllm {
namespace {

long EnvLong(const char* name, long fallback) {
  const char* e = std::getenv(name);
  if (e == nullptr || *e == '\0') return fallback;
  char* end = nullptr;
  const long v = std::strtol(e, &end, 10);
  return (end != e && v > 0) ? v : fallback;
}

// Part of one piece, after splitting pieces to at most a chunk each.
struct Part {
  uint64_t offset = 0;
  size_t bytes = 0;
  void* dst = nullptr;
};

// One read: a span of one file and the parts it carries.
struct Span {
  const detail::ReadOnlyFileMapping* file = nullptr;
  uint64_t lo = 0;
  uint64_t hi = 0;
  std::vector<Part> parts;
};

std::vector<Span> PlanSpans(std::vector<DeviceStreamPiece>& pieces,
                            const DeviceStreamOptions& opt) {
  std::sort(pieces.begin(), pieces.end(),
            [](const DeviceStreamPiece& a, const DeviceStreamPiece& b) {
              if (a.file.get() != b.file.get())
                return std::less<const void*>()(a.file.get(), b.file.get());
              return a.offset < b.offset;
            });
  std::vector<Span> spans;
  for (const DeviceStreamPiece& p : pieces) {
    if (p.bytes == 0) continue;
    if (p.file == nullptr || p.dst == nullptr)
      throw std::runtime_error("device stream: a piece has no file or no destination");
    for (size_t done = 0; done < p.bytes;) {
      const size_t n = std::min(opt.chunk_bytes, p.bytes - done);
      const Part part{p.offset + done, n, static_cast<uint8_t*>(p.dst) + done};
      Span* s = spans.empty() ? nullptr : &spans.back();
      const bool joins = s != nullptr && s->file == p.file.get() &&
                         part.offset >= s->hi &&
                         part.offset - s->hi <= opt.max_gap_bytes &&
                         part.offset + n - s->lo <= opt.chunk_bytes;
      if (joins) {
        s->hi = part.offset + n;
        s->parts.push_back(part);
      } else {
        spans.push_back(Span{p.file.get(), part.offset, part.offset + n, {part}});
      }
      done += n;
    }
  }
  return spans;
}

}  // namespace

DeviceStreamOptions DeviceStreamOptionsFromEnv() {
  DeviceStreamOptions o;
  o.threads = static_cast<int>(EnvLong("VT_LOAD_STREAM_THREADS", o.threads));
  o.chunk_bytes = static_cast<size_t>(EnvLong("VT_LOAD_STREAM_CHUNK_MIB",
                                              static_cast<long>(o.chunk_bytes >> 20)))
                  << 20;
  o.staging_buffers =
      static_cast<int>(EnvLong("VT_LOAD_STREAM_BUFFERS", o.staging_buffers));
  return o;
}

DeviceStreamStats StreamFileRangesToDevice(vt::Backend& b, vt::Queue& q,
                                           std::vector<DeviceStreamPiece> pieces,
                                           const DeviceStreamOptions& options) {
  const auto t0 = std::chrono::steady_clock::now();
  DeviceStreamOptions opt = options;
  opt.threads = std::max(1, opt.threads);
  opt.chunk_bytes = std::max<size_t>(opt.chunk_bytes, 1u << 20);
  // Every reader needs a buffer to fill while the queue drains the others.
  opt.staging_buffers = std::max(opt.staging_buffers, opt.threads + 1);

  DeviceStreamStats st;
  for (const DeviceStreamPiece& p : pieces) st.piece_bytes += p.bytes;
  // `pieces` (owned here) keeps every file alive while the spans' raw
  // pointers are in use.
  const std::vector<Span> spans = PlanSpans(pieces, opt);
  st.reads = spans.size();
  for (const Span& s : spans) st.read_bytes += s.hi - s.lo;
  if (spans.empty()) return st;

  const int nbuf = static_cast<int>(
      std::min<size_t>(static_cast<size_t>(opt.staging_buffers), spans.size()));
  const int nthreads = std::min(opt.threads, nbuf - 1 > 0 ? nbuf - 1 : 1);
  std::vector<uint8_t*> staging(static_cast<size_t>(nbuf), nullptr);
  std::vector<vt::Event> events(static_cast<size_t>(nbuf));

  std::mutex mu;
  std::condition_variable cv_free, cv_ready;
  std::vector<int> free_bufs;
  std::deque<std::pair<size_t, int>> ready;  // (span index, buffer)
  std::atomic<size_t> next{0};
  bool abort = false;
  std::exception_ptr error;
  std::vector<std::thread> workers;

  auto cleanup = [&] {
    {
      std::lock_guard<std::mutex> lk(mu);
      abort = true;
    }
    cv_free.notify_all();
    cv_ready.notify_all();
    for (std::thread& t : workers)
      if (t.joinable()) t.join();
    // Nothing may still be reading a staging buffer when it is freed.
    b.Synchronize(q);
    for (size_t i = 0; i < staging.size(); ++i) {
      if (events[i].handle != nullptr) b.DestroyEvent(events[i]);
      if (staging[i] != nullptr) b.FreePinned(staging[i]);
    }
  };

  try {
    for (int i = 0; i < nbuf; ++i) {
      staging[static_cast<size_t>(i)] = static_cast<uint8_t*>(b.AllocPinned(opt.chunk_bytes));
      events[static_cast<size_t>(i)] = b.CreateEvent(/*blocking=*/true);
      free_bufs.push_back(i);
    }
    for (int t = 0; t < nthreads; ++t) {
      workers.emplace_back([&] {
        std::map<const detail::ReadOnlyFileMapping*, detail::ReadOnlyFileMapping::Reader> readers;
        try {
          for (;;) {
            const size_t i = next.fetch_add(1);
            if (i >= spans.size()) return;
            int buf = -1;
            {
              std::unique_lock<std::mutex> lk(mu);
              cv_free.wait(lk, [&] { return abort || !free_bufs.empty(); });
              if (abort) return;
              buf = free_bufs.back();
              free_bufs.pop_back();
            }
            const Span& s = spans[i];
            auto it = readers.find(s.file);
            if (it == readers.end())
              it = readers.emplace(s.file, s.file->OpenReader()).first;
            it->second.ReadAt(s.lo, staging[static_cast<size_t>(buf)],
                              static_cast<size_t>(s.hi - s.lo));
            {
              std::lock_guard<std::mutex> lk(mu);
              ready.emplace_back(i, buf);
            }
            cv_ready.notify_one();
          }
        } catch (...) {
          {
            std::lock_guard<std::mutex> lk(mu);
            if (!error) error = std::current_exception();
            abort = true;
          }
          cv_free.notify_all();
          cv_ready.notify_all();
        }
      });
    }

    // The calling thread owns the queue: copy each filled buffer out, and hand
    // a buffer back to the readers once the copy that reads it has completed.
    std::deque<int> in_flight;
    auto recycle = [&](int buf) {
      {
        std::lock_guard<std::mutex> lk(mu);
        free_bufs.push_back(buf);
      }
      cv_free.notify_one();
    };
    for (size_t done = 0; done < spans.size(); ++done) {
      std::pair<size_t, int> r{0, -1};
      for (;;) {
        {
          std::unique_lock<std::mutex> lk(mu);
          if (abort) break;
          if (!ready.empty()) {
            r = ready.front();
            ready.pop_front();
            break;
          }
          if (in_flight.empty()) {
            cv_ready.wait(lk, [&] { return abort || !ready.empty(); });
            continue;
          }
        }
        // Nothing to copy yet: free the oldest buffer so a reader is not
        // left waiting for one.
        const int oldest = in_flight.front();
        in_flight.pop_front();
        b.SynchronizeEvent(events[static_cast<size_t>(oldest)]);
        recycle(oldest);
      }
      if (r.second < 0) break;  // aborted
      const Span& s = spans[r.first];
      const uint8_t* src = staging[static_cast<size_t>(r.second)];
      for (const Part& part : s.parts)
        b.Copy(q, part.dst, src + (part.offset - s.lo), part.bytes);
      b.RecordEvent(events[static_cast<size_t>(r.second)], q);
      in_flight.push_back(r.second);
      while (!in_flight.empty() &&
             b.QueryEvent(events[static_cast<size_t>(in_flight.front())])) {
        recycle(in_flight.front());
        in_flight.pop_front();
      }
    }
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
  if (error) std::rethrow_exception(error);
  st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return st;
}

}  // namespace vllm
