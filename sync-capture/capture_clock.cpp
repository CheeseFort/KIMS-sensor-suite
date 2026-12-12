#include "capture_clock.hpp"

#include <time.h>

#include <atomic>

namespace {
std::atomic<std::int64_t> playback_offset_ns{0};
}

std::int64_t MonotonicNs() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<std::int64_t>(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}

std::int64_t nowNs() { return MonotonicNs() + playback_offset_ns.load(); }

void SetPlaybackTime(std::int64_t timestamp_ns) {
  playback_offset_ns = timestamp_ns - MonotonicNs();
}
