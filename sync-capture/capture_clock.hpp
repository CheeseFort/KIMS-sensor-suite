#ifndef SYNC_CAPTURE_CAPTURE_CLOCK_HPP_
#define SYNC_CAPTURE_CAPTURE_CLOCK_HPP_

#include <cstdint>

// Raw Linux sensor clock and the application clock used for playback.
std::int64_t MonotonicNs();
std::int64_t nowNs();
void SetPlaybackTime(std::int64_t timestamp_ns);

#endif  // SYNC_CAPTURE_CAPTURE_CLOCK_HPP_
