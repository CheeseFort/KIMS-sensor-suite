#ifndef SYNC_CAPTURE_SENSOR_RECOVERY_HPP_
#define SYNC_CAPTURE_SENSOR_RECOVERY_HPP_

#include <atomic>
#include <chrono>
#include <thread>

namespace sensor_recovery {
inline constexpr auto kFrameTimeout = std::chrono::seconds(5);
inline constexpr auto kRetryDelay = std::chrono::seconds(5);
inline constexpr auto kPollInterval = std::chrono::milliseconds(100);

// Each acquisition worker consumes its own reset at the start of a new attempt.
inline std::atomic<bool> reset_rgb{false};
inline std::atomic<bool> reset_ir{false};
inline std::atomic<bool> reset_radar{false};

inline void WaitForRetry(const std::atomic<bool>& running,
                         const std::atomic<bool>& reset) {
  const auto deadline = std::chrono::steady_clock::now() + kRetryDelay;
  while (running && !reset && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(kPollInterval);
  }
}
}  // namespace sensor_recovery
#endif  // SYNC_CAPTURE_SENSOR_RECOVERY_HPP_
