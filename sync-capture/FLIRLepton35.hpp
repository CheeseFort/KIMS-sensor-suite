#pragma once

#include <sys/time.h>

#include <atomic>
#include <cstdint>
#include <memory>

struct IRFrameView {
  const uint16_t* pixels = nullptr;

  uint32_t width = 0;
  uint32_t height = 0;

  timeval timestamp;
  uint32_t timestampFlags;
};

class FLIRLepton35 {
 public:
  using FrameCallback = void (*)(const IRFrameView& frame);

  explicit FLIRLepton35(const char* device);
  ~FLIRLepton35();

  FLIRLepton35(const FLIRLepton35&) = delete;
  FLIRLepton35& operator=(const FLIRLepton35&) = delete;

  // Standalone callers may stop run(callback) with requestStop().
  void run(FrameCallback callback);
  static void requestStop() noexcept;

  // Live capture uses its own lifetime flag for each acquisition session.
  void run(FrameCallback callback, const std::atomic<bool>& running,
           const std::atomic<bool>* reset = nullptr);

  std::uint64_t completeFrames() const;
  std::uint64_t badBuffers() const;
  std::uint64_t badSubframes() const;
  std::uint64_t rejectedFrames() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
