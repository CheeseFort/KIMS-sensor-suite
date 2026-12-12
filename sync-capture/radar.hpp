#pragma once

// TI IWRL6432BOOST over the XDS110 UART: sends a cfg, then reads frames and
// hands over the point cloud (TLV 301, compressed points).
// TI frame: x right, y straight ahead (boresight), z up, metres.

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <vector>

struct RadarPoint {
  float x = 0, y = 0, z = 0;  // m
  float v = 0;                // radial velocity, m/s
  float snr = 0;
  bool minor = false;  // true = minor motion (breathing), false = major motion
};

struct RadarFrame {
  uint32_t number = 0;
  int64_t tsNs = 0;  // CLOCK_MONOTONIC when the frame arrived
  std::vector<RadarPoint> points;
};

class Radar {
 public:
  using Callback = std::function<void(const RadarFrame&)>;

  Radar() = default;
  ~Radar();
  Radar(const Radar&) = delete;
  Radar& operator=(const Radar&) = delete;

  // Returns the XDS110 command port, or an empty string when absent.
  static std::string findPort();

  // Attempt one bounded handshake and start the frame reader.
  bool start(const std::string& port, const std::string& cfgPath, Callback cb,
             std::string& err, const std::atomic<bool>& keepGoing,
             const std::atomic<bool>* reset = nullptr);
  void stop();

  bool running() const { return running_.load(); }
  uint64_t frames() const { return frames_; }

 private:
  bool readUntil(std::string& got, const char* needle, int timeoutMs);
  bool pingPrompt();
  void writeSlow(const std::string& s);
  void readLoop();
  void parseFrame(const uint8_t* data, size_t len, int64_t tsNs);

  int fd_ = -1;
  std::atomic<bool> running_{false};
  std::thread reader_;
  Callback cb_;
  std::atomic<uint64_t> frames_{0};
};
