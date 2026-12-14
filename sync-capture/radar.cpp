// radar.cpp - talks to the radar board (IWRL6432BOOST) over its USB serial
// port.
//
// 1. Sends the cfg file line by line at 115200 baud, one character at a time
//    (the board drops characters that arrive too fast).
// 2. Switches to the fast speed when the cfg's baudRate line is sent.
// 3. Reads the frames the radar sends back and picks out the points: moving
//    points first, then the "minor" (breathing) points.

#include "radar.hpp"

#include "capture_clock.hpp"
#include "sensor_recovery.hpp"

// termios2 / BOTHER are needed for 1,250,000 baud (no Bxxx constant exists).
// <sys/ioctl.h> and <termios.h> clash with these headers, so this file
// declares ioctl itself and must not include either of them.
#include <asm/ioctls.h>
#include <asm/termbits.h>
#include <fcntl.h>
#include <glob.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>

extern "C" int ioctl(int fd, unsigned long request, ...);

namespace {

constexpr uint8_t kMagic[8] = {0x02, 0x01, 0x04, 0x03, 0x06, 0x05, 0x08, 0x07};
constexpr uint32_t kTlvCompressedPoints = 301;
constexpr const char* kPrompt = "mmwDemo:/>";
constexpr size_t kMaxPacket = 65536;

template <typename T>
T rd(const uint8_t* p) {
  T v;
  std::memcpy(&v, p, sizeof(T));
  return v;
}

bool setBaud(int fd, unsigned int baud) {
  termios2 t{};
  if (ioctl(fd, TCGETS2, &t) < 0) return false;
  t.c_cflag &=
      ~(CBAUD | (CBAUD << IBSHIFT) | CSIZE | PARENB | CSTOPB | CRTSCTS);
  t.c_cflag |= BOTHER | (BOTHER << IBSHIFT) | CS8 | CLOCAL | CREAD;
  t.c_iflag = 0;
  t.c_oflag = 0;
  t.c_lflag = 0;
  t.c_cc[VMIN] = 0;
  t.c_cc[VTIME] = 0;
  t.c_ispeed = baud;
  t.c_ospeed = baud;
  return ioctl(fd, TCSETS2, &t) == 0;
}

void flushInput(int fd) { ioctl(fd, TCFLSH, TCIFLUSH); }
void drainOutput(int fd) { ioctl(fd, TCSBRK, 1); }

std::string trim(const std::string& s) {
  const auto b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  const auto e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

bool startsWith(const std::string& s, const char* p) {
  return s.rfind(p, 0) == 0;
}

void sleepMs(int ms) {
  std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

}  // namespace

Radar::~Radar() { stop(); }

std::string Radar::findPort() {
  std::string port;
  glob_t g{};
  if (glob("/dev/serial/by-id/*XDS110*if00*", 0, nullptr, &g) == 0 &&
      g.gl_pathc > 0)
    port = g.gl_pathv[0];
  globfree(&g);
  // Fallback: if the XDS110 name isn't listed, use the first USB serial port.
  if (port.empty()) {
    glob_t a{};
    if (glob("/dev/ttyACM*", 0, nullptr, &a) == 0 && a.gl_pathc > 0)
      port = a.gl_pathv[0];
    globfree(&a);
  }
  return port;
}

bool Radar::readUntil(std::string& got, const char* needle, int timeoutMs) {
  const int64_t end = MonotonicNs() + int64_t(timeoutMs) * 1'000'000LL;
  char tmp[512];
  while (MonotonicNs() < end) {
    const int left = std::max(1, int((end - MonotonicNs()) / 1'000'000LL));
    pollfd p{fd_, POLLIN, 0};
    const int ready = poll(&p, 1, left);
    if (ready < 0 && errno == EINTR) continue;
    if (ready <= 0 || (p.revents & (POLLHUP | POLLERR | POLLNVAL)))
      return false;
    const ssize_t n = read(fd_, tmp, sizeof(tmp));
    if (n > 0) {
      got.append(tmp, size_t(n));
      if (got.find(needle) != std::string::npos) return true;
    }
  }
  return false;
}

bool Radar::pingPrompt() {
  flushInput(fd_);
  const char nl = '\n';
  (void)!write(fd_, &nl, 1);
  std::string got;
  return readUntil(got, kPrompt, 400);
}

void Radar::writeSlow(const std::string& s) {
  for (char c : s) {
    (void)!write(fd_, &c, 1);
    sleepMs(1);
  }
  drainOutput(fd_);
}

bool Radar::start(const std::string& port, const std::string& cfgPath,
                  Callback cb, std::string& err,
                  const std::atomic<bool>& keepGoing,
                  const std::atomic<bool>* reset) {
  const auto active = [&] { return keepGoing && !(reset && reset->load()); };
  // Read the cfg: skip comments, blank lines and sensorStop (fresh board).
  std::vector<std::string> lines;
  {
    std::ifstream f(cfgPath);
    if (!f) {
      err = "cannot read " + cfgPath;
      return false;
    }
    std::string line;
    while (std::getline(f, line)) {
      line = trim(line);
      if (line.empty() || line[0] == '%' || startsWith(line, "sensorStop"))
        continue;
      lines.push_back(line);
    }
  }

  fd_ = open(port.c_str(), O_RDWR | O_NOCTTY | O_CLOEXEC);
  if (fd_ < 0) {
    err = "cannot open " + port + ": " + std::strerror(errno) +
          (errno == EACCES ? " (add the user to the dialout group)" : "");
    return false;
  }
  auto fail = [&](const std::string& msg) {
    err = msg;
    close(fd_);
    fd_ = -1;
    return false;
  };
  if (!setBaud(fd_, 115200)) return fail("cannot set 115200 baud on " + port);

  std::cout << "Radar: " << port << ", cfg " << cfgPath << std::endl;

  // The board must be fresh (just reset): its CLI answers at 115200.
  bool answered_prompt = false;
  for (int attempt = 0; active() && attempt < 5; ++attempt) {
    if (pingPrompt()) {
      answered_prompt = true;
      break;
    }
    sleepMs(100);
  }
  if (!answered_prompt) return fail("no response to startup prompt");

  for (const std::string& line : lines) {
    if (!active()) return fail("stopped while configuring");

    if (startsWith(line, "baudRate")) {
      unsigned int baud = 0;
      std::istringstream(line.substr(8)) >> baud;
      if (baud == 0) return fail("bad line: " + line);
      flushInput(fd_);
      writeSlow(line + "\n");
      sleepMs(50);  // the board switches immediately
      setBaud(fd_, baud);
      sleepMs(50);
      bool ok = false;
      for (int i = 0; i < 5 && !ok; ++i) ok = pingPrompt();
      if (!ok) return fail("no answer after '" + line + "'");
      continue;
    }

    const bool isStart = startsWith(line, "sensorStart");
    std::string got;
    flushInput(fd_);
    writeSlow(line + "\n");
    const bool answered = readUntil(got, isStart ? "Done" : kPrompt, 4000);
    if (got.find("rror") != std::string::npos ||
        got.find("not recognized") != std::string::npos ||
        got.find("nvalid") != std::string::npos)
      return fail("board rejected '" + line + "': " + trim(got));
    if (!answered) return fail("no answer to '" + line + "'");
    if (isStart) break;
  }

  cb_ = std::move(cb);
  running_ = true;
  reader_ = std::thread(&Radar::readLoop, this);
  return true;
}

void Radar::stop() {
  running_ = false;
  if (reader_.joinable()) reader_.join();
  if (fd_ >= 0) {
    close(fd_);
    fd_ = -1;
  }
}

void Radar::readLoop() {
  std::vector<uint8_t> buf;
  buf.reserve(kMaxPacket * 2);
  uint8_t tmp[4096];

  auto last_frame = std::chrono::steady_clock::now();
  while (running_) {
    if (std::chrono::steady_clock::now() - last_frame >=
        sensor_recovery::kFrameTimeout) {
      std::cerr << "Radar: no frames for 5 s\n";
      break;
    }
    pollfd p{fd_, POLLIN, 0};
    const int ready = poll(&p, 1, 100);
    if (ready < 0 && errno == EINTR) continue;
    if (ready < 0 || (p.revents & (POLLHUP | POLLERR | POLLNVAL))) break;
    if (ready == 0) continue;
    const ssize_t n = read(fd_, tmp, sizeof(tmp));
    if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
    if (n <= 0) break;
    const int64_t t = MonotonicNs();
    buf.insert(buf.end(), tmp, tmp + n);

    for (;;) {
      auto it = std::search(buf.begin(), buf.end(), std::begin(kMagic),
                            std::end(kMagic));
      if (it == buf.end()) {
        if (buf.size() > 7)
          buf.erase(buf.begin(),
                    buf.end() - 7);  // keep a possible partial magic
        break;
      }
      if (it != buf.begin()) buf.erase(buf.begin(), it);
      if (buf.size() < 40) break;
      const uint32_t total = rd<uint32_t>(&buf[12]);
      if (total < 40 || total > kMaxPacket) {
        buf.erase(buf.begin(), buf.begin() + 8);  // false magic, resync
        continue;
      }
      if (buf.size() < total) break;
      parseFrame(buf.data(), total, t);
      last_frame = std::chrono::steady_clock::now();
      buf.erase(buf.begin(), buf.begin() + total);
    }
  }
  running_ = false;
}

void Radar::parseFrame(const uint8_t* d, size_t len, int64_t tsNs) {
  RadarFrame f;
  f.number = rd<uint32_t>(d + 20);
  f.tsNs = tsNs;
  const uint32_t numTlvs = rd<uint32_t>(d + 32);

  size_t off = 40;
  for (uint32_t i = 0; i < numTlvs && off + 8 <= len; ++i) {
    const uint32_t type = rd<uint32_t>(d + off);
    const uint32_t tlen = rd<uint32_t>(d + off + 4);  // payload length
    off += 8;
    if (off + tlen > len) break;
    if (type == kTlvCompressedPoints && tlen >= 20) {
      const uint8_t* q = d + off;
      const float xyzUnit = rd<float>(q);
      const float dopplerUnit = rd<float>(q + 4);
      const float snrUnit = rd<float>(q + 8);
      const uint16_t nMajor = rd<uint16_t>(q + 16);
      const uint16_t nMinor = rd<uint16_t>(q + 18);
      const size_t n = size_t(nMajor) + nMinor;
      if (20 + n * 10 <= tlen) {
        f.points.reserve(n);
        for (size_t k = 0; k < n; ++k) {
          const uint8_t* pt = q + 20 + k * 10;
          RadarPoint p;
          p.x = rd<int16_t>(pt) * xyzUnit;
          p.y = rd<int16_t>(pt + 2) * xyzUnit;
          p.z = rd<int16_t>(pt + 4) * xyzUnit;
          p.v = rd<int16_t>(pt + 6) * dopplerUnit;
          p.snr = pt[8] * snrUnit;
          p.minor = k >= nMajor;
          f.points.push_back(p);
        }
      }
    }
    off += tlen;
  }

  ++frames_;
  if (cb_) cb_(f);
}
