// hw_buttons.cpp - the 2 push buttons above the display (AUX header J9).
//
//   NEXT -> GPIO14 (J9 pin 3)
//   OK   -> GPIO15 (J9 pin 4)
//   GND  -> J9 pin 2
//
// Active low, using the Pi's internal pull-ups (no resistors needed).
// Either button opens the menu (reset_buttons.cpp). Then NEXT moves the yellow
// highlight down the list and OK presses it: REC, RGB / IR / Radar on-off,
// X Close. Pressing both together counts as OK.

#include <fcntl.h>
#include <glob.h>
#include <linux/gpio.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>

#include "reset_buttons.hpp"

extern std::atomic<bool> g_running;

namespace {

constexpr unsigned kNextPin = 14, kOkPin = 15;  // swap if the buttons are the other way round
constexpr auto kStable = std::chrono::milliseconds(40);  // debounce
constexpr auto kPoll = std::chrono::milliseconds(5);

enum Press { kNone, kNext, kOk };

// The Pi's own GPIO bank (label "pinctrl-bcm2711" on a Pi 4).
int openPiChip() {
  glob_t g{};
  int found = -1;
  if (glob("/dev/gpiochip*", 0, nullptr, &g) == 0) {
    for (size_t i = 0; i < g.gl_pathc && found < 0; ++i) {
      const int fd = ::open(g.gl_pathv[i], O_RDWR | O_CLOEXEC);
      if (fd < 0) continue;
      gpiochip_info info{};
      if (ioctl(fd, GPIO_GET_CHIPINFO_IOCTL, &info) == 0 &&
          std::strncmp(info.label, "pinctrl-", 8) == 0)
        found = fd;
      else
        ::close(fd);
    }
  }
  globfree(&g);
  return found;
}

void act(Press p) {
  if (p == kNext) MenuButtonNext();
  if (p == kOk) MenuButtonOk();
}

}  // namespace

void buttonLoop() {
  const int chip = openPiChip();
  if (chip < 0) {
    std::cout << "Buttons: no GPIO chip found; buttons inactive" << std::endl;
    return;
  }
  gpio_v2_line_request req{};
  req.offsets[0] = kNextPin;
  req.offsets[1] = kOkPin;
  req.num_lines = 2;
  req.config.flags = GPIO_V2_LINE_FLAG_INPUT | GPIO_V2_LINE_FLAG_BIAS_PULL_UP;
  std::strncpy(req.consumer, "fuse_capture buttons", sizeof(req.consumer) - 1);
  const int r = ioctl(chip, GPIO_V2_GET_LINE_IOCTL, &req);
  const int e = errno;
  ::close(chip);
  if (r < 0) {
    std::cout << "Buttons: GPIO14/15: " << std::strerror(e)
              << (e == EBUSY ? " (the serial port or another program is using them)" : "")
              << "; buttons inactive" << std::endl;
    return;
  }
  const int fd = req.fd;

  Press candidate = kNone, stable = kNone;
  auto since = std::chrono::steady_clock::now();
  while (g_running) {
    gpio_v2_line_values v{};
    v.mask = 0b11;
    if (ioctl(fd, GPIO_V2_LINE_GET_VALUES_IOCTL, &v) == 0) {
      const bool nextLow = !(v.bits & 0b01), okLow = !(v.bits & 0b10);
      const Press now = okLow ? kOk : nextLow ? kNext : kNone;
      const auto t = std::chrono::steady_clock::now();
      if (now != candidate) {
        candidate = now;
        since = t;
      } else if (candidate != stable && t - since >= kStable) {
        const Press before = stable;
        stable = candidate;
        if (before == kNone && stable != kNone) act(stable);  // one action per press
      }
    }
    std::this_thread::sleep_for(kPoll);
  }
  ::close(fd);
}
