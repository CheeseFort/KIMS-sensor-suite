// gpio.cpp - see gpio.hpp.

#include "gpio.hpp"

#include <fcntl.h>
#include <glob.h>
#include <linux/gpio.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

namespace {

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

}  // namespace

GpioOut::~GpioOut() { close(); }

bool GpioOut::open(int pin, bool startHigh, std::string& err) {
  close();
  const int chip = openPiChip();
  if (chip < 0) {
    err = "no GPIO chip found (/dev/gpiochip*)";
    return false;
  }
  gpio_v2_line_request req{};
  req.offsets[0] = unsigned(pin);
  req.num_lines = 1;
  req.config.flags = GPIO_V2_LINE_FLAG_OUTPUT;
  req.config.num_attrs = 1;
  req.config.attrs[0].attr.id = GPIO_V2_LINE_ATTR_ID_OUTPUT_VALUES;
  req.config.attrs[0].attr.values = startHigh ? 1 : 0;
  req.config.attrs[0].mask = 1;
  std::strncpy(req.consumer, "fuse_capture", sizeof(req.consumer) - 1);
  const int r = ioctl(chip, GPIO_V2_GET_LINE_IOCTL, &req);
  const int e = errno;
  ::close(chip);
  if (r < 0) {
    err = "GPIO" + std::to_string(pin) + ": " + std::strerror(e) +
          (e == EBUSY ? " (another program is using it)" : "");
    return false;
  }
  fd_ = req.fd;
  return true;
}

void GpioOut::set(bool high) {
  if (fd_ < 0) return;
  gpio_v2_line_values v{};
  v.bits = high ? 1 : 0;
  v.mask = 1;
  ioctl(fd_, GPIO_V2_LINE_SET_VALUES_IOCTL, &v);
}

void GpioOut::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}
