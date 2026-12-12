#pragma once

// gpio.cpp - sets Pi GPIO pins as outputs (uses /dev/gpiochip, no extra
// library). Used for the radar reset pin and the LCD's DC / RESET pins.

#include <string>

class GpioOut {
 public:
  GpioOut() = default;
  ~GpioOut();
  GpioOut(const GpioOut&) = delete;
  GpioOut& operator=(const GpioOut&) = delete;

  // pin = BCM GPIO number. On failure returns false and fills err.
  bool open(int pin, bool startHigh, std::string& err);
  void set(bool high);
  void close();
  bool isOpen() const { return fd_ >= 0; }

 private:
  int fd_ = -1;
};
