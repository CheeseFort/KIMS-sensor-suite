// display.cpp - shows the live picture on the sensor head's LCD (ST7796, 480 x
// 320, SPI4: /dev/spidev4.0, CS on GPIO22).
//
// The fusion thread hands over each finished picture. This thread scales it to
// fit the screen and sends it over SPI, so the LCD never slows the fusion down.
// If the LCD can't be opened, the program says why and runs on without a
// picture.
//
// If the picture looks wrong, change these:
//   kDcPin / kResetPin   GPIO numbers of the LCD's DC and RESET pins
//   kMadctl              0x28 = landscape, BGR. Upside down: 0xE8. Red and blue
//   swapped: 0x20 kInvert              true if the colours look like a photo
//   negative

#include <fcntl.h>
#include <linux/spi/spidev.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <iostream>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <thread>

#include "app.hpp"
#include "gpio.hpp"

namespace {

constexpr const char* kSpiDev = "/dev/spidev4.0";
constexpr int kDcPin = 23;     // GPIO, LCD DC (low = command, high = data)
constexpr int kResetPin = 18;  // GPIO, LCD RESET (low = reset)
constexpr int kBacklightPin = 12;  // GPIO, LCD LED (high = backlight on)
constexpr uint32_t kSpiHz = 62'500'000;
constexpr uint8_t kMadctl = 0xE8;
constexpr bool kInvert = false;
constexpr int kW = 480, kH = 320;

std::atomic<bool> g_lcdOn{false};
std::mutex g_mx;
std::condition_variable g_cv;
cv::Mat g_next;

class Lcd {
 public:
  bool open(std::string& err) {
    fd_ = ::open(kSpiDev, O_RDWR | O_CLOEXEC);
    if (fd_ < 0) {
      err = std::string(kSpiDev) + ": " + std::strerror(errno);
      return false;
    }
    uint8_t mode = SPI_MODE_0, bits = 8;
    uint32_t hz = kSpiHz;
    ioctl(fd_, SPI_IOC_WR_MODE, &mode);
    ioctl(fd_, SPI_IOC_WR_BITS_PER_WORD, &bits);
    ioctl(fd_, SPI_IOC_WR_MAX_SPEED_HZ, &hz);

    // Largest block spidev accepts in one go (4096 unless raised).
    std::ifstream f("/sys/module/spidev/parameters/bufsiz");
    size_t b = 0;
    if (f >> b && b >= 64) chunk_ = b;

    if (!dc_.open(kDcPin, true, err) || !rst_.open(kResetPin, true, err) ||
        !bl_.open(kBacklightPin, true, err))
      return false;

    // Hardware reset, then the ST7796 start-up sequence.
    rst_.set(false);
    sleepMs(20);
    rst_.set(true);
    sleepMs(150);
    cmd(0x01);  // software reset
    sleepMs(150);
    cmd(0x11);  // wake up
    sleepMs(120);
    cmd(0xF0, {0xC3});  // unlock extended commands
    cmd(0xF0, {0x96});
    cmd(0x36, {kMadctl});  // orientation
    cmd(0x3A, {0x55});     // 16-bit colour
    cmd(0xB4, {0x01});
    cmd(0xB6, {0x80, 0x02, 0x3B});
    cmd(0xE8, {0x40, 0x8A, 0x00, 0x00, 0x29, 0x19, 0xA5, 0x33});
    cmd(0xC1, {0x06});
    cmd(0xC2, {0xA7});
    cmd(0xC5, {0x18});
    cmd(0xE0, {0xF0, 0x09, 0x0B, 0x06, 0x04, 0x15, 0x2F, 0x54, 0x42, 0x3C, 0x17,
               0x14, 0x18, 0x1B});
    cmd(0xE1, {0xE0, 0x09, 0x0B, 0x06, 0x04, 0x03, 0x2B, 0x43, 0x42, 0x3B, 0x16,
               0x14, 0x17, 0x1B});
    cmd(0xF0, {0x3C});  // lock extended commands
    cmd(0xF0, {0x69});
    cmd(kInvert ? 0x21 : 0x20);
    sleepMs(20);
    cmd(0x29);  // display on
    sleepMs(20);
    cmd(0x2A, {0, 0, uint8_t((kW - 1) >> 8),
               uint8_t((kW - 1) & 0xFF)});  // whole screen
    cmd(0x2B, {0, 0, uint8_t((kH - 1) >> 8), uint8_t((kH - 1) & 0xFF)});
    return true;
  }

  // img: BGR, exactly kW x kH.
  void show(const cv::Mat& img) {
    pix_.resize(size_t(kW) * kH * 2);
    uint8_t* o = pix_.data();
    for (int y = 0; y < kH; ++y) {
      const uint8_t* p = img.ptr<uint8_t>(y);
      for (int x = 0; x < kW; ++x, p += 3) {
        const uint16_t c =
            uint16_t((p[2] & 0xF8) << 8 | (p[1] & 0xFC) << 3 | p[0] >> 3);
        *o++ = uint8_t(c >> 8);
        *o++ = uint8_t(c);
      }
    }
    cmd(0x2C);  // write the picture
    data(pix_.data(), pix_.size());
  }

  void close() {
    if (fd_ >= 0) {
      cmd(0x28);  // display off
      ::close(fd_);
      fd_ = -1;
    }
    dc_.close();
    rst_.close();
  }

 private:
  static void sleepMs(int ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
  }

  void cmd(uint8_t c, std::initializer_list<uint8_t> args = {}) {
    dc_.set(false);
    write(&c, 1);
    if (args.size() > 0) data(args.begin(), args.size());
  }

  void data(const uint8_t* p, size_t n) {
    dc_.set(true);
    write(p, n);
  }

  void write(const uint8_t* p, size_t n) {
    while (n > 0) {
      const size_t len = std::min(n, chunk_);
      spi_ioc_transfer t{};
      t.tx_buf = reinterpret_cast<uintptr_t>(p);
      t.len = uint32_t(len);
      t.speed_hz = kSpiHz;
      t.bits_per_word = 8;
      if (ioctl(fd_, SPI_IOC_MESSAGE(1), &t) < 0) return;
      p += len;
      n -= len;
    }
  }

  int fd_ = -1;
  size_t chunk_ = 4096;
  GpioOut dc_, rst_, bl_;
  std::vector<uint8_t> pix_;
};

// Fits the picture inside 480 x 320 with black bars, keeping its shape.
cv::Mat fit(const cv::Mat& img) {
  cv::Mat out(kH, kW, CV_8UC3, cv::Scalar(0, 0, 0));
  const double s = std::min(double(kW) / img.cols, double(kH) / img.rows);
  const int w = std::max(1, int(img.cols * s)),
            h = std::max(1, int(img.rows * s));
  cv::resize(img, out(cv::Rect((kW - w) / 2, (kH - h) / 2, w, h)),
             cv::Size(w, h), 0, 0, cv::INTER_AREA);
  return out;
}

}  // namespace

// ---- --window: a copy of the LCD picture in a desktop window ----
// Over SSH with X11 forwarding (MobaXterm does this by default) the window
// opens on the laptop. Closing it only stops the copy; the program keeps
// running. Keys typed in the window work like keys in the terminal.
namespace {
std::mutex g_winMx;
std::condition_variable g_winCv;
cv::Mat g_winNext;
std::atomic<bool> g_winOn{false};
constexpr const char* kWindowName = "Sensor head (LCD view)";
}  // namespace

void mirrorToWindow(const cv::Mat& screen) {
  if (!g_winOn) return;
  {
    std::lock_guard<std::mutex> lk(g_winMx);
    g_winNext = screen.clone();
  }
  g_winCv.notify_one();
}

void windowLoop() {
  if (!std::getenv("DISPLAY")) {
    std::cout << "Window: no DISPLAY. Connect with X11 forwarding (MobaXterm "
                 "does this by default, or ssh -X) and try again"
              << std::endl;
    return;
  }
  try {
    cv::namedWindow(kWindowName, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
    cv::resizeWindow(kWindowName, 960, 640);
    g_winOn = true;
    std::cout << "Window: '" << kWindowName << "' open on " << std::getenv("DISPLAY")
              << std::endl;
    while (g_running) {
      cv::Mat img;
      {
        std::unique_lock<std::mutex> lk(g_winMx);
        g_winCv.wait_for(lk, std::chrono::milliseconds(30),
                         [] { return !g_winNext.empty() || !g_running; });
        if (!g_running) break;
        if (!g_winNext.empty()) {
          img = std::move(g_winNext);
          g_winNext.release();
        }
      }
      if (!img.empty()) cv::imshow(kWindowName, img);
      const int key = cv::waitKey(1);
      if (key >= 0) handleKeyPress(key & 0xff);
      if (cv::getWindowProperty(kWindowName, cv::WND_PROP_VISIBLE) < 1.0) {
        std::cout << "Window: closed (the program keeps running)" << std::endl;
        break;
      }
    }
  } catch (const cv::Exception& e) {
    std::cout << "Window: " << e.what() << std::endl;
  }
  g_winOn = false;
  try {
    cv::destroyAllWindows();
  } catch (const cv::Exception&) {
  }
}

bool lcdOn() { return g_lcdOn; }

void lcdShow(const cv::Mat& img) {
  if (!g_lcdOn) return;
  {
    std::lock_guard<std::mutex> lk(g_mx);
    g_next = img.clone();
  }
  g_cv.notify_one();
}

void wakeLcd() { g_cv.notify_all(); }

void lcdLoop() {
  // Lower priority than the cameras and fusion, so the LCD never costs frames.
  setpriority(PRIO_PROCESS, int(syscall(SYS_gettid)), 10);
  Lcd lcd;
  std::string err;
  if (!lcd.open(err)) {
    std::cout << "LCD: " << err << " (running without the LCD)" << std::endl;
    lcd.close();
    return;
  }
  std::cout << "LCD: on (" << kSpiDev << ")" << std::endl;
  lcd.show(cv::Mat(kH, kW, CV_8UC3, cv::Scalar(0, 0, 0)));
  g_lcdOn = true;

  while (g_running) {
    cv::Mat img;
    {
      std::unique_lock<std::mutex> lk(g_mx);
      g_cv.wait_for(lk, std::chrono::milliseconds(200),
                    [] { return !g_next.empty() || !g_running; });
      if (!g_running || g_next.empty()) continue;
      img = g_next;
      g_next.release();
    }
    cv::Mat screen = fit(img);
    drawRecButton(screen);  // REC button, on the LCD only
    lcd.show(screen);
    mirrorToWindow(screen);  // --window: the same picture on the desktop
  }
  g_lcdOn = false;
  lcd.close();
}
