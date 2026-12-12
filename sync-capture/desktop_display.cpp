// Desktop display used by fuse_replay. Implements the same interface as
// display.cpp.
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <opencv2/highgui.hpp>
#include <thread>
#include <utility>

#include "app.hpp"

namespace {
constexpr const char* kWindowName = "Fusion Replay";
std::atomic<bool> g_windowOn{false};
std::mutex g_mx;
std::condition_variable g_cv;
cv::Mat g_next;
}  // namespace

bool lcdOn() { return g_windowOn.load(); }

void lcdShow(const cv::Mat& img) {
  if (!g_windowOn) return;
  {
    std::lock_guard<std::mutex> lock(g_mx);
    g_next = img.clone();
  }
  g_cv.notify_one();
}

void wakeLcd() { g_cv.notify_all(); }

void lcdLoop() {
  try {
    cv::namedWindow(kWindowName, cv::WINDOW_NORMAL);
    cv::resizeWindow(kWindowName, 1100, 800);
    g_windowOn = true;
    std::cout << "Display: desktop window '" << kWindowName << "'" << std::endl;

    while (g_running) {
      cv::Mat img;
      {
        std::unique_lock<std::mutex> lock(g_mx);
        g_cv.wait_for(lock, std::chrono::milliseconds(15),
                      [] { return !g_next.empty() || !g_running; });
        if (!g_running) break;
        if (!g_next.empty()) {
          img = std::move(g_next);
          g_next.release();
        }
      }

      if (!img.empty()) cv::imshow(kWindowName, img);

      const int key = cv::waitKey(1);
      if (key >= 0) handleKeyPress(key & 0xff);

      try {
        if (cv::getWindowProperty(kWindowName, cv::WND_PROP_VISIBLE) < 1.0) {
          requestQuit();
          break;
        }
      } catch (const cv::Exception&) {
        requestQuit();
        break;
      }
    }
  } catch (const cv::Exception& e) {
    std::cerr << "Display: " << e.what() << std::endl;
    requestQuit();
  }

  g_windowOn = false;
  try {
    cv::destroyWindow(kWindowName);
  } catch (const cv::Exception&) {
  }
}
