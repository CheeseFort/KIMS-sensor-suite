// Recording, writer queues, and the hardware REC button.
//
// Recording (REC button on the LCD, or the v key): every sensor's raw data is
// saved with its timestamps in rec/rec_NNNN/:
//   frames.csv     one line per camera pair: when it was processed, both camera
//                  timestamps, sync error, file names
//   ir/NNNNNN.png  thermal frame, 16-bit, Kelvin x 100 (lossless, the raw
//   values) rgb/NNNNNN.jpg RGB frame, full size (2328 x 1748), JPEG quality 95
//   radar.csv      every radar frame and point, as the radar sent them
//   screen.avi     what the screen showed (without the REC button)
//   the radar cfg and align.yml in use
//
// Replay: ./fuse_capture rec/rec_0003
// feeds the recording through the program at the original speed instead of the
// cameras and radar, so new code can be tried on exactly the same situation.
// Everything after the sensors is re-run: thermal clean-up, fusion, tracking,
// boxes.

#include <fcntl.h>
#include <linux/spi/spidev.h>
#include <sys/ioctl.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <thread>

#include "app.hpp"
#include "radar.hpp"
#include "reset_buttons.hpp"

namespace fs = std::filesystem;

namespace {

constexpr const char* kRecRoot = "rec";
constexpr int kJpegQuality = 95;
constexpr double kMinFreeGB =
    1.0;  // stop recording when the SD card gets this full
constexpr size_t kMaxQueued = 24;  // frames waiting to be written; more = drop

// Touchscreen (XPT2046 on SPI4, chip select 1). Raw readings at the screen
// edges (from the touch calibration): x left 636 .. right 3648, y top 3648 ..
// bottom 428.
constexpr const char* kTouchDev = "/dev/spidev4.1";
constexpr int kRawX0 = 636, kRawX1 = 3648, kRawY0 = 3648, kRawY1 = 428;
constexpr int kPressMin = 300;            // touch pressure that counts as a tap
const cv::Rect kButton(8, 250, 120, 62);  // REC button on the 480 x 320 screen

// ---- recorder state ----
// Lock order: session, recording files, then the individual writer queues.
std::mutex session_mutex;
std::atomic<bool> g_rec{false};
bool g_replaying = false;  // Set before replay workers start.
std::atomic<int64_t> g_recStartNs{0};
std::mutex g_recMx;  // guards the files below
std::string g_dir;
std::ofstream g_framesCsv, g_radarCsv;
cv::VideoWriter g_video;
uint64_t g_pairN = 0, g_radarN = 0;
std::atomic<uint64_t> g_dropped{0};

// Writer threads: JPEG/PNG encoding is slow, so it never runs on the fusion
// thread.
std::mutex g_jobMx;
std::condition_variable g_jobCv;
std::deque<std::function<void()>> g_jobs;
std::vector<std::thread> g_writers;
std::atomic<bool> g_writersStop{false};

// The screen video must keep its frame order, so it has its own single queue.
std::mutex g_vidMx;
std::condition_variable g_vidCv;
std::deque<cv::Mat> g_vidQ;
std::thread g_vidThread;

void writerLoop() {
  for (;;) {
    std::function<void()> write_image;
    {
      std::unique_lock<std::mutex> lk(g_jobMx);
      g_jobCv.wait(lk, [] { return !g_jobs.empty() || g_writersStop; });
      if (g_jobs.empty()) return;
      write_image = std::move(g_jobs.front());
      g_jobs.pop_front();
    }
    write_image();
  }
}

void videoLoop() {
  cv::Size video_size;
  for (;;) {
    cv::Mat img;
    {
      std::unique_lock<std::mutex> lk(g_vidMx);
      g_vidCv.wait(lk, [] { return !g_vidQ.empty() || g_writersStop; });
      if (g_vidQ.empty()) return;
      img = std::move(g_vidQ.front());
      g_vidQ.pop_front();
    }
    if (!g_video.isOpened()) {
      video_size = img.size();
      g_video.open(g_dir + "/screen.avi",
                   cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 8.7,
                   img.size());
    }
    if (g_video.isOpened()) {
      if (img.size() != video_size) {
        const double scale = std::min(double(video_size.width) / img.cols,
                                      double(video_size.height) / img.rows);
        cv::Mat resized;
        cv::resize(
            img, resized,
            {std::clamp(cvRound(img.cols * scale), 1, video_size.width),
             std::clamp(cvRound(img.rows * scale), 1, video_size.height)});
        img = cv::Mat::zeros(video_size, CV_8UC3);
        resized.copyTo(img(cv::Rect((img.cols - resized.cols) / 2,
                                    (img.rows - resized.rows) / 2, resized.cols,
                                    resized.rows)));
      }
      g_video.write(img);
    }
  }
}

void startWriters() {
  // Set up OpenCV's PNG and JPEG encoders once, before two threads use them at
  // once.
  std::vector<uchar> buf;
  cv::imencode(".png", cv::Mat(2, 2, CV_16UC1, cv::Scalar(0)), buf);
  cv::imencode(".jpg", cv::Mat(2, 2, CV_8UC3, cv::Scalar(0)), buf);
  g_writersStop = false;
  for (int i = 0; i < 2; ++i) g_writers.emplace_back(writerLoop);
  g_vidThread = std::thread(videoLoop);
}

void stopWriters()  // finishes everything still queued
{
  {
    std::scoped_lock lock(g_jobMx, g_vidMx);
    g_writersStop = true;
  }
  g_jobCv.notify_all();
  g_vidCv.notify_all();
  for (auto& t : g_writers) t.join();
  g_writers.clear();
  if (g_vidThread.joinable()) g_vidThread.join();
}

// Queues both images of a pair, or neither (the SD card is behind).
bool queuePair(std::function<void()> a, std::function<void()> b) {
  {
    std::lock_guard<std::mutex> lk(g_jobMx);
    if (g_jobs.size() + bool(a) + bool(b) > kMaxQueued) return false;
    if (a) g_jobs.push_back(std::move(a));
    if (b) g_jobs.push_back(std::move(b));
  }
  g_jobCv.notify_all();
  return true;
}

double freeGB(const std::string& path) {
  struct statvfs s{};
  if (statvfs(path.c_str(), &s) != 0) return 1e9;
  return double(s.f_bavail) * double(s.f_frsize) / 1e9;
}

void startRecording() {
  fs::create_directories(kRecRoot);
  if (freeGB(kRecRoot) < kMinFreeGB + 0.5) {
    std::cout << "REC: not started, the SD card is almost full" << std::endl;
    return;
  }
  int n = 1;
  char name[64];
  do std::snprintf(name, sizeof(name), "%s/rec_%04d", kRecRoot, n++);
  while (fs::exists(name));
  {
    std::lock_guard<std::mutex> lk(g_recMx);
    g_dir = name;
    fs::create_directories(g_dir + "/ir");
    fs::create_directories(g_dir + "/rgb");
    std::error_code ec;
    if (fs::exists(g_cfg.radarCfg))
      fs::copy_file(g_cfg.radarCfg, g_dir + "/radar.cfg",
                    fs::copy_options::overwrite_existing, ec);
    if (fs::exists(g_cfg.alignFile))
      fs::copy_file(g_cfg.alignFile, g_dir + "/align.yml",
                    fs::copy_options::overwrite_existing, ec);
    g_framesCsv.open(g_dir + "/frames.csv");
    g_framesCsv
        << "index,t_ns,ir_ts_ns,rgb_ts_ns,err_ns,locked,ir_file,rgb_file\n";
    g_radarCsv.open(g_dir + "/radar.csv");
    g_radarCsv << "# F,t_ns,frame_number,points  then  P,x,y,z,v,snr,minor  "
                  "(radar's own axes)\n";
    g_pairN = g_radarN = 0;
    g_dropped = 0;
    startWriters();
    g_recStartNs = nowNs();
    g_rec = true;
  }
  std::cout << "REC: recording to " << g_dir << std::endl;
}

void stopRecording() {
  {
    std::lock_guard<std::mutex> lk(
        g_recMx);  // no frame is half-saved after this
    if (!g_rec.exchange(false)) return;
  }
  std::cout << "REC: stopping, writing the last frames..." << std::endl;
  stopWriters();
  std::lock_guard<std::mutex> lk(g_recMx);
  g_framesCsv.close();
  g_radarCsv.close();
  g_video.release();
  std::cout << "REC: saved " << g_dir << " (" << g_pairN << " frames, "
            << g_radarN << " radar frames"
            << (g_dropped ? ", " + std::to_string(g_dropped.load()) +
                                " frames skipped: SD card too slow"
                          : "")
            << ")" << std::endl;
}

// ---- touchscreen ----

int touchRead(int fd, uint8_t cmd) {
  uint8_t tx[3] = {cmd, 0, 0}, rx[3] = {};
  spi_ioc_transfer t{};
  t.tx_buf = reinterpret_cast<uintptr_t>(tx);
  t.rx_buf = reinterpret_cast<uintptr_t>(rx);
  t.len = 3;
  t.speed_hz = 1'000'000;
  t.bits_per_word = 8;
  if (ioctl(fd, SPI_IOC_MESSAGE(1), &t) < 0) return -1;
  return ((rx[1] << 8) | rx[2]) >> 3;
}

}  // namespace

// ---- called from the rest of the program ----

bool recording() { return g_rec; }

void toggleRecording() {
  std::lock_guard session_lock(session_mutex);
  if (!g_running) return;
  if (g_replaying) {
    std::cout << "REC: not available while replaying" << std::endl;
    return;
  }
  if (g_rec)
    stopRecording();
  else
    startRecording();
}

void recordPair(const FramePair& p) {
  if (!g_rec) return;
  std::lock_guard session_lock(session_mutex);
  std::unique_lock lk(g_recMx);
  if (!g_rec) return;
  const uint64_t n = g_pairN;
  char irName[32], rgbName[32];
  std::snprintf(irName, sizeof(irName), "ir/%06llu.png", (unsigned long long)n);
  std::snprintf(rgbName, sizeof(rgbName), "rgb/%06llu.jpg",
                (unsigned long long)n);
  const std::string dir = g_dir;
  const cv::Mat ir = p.ir.img,
                rgb = p.rgb.img;  // shared; nothing changes these pixels
  std::function<void()> write_ir, write_rgb;
  if (!ir.empty())
    write_ir = [dir, ir, f = std::string(irName)] {
      cv::imwrite(dir + "/" + f, ir);
    };
  if (!rgb.empty())
    write_rgb = [dir, rgb, f = std::string(rgbName)] {
      cv::imwrite(dir + "/" + f, rgb, {cv::IMWRITE_JPEG_QUALITY, kJpegQuality});
    };
  if (!queuePair(std::move(write_ir), std::move(write_rgb))) {
    ++g_dropped;
    return;
  }
  ++g_pairN;
  g_framesCsv << n << ',' << nowNs() << ',' << p.ir.tsNs << ',' << p.rgb.tsNs
              << ',' << int64_t(p.errNs) << ',' << int(p.locked) << ','
              << (ir.empty() ? "-" : irName) << ','
              << (rgb.empty() ? "-" : rgbName) << '\n';
  g_framesCsv.flush();  // saved as it goes
  if (freeGB(g_dir) < kMinFreeGB) {
    std::cout << "REC: SD card almost full, stopping" << std::endl;
    lk.unlock();
    stopRecording();
  }
}

void recordRadar(const RadarFrame& f) {
  if (!g_rec) return;
  std::lock_guard<std::mutex> lk(g_recMx);
  if (!g_rec || !g_radarCsv.is_open()) return;
  ++g_radarN;
  g_radarCsv << "F," << f.tsNs << ',' << f.number << ',' << f.points.size()
             << '\n';
  char b[128];
  for (const auto& p : f.points) {
    std::snprintf(b, sizeof(b), "P,%.4f,%.4f,%.4f,%.4f,%.2f,%d\n", p.x, p.y,
                  p.z, p.v, p.snr, int(p.minor));
    g_radarCsv << b;
  }
  g_radarCsv.flush();  // saved as it goes
}

void recordScreen(const cv::Mat& img) {
  if (!g_rec) return;
  {
    std::lock_guard<std::mutex> lk(g_vidMx);
    if (!g_rec || g_vidQ.size() >= kMaxQueued) return;
    g_vidQ.push_back(img.clone());
  }
  g_vidCv.notify_one();
}

// Semi-transparent REC button, drawn on the LCD picture only (not in
// screen.avi).
void drawRecButton(cv::Mat& img) {
  if (g_replaying) return;
  DrawSensorResetButtons(img);
  const cv::Rect r = kButton & cv::Rect(0, 0, img.cols, img.rows);
  if (r.area() <= 0) return;
  const bool on = g_rec;
  cv::Mat roi = img(r), bg(r.size(), img.type(),
                           on ? cv::Scalar(0, 0, 160) : cv::Scalar(40, 40, 40));
  cv::addWeighted(bg, 0.55, roi, 0.45, 0.0, roi);
  cv::rectangle(img, r, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  const cv::Point dot(r.x + 22, r.y + r.height / 2);
  const bool blink = !on || (MonotonicNs() / 500'000'000LL) % 2 == 0;
  if (blink) cv::circle(img, dot, 10, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
  cv::circle(img, dot, 10, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  char txt[32];
  if (on) {
    const int s = int((nowNs() - g_recStartNs) / 1'000'000'000LL);
    std::snprintf(txt, sizeof(txt), "%d:%02d", s / 60, s % 60);
  } else {
    std::snprintf(txt, sizeof(txt), "REC");
  }
  cv::putText(img, txt, cv::Point(r.x + 40, r.y + r.height / 2 + 8),
              cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2,
              cv::LINE_AA);
}

// Thread: reads the touchscreen; a tap on the REC button starts / stops
// recording.
void touchLoop() {
  const int fd = open(kTouchDev, O_RDWR | O_CLOEXEC);
  if (fd < 0) {
    std::cout << "Touch: " << kTouchDev
              << " not available (touch controls inactive; use v to record)"
              << std::endl;
    return;
  }
  bool down = false;
  while (g_running) {
    std::this_thread::sleep_for(
        std::chrono::milliseconds(120));  // ask for taps ~8 times a second
    const int z1 = touchRead(fd, 0xB1);
    const int z2 = touchRead(fd, 0xC1);
    const bool pressed = z1 > 0 && (z1 + 4095 - z2) > kPressMin && z1 > 30;
    if (!pressed) {
      down = false;
      continue;
    }
    if (down) continue;  // one action per tap
    down = true;
    const int rx = touchRead(fd, 0xD1), ry = touchRead(fd, 0x91);
    if (rx < 0 || ry < 0) continue;
    const int x =
        480 - (rx - kRawX0) * 480 /
                  (kRawX1 - kRawX0);  // touch left/right is the other way round
    const int y = (ry - kRawY0) * 320 / (kRawY1 - kRawY0);
    if (HandleSensorResetTap({x, y})) continue;
    if ((kButton - cv::Point(25, 25) + cv::Size(50, 50))
            .contains(cv::Point(x, y)))  // 25 px extra all round
      toggleRecording();
    else
      std::cout << "Touch at (" << x << ", " << y << "), not on the REC button"
                << std::endl;
  }
  close(fd);
}

void stopRecordingAtExit() {
  std::lock_guard session_lock(session_mutex);
  stopRecording();
}

void DisableRecordingForReplay() { g_replaying = true; }
