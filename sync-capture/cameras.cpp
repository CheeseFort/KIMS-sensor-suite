// cameras.cpp - camera frames in, time matching, RGB steering.
//
// Both cameras stamp each frame with the same clock. For every thermal frame we
// pick the RGB frame closest to the offset-adjusted thermal timestamp.
// The thermal camera can't be adjusted, so
// the RGB frame time is nudged until its frames land on the thermal frames.

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <iostream>

#include "FLIRLepton35.hpp"
#include "IMX519.hpp"
#include "app.hpp"
#include "sensor_recovery.hpp"

std::atomic<float> g_lensReported{-1.0f};

namespace {

std::mutex g_mx;
std::condition_variable g_cv;
std::deque<IrFrame> g_irQueue;
std::deque<RgbFrame> g_rgbQueue;
uint64_t pairing_generation = 0;  // Protected by g_mx.
std::chrono::steady_clock::time_point last_rgb_frame;
int64_t rgb_arrival_ns = 0;
int64_t ir_arrival_ns = 0;

// A camera can publish independently even while its peer is being reopened.
void SubmitSingle(FramePair pair) {
  pair.snapshot = g_snapshot.exchange(false);
  submitPair(std::move(pair));
}

void onRgbFrame(const RGBFrameView& f) {
  if (f.metadata.lensPositionValid) g_lensReported = f.metadata.lensPosition;
  if (!f.metadata.timestampValid) return;
  RgbFrame fr;
  fr.tsNs = f.metadata.sensorTimestampNs;
  fr.img = cv::Mat(int(f.height), int(f.width), CV_8UC3,
                   const_cast<uint8_t*>(f.pixels), f.stride)
               .clone();
  {
    std::lock_guard<std::mutex> lk(g_mx);
    last_rgb_frame = std::chrono::steady_clock::now();
    rgb_arrival_ns = nowNs();
    if (!g_cfg.ir || ir_arrival_ns == 0 ||
        rgb_arrival_ns - ir_arrival_ns > g_cameraSync.pairTimeoutNs) {
      g_irQueue.clear();
      g_rgbQueue.clear();
      FramePair single;
      single.rgb = std::move(fr);
      SubmitSingle(std::move(single));
      return;
    }
    g_rgbQueue.push_back(std::move(fr));
    while (g_rgbQueue.size() > g_cameraSync.rgbQueueMax) g_rgbQueue.pop_front();
  }
  g_cv.notify_one();
}

void setRgbFrameTime(IMX519& cam, int64_t us) {
  const std::array<int64_t, 2> limits{us, us};
  using Limits = decltype(libcamera::controls::FrameDurationLimits)::type;
  cam.updateControl(libcamera::controls::FrameDurationLimits,
                    libcamera::ControlValue(Limits(limits)));
}

// Works out the RGB frame time that keeps it in step with the thermal camera
// (a PI controller on the time difference).
class PhaseLock {
 public:
  void addIrTimestamp(int64_t tsNs)  // measures the real thermal frame period
  {
    if (lastTsNs_ != 0) {
      const double dt = double(tsNs - lastTsNs_);
      if (dt > g_cameraSync.periodMinRatio * periodNs_ &&
          dt < g_cameraSync.periodMaxRatio * periodNs_) {
        ++good_;
        const double gain = good_ < g_cameraSync.periodEstimateFastSamples
                                ? 1.0 / good_
                                : g_cameraSync.periodEstimateSlowGain;
        periodNs_ += gain * (dt - periodNs_);
      }
    }
    lastTsNs_ = tsNs;
  }

  bool ready() const { return good_ >= g_cameraSync.requiredPeriodSamples; }

  int64_t nextFrameTimeUs(
      double errNs)  // RGB time - (IR time + configured offset)
  {
    const double lo = periodNs_ * g_cameraSync.steeringMinPeriodRatio;
    const double hi = periodNs_ * g_cameraSync.steeringMaxPeriodRatio;
    const double integral = integralNs_ + errNs;
    double d = periodNs_ - g_cameraSync.steeringProportionalGain * errNs -
               g_cameraSync.steeringIntegralGain * integral;
    if (d >= lo && d <= hi)
      integralNs_ = integral;
    else
      d = std::clamp(d, lo, hi);
    return llround(d / 1000.0);
  }

 private:
  double periodNs_ = g_cameraSync.initialFramePeriodUs * 1000.0;
  int64_t lastTsNs_ = 0;
  long good_ = 0;
  double integralNs_ = 0.0;
};

}  // namespace

void startCameraCallbacks(IMX519& cam) {
  setRgbFrameTime(cam, llround(g_cameraSync.initialFramePeriodUs));
  cam.setFrameCallback(onRgbFrame);
}

void onIrFrame(const IRFrameView& f) {
  IrFrame fr;
  fr.tsNs = int64_t(f.timestamp.tv_sec) * 1'000'000'000LL +
            int64_t(f.timestamp.tv_usec) * 1000LL;
  fr.arrivedNs = nowNs();
  fr.img = cv::Mat(int(f.height), int(f.width), CV_16UC1,
                   const_cast<uint16_t*>(f.pixels))
               .clone();
  // The Lepton driver sends each pixel with its two bytes swapped.
  for (auto it = fr.img.begin<uint16_t>(); it != fr.img.end<uint16_t>(); ++it)
    *it = uint16_t((*it >> 8) | (*it << 8));
  {
    std::lock_guard<std::mutex> lk(g_mx);
    ir_arrival_ns = fr.arrivedNs;
    if (!g_cfg.rgb || rgb_arrival_ns == 0 ||
        ir_arrival_ns - rgb_arrival_ns > g_cameraSync.pairTimeoutNs) {
      g_rgbQueue.clear();
      g_irQueue.clear();
      FramePair single;
      single.ir = std::move(fr);
      SubmitSingle(std::move(single));
      return;
    }
    g_irQueue.push_back(std::move(fr));
    while (g_irQueue.size() > g_cameraSync.irQueueMax) g_irQueue.pop_front();
  }
  g_cv.notify_one();
}

void ResetCameraPairing(CameraSensor sensor) {
  std::lock_guard lock(g_mx);
  g_irQueue.clear();
  g_rgbQueue.clear();
  if (sensor == CameraSensor::kRgb)
    rgb_arrival_ns = 0;
  else
    ir_arrival_ns = 0;
  ++pairing_generation;
  g_cv.notify_one();
}

void pairLoop(IMX519& cam) {
  PhaseLock lock;
  int64_t frameTimeUs = llround(g_cameraSync.initialFramePeriodUs);
  int inSyncRun = 0;

  std::unique_lock<std::mutex> lk(g_mx);
  last_rgb_frame = std::chrono::steady_clock::now();
  auto generation = pairing_generation;
  while (g_running && !sensor_recovery::reset_rgb) {
    g_cv.wait_for(lk, std::chrono::milliseconds(30));
    if (std::chrono::steady_clock::now() - last_rgb_frame >=
        sensor_recovery::kFrameTimeout) {
      std::cerr << "RGB: no valid frames for 5 s\n";
      return;
    }
    if (generation != pairing_generation) {
      generation = pairing_generation;
      lock = PhaseLock{};
      inSyncRun = 0;
      frameTimeUs = llround(g_cameraSync.initialFramePeriodUs);
      setRgbFrameTime(cam, frameTimeUs);
    }

    while (g_running && generation == pairing_generation &&
           !g_irQueue.empty()) {
      // Wait until an RGB frame newer than this thermal frame has arrived.
      const IrFrame& head = g_irQueue.front();
      const bool haveLater =
          !g_rgbQueue.empty() &&
          g_rgbQueue.back().tsNs >= head.tsNs + g_cameraSync.irToRgbOffsetNs;
      if (!haveLater && nowNs() - head.arrivedNs < g_cameraSync.pairTimeoutNs)
        break;

      FramePair pair;
      pair.ir = std::move(g_irQueue.front());
      g_irQueue.pop_front();

      // The RGB frame closest in time.
      int best = -1;
      int64_t bestAbs = LLONG_MAX;
      for (int i = 0; i < int(g_rgbQueue.size()); ++i) {
        const int64_t a = std::llabs(
            g_rgbQueue[i].tsNs - (pair.ir.tsNs + g_cameraSync.irToRgbOffsetNs));
        if (a < bestAbs) {
          bestAbs = a;
          best = i;
        }
      }
      if (bestAbs > g_cameraSync.pairTimeoutNs) best = -1;
      if (best >= 0) {
        pair.rgb = g_rgbQueue[best];
        g_rgbQueue.erase(g_rgbQueue.begin(), g_rgbQueue.begin() + best + 1);
      }
      lk.unlock();

      lock.addIrTimestamp(pair.ir.tsNs);
      if (best >= 0) {
        pair.errNs = double(pair.rgb.tsNs -
                            (pair.ir.tsNs + g_cameraSync.irToRgbOffsetNs));
        const bool inSync =
            std::fabs(pair.errNs) <= g_cameraSync.inSyncToleranceNs;
        inSyncRun = inSync ? inSyncRun + 1 : 0;
        pair.locked = inSyncRun >= g_cameraSync.requiredInSyncFrames;

        if (lock.ready()) {  // steer the RGB camera
          const int64_t us = lock.nextFrameTimeUs(pair.errNs);
          if (us != frameTimeUs) {
            setRgbFrameTime(cam, us);
            frameTimeUs = us;
          }
        }
        if (inSync && g_snapshot.exchange(false)) pair.snapshot = true;
        submitPair(std::move(pair));
      } else {
        inSyncRun = 0;
        SubmitSingle(std::move(pair));
      }
      lk.lock();
    }
  }
}