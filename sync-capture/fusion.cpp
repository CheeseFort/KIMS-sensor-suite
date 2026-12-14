// fusion.cpp - the fusion thread.
//
// For each matched RGB + thermal pair:
//   1. clean the thermal image (thermal.cpp) and give it to the people tracker
//   2. set the RGB focus (focus.cpp)
//   3. line the two cameras up and build the picture (clear view or another
//   mode)
//   4. draw the radar boxes and the status line, send it to the browser
//   5. save a snapshot if the space bar was pressed

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iomanip>
#include <iostream>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "app.hpp"
#include "clearview.hpp"

namespace {

std::mutex g_mx;
std::condition_variable g_cv;
std::deque<FramePair> g_queue;
std::atomic<uint64_t> g_skipped{0};
std::mutex g_statusMx;
std::string g_extraStatus;

struct Fused {
  cv::Mat image;  // the picture, no text
  cv::Mat
      rgbCrop;  // the part of the RGB frame the thermal camera sees, full size
  cv::Point hot{-1, -1};  // hottest point, in image pixels
  double hotC = 0;
};

// Lines the thermal image up with the RGB frame and builds the picture.
// width > 0: work at this width (live view). width = 0: full size (snapshot).

// Calibrated mapping from IR image coordinates into RGB image coordinates.
// Output stays in IR coordinates, preserving the radar overlay geometry.
struct AlignmentMaps {
  cv::Mat mapX, mapY;
  cv::Size rgbSize, irSize, outputSize;
};

static void buildAlignmentMaps(AlignmentMaps& maps, cv::Size rgbSize,
                               cv::Size irSize, cv::Size outputSize) {
  const std::string extrinsicFile = g_cfg.extrinsicCalibration;
  const std::string rgbFile = g_cfg.rgbCalibration;

  cv::FileStorage fs(extrinsicFile, cv::FileStorage::READ);
  cv::FileStorage rgbFs(rgbFile, cv::FileStorage::READ);

  if (!fs.isOpened() || !rgbFs.isOpened())
    throw std::runtime_error("Cannot open RGB/IR calibration files: " +
                             extrinsicFile + " and " + rgbFile);

  cv::Mat Rm, Tm, Kir, Dir, Krgb, Drgb;
  fs["R_rgb_to_ir"] >> Rm;
  fs["T_rgb_to_ir_mm"] >> Tm;
  fs["K_ir"] >> Kir;
  fs["D_ir"] >> Dir;

  rgbFs["camera_matrix"] >> Krgb;
  rgbFs["distortion_coefficients"] >> Drgb;

  if (Rm.empty() || Tm.empty() || Kir.empty() || Dir.empty() || Krgb.empty() ||
      Drgb.empty())
    throw std::runtime_error("Incomplete RGB/IR calibration matrices");

  // RGB intrinsics calibrated at 4656 x 3496.
  // Scale to actual live image size.
  const double sx = double(rgbSize.width) / 4656.0;
  const double sy = double(rgbSize.height) / 3496.0;

  Krgb.at<double>(0, 0) *= sx;
  Krgb.at<double>(0, 2) *= sx;
  Krgb.at<double>(1, 1) *= sy;
  Krgb.at<double>(1, 2) *= sy;

  cv::Matx33d R(Rm.at<double>(0, 0), Rm.at<double>(0, 1), Rm.at<double>(0, 2),
                Rm.at<double>(1, 0), Rm.at<double>(1, 1), Rm.at<double>(1, 2),
                Rm.at<double>(2, 0), Rm.at<double>(2, 1), Rm.at<double>(2, 2));

  const cv::Matx33d Rt = R.t();

  cv::Vec3d T(Tm.at<double>(0, 0), Tm.at<double>(1, 0), Tm.at<double>(2, 0));

  // Reference depth measured along the IR camera optical axis.
  double depthMm = 3000.0;
  if (const char* env = std::getenv("KIMS_ALIGN_DEPTH_MM")) {
    const double d = std::atof(env);
    if (d >= 200.0 && d <= 20000.0) depthMm = d;
  }

  std::vector<cv::Point2f> irPixels;
  irPixels.reserve(outputSize.area());

  for (int y = 0; y < outputSize.height; ++y) {
    for (int x = 0; x < outputSize.width; ++x) {
      const float u =
          float((x + 0.5) * irSize.width / double(outputSize.width) - 0.5);
      const float v =
          float((y + 0.5) * irSize.height / double(outputSize.height) - 0.5);

      irPixels.emplace_back(u, v);
    }
  }

  // Remove IR lens distortion to obtain 3D camera rays.
  std::vector<cv::Point2f> rays;
  cv::undistortPoints(irPixels, rays, Kir, Dir);

  // Intersect each IR ray with a plane at the chosen depth,
  // then transform into RGB camera coordinates.
  std::vector<cv::Point3f> rgbPoints;
  rgbPoints.reserve(rays.size());

  for (const auto& ray : rays) {
    const cv::Vec3d pIr(ray.x * depthMm, ray.y * depthMm, depthMm);

    const cv::Vec3d pRgb = Rt * (pIr - T);
    rgbPoints.emplace_back(float(pRgb[0]), float(pRgb[1]), float(pRgb[2]));
  }

  // Apply RGB intrinsics and lens distortion.
  std::vector<cv::Point2f> projected;
  cv::projectPoints(rgbPoints, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0), Krgb,
                    Drgb, projected);

  maps.mapX.create(outputSize, CV_32FC1);
  maps.mapY.create(outputSize, CV_32FC1);

  for (int y = 0; y < outputSize.height; ++y) {
    float* mx = maps.mapX.ptr<float>(y);
    float* my = maps.mapY.ptr<float>(y);

    for (int x = 0; x < outputSize.width; ++x) {
      const int i = y * outputSize.width + x;
      mx[x] = projected[i].x;
      my[x] = projected[i].y;
    }
  }

  maps.rgbSize = rgbSize;
  maps.irSize = irSize;
  maps.outputSize = outputSize;

  std::cout << "CALIBRATED RGB-IR ALIGNMENT: depth " << depthMm << " mm, RGB "
            << rgbSize.width << "x" << rgbSize.height << ", output "
            << outputSize.width << "x" << outputSize.height << std::endl;
}

Fused fuse(const cv::Mat& rgb, const cv::Mat& ir16, const cv::Mat& ir8,
           const ViewSettings& v, ClearView& clear, int width) {
  Fused r;

  // The display is in thermal camera coordinates.
  // Use higher resolution for snapshots.
  const int outW = width > 0 ? width : rgb.cols;
  const int outH =
      std::max(1, int(std::lround(double(outW) * ir16.rows / ir16.cols)));

  const cv::Size outputSize(outW, outH);

  static AlignmentMaps liveMaps;
  static AlignmentMaps snapshotMaps;

  AlignmentMaps& maps = width > 0 ? liveMaps : snapshotMaps;

  if (maps.mapX.empty() || maps.rgbSize != rgb.size() ||
      maps.irSize != ir16.size() || maps.outputSize != outputSize) {
    buildAlignmentMaps(maps, rgb.size(), ir16.size(), outputSize);
  }

  cv::Mat alignedRgb;

  cv::remap(rgb, alignedRgb, maps.mapX, maps.mapY, cv::INTER_LINEAR,
            cv::BORDER_CONSTANT);

  r.rgbCrop = alignedRgb;

  if (v.mode == CLEAR_VIEW) {
    cv::Mat temp16, tempC;

    ir16.convertTo(temp16, CV_32F, 0.01, -273.15);

    cv::resize(temp16, tempC, outputSize, 0, 0, cv::INTER_LINEAR);

    clear.setDetail(float(v.heat));
    r.image = clear.process(alignedRgb, tempC);
  } else {
    cv::Mat thermal, thermalColor;

    cv::resize(ir8, thermal, outputSize, 0, 0, cv::INTER_LINEAR);

    cv::applyColorMap(thermal, thermalColor, heatPalette());

    if (v.mode == THERMAL_ONLY)
      r.image = thermalColor;
    else if (v.mode == SIDE_BY_SIDE)
      cv::hconcat(alignedRgb, thermalColor, r.image);
    else
      cv::addWeighted(alignedRgb, 1.0 - v.heat, thermalColor, v.heat, 0.0,
                      r.image);
  }

  double mn, mx;
  cv::Point mnLoc, mxLoc;
  cv::minMaxLoc(ir16, &mn, &mx, &mnLoc, &mxLoc);

  r.hotC = mx / 100.0 - 273.15;

  r.hot = cv::Point(
      cvRound((mxLoc.x + 0.5) * outputSize.width / double(ir16.cols) - 0.5),
      cvRound((mxLoc.y + 0.5) * outputSize.height / double(ir16.rows) - 0.5));

  return r;
}

// The picture at stream size with the status line and a cross on the hottest
// point.
cv::Mat makeDisplay(const Fused& f, const std::string& status) {
  cv::Mat disp;
  const double s = std::min(1.0, double(g_cfg.streamWidth) / f.image.cols);
  if (s < 1.0)
    cv::resize(f.image, disp, cv::Size(), s, s, cv::INTER_AREA);
  else
    disp = f.image.clone();
  if (!g_showText) return disp;

  std::string text = status;
  if (f.hot.x >= 0) {
    char b[32];
    std::snprintf(b, sizeof(b), " | max %.1f C", f.hotC);
    text += b;

    cv::drawMarker(disp, cv::Point(cvRound(f.hot.x * s), cvRound(f.hot.y * s)),
                   cv::Scalar(255, 255, 255), cv::MARKER_CROSS, 20, 2);
  }

  // Extra lines (the IP address), on every view, including thermal or RGB only.
  {
    std::lock_guard<std::mutex> lock(g_statusMx);
    text += g_extraStatus;
  }

  std::istringstream lines(text);
  std::string line;
  int y = 22;

  while (std::getline(lines, line)) {
    cv::putText(disp, line, cv::Point(8, y), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(0, 0, 0), 3, cv::LINE_AA);

    cv::putText(disp, line, cv::Point(8, y), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

    y += 22;
  }
  return disp;
}

// Radar points use camera-relative x (right) and y (forward), in metres.
cv::Mat SensorStatusView(int64_t now, bool radar_on) {
  cv::Mat view(360, 480, CV_8UC3, cv::Scalar(24, 24, 24));
  const std::string camera_status =
      std::string("RGB ") + (g_cfg.rgb ? "unavailable" : "disabled") +
      " | IR " + (g_cfg.ir ? "unavailable" : "disabled");
  const cv::Scalar white(230, 230, 230);
  cv::putText(view, camera_status, {12, 50}, cv::FONT_HERSHEY_SIMPLEX, 0.55,
              white, 1, cv::LINE_AA);
  if (!radar_on) {
    cv::putText(view, radarText(0), {12, 82}, cv::FONT_HERSHEY_SIMPLEX, 0.55,
                white, 1, cv::LINE_AA);
    return view;
  }
  for (int meters = 0; meters <= 10; meters += 2) {
    int y = 322 - 24 * meters;
    cv::line(view, {45, y}, {465, y}, {55, 55, 55});
    cv::putText(view, std::to_string(meters) + " m", {4, y},
                cv::FONT_HERSHEY_SIMPLEX, 0.4, white);
  }
  cv::line(view, {255, 82}, {255, 322}, {55, 55, 55});
  for (const auto& p : RecentRadarPoints(now)) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || std::abs(p.x) > 8.75 ||
        p.y < 0 || p.y > 10)
      continue;
    cv::circle(view, {255 + cvRound(24 * p.x), 322 - cvRound(24 * p.y)}, 3,
               {0, 210, 255}, -1);
  }
  return view;
}

void ShowPartial(const FramePair& pair, ThermalContrast& contrast,
                 int64_t now) {
  Fused f;
  std::string label;
  const bool radar_on = g_radarState == 2 && g_useRadar;
  if (!pair.ir.img.empty()) {
    label = radar_on ? "Thermal + radar" : "Thermal only";
    cv::Mat gray;
    cv::resize(
        contrast.run(pair.ir.img), gray,
        {g_cfg.streamWidth,
         std::max(1, cvRound(g_cfg.streamWidth * double(pair.ir.img.rows) /
                             pair.ir.img.cols))});
    cv::applyColorMap(gray, f.image, heatPalette());
    double maximum;
    cv::Point hottest;
    cv::minMaxLoc(pair.ir.img, nullptr, &maximum, nullptr, &hottest);
    f.hotC = maximum / 100.0 - 273.15;
    f.hot = {cvRound((hottest.x + 0.5) * gray.cols / pair.ir.img.cols - 0.5),
             cvRound((hottest.y + 0.5) * gray.rows / pair.ir.img.rows - 0.5)};
    if (radar_on) g_people.addThermal(pair.ir.img, now, kCamHfovDeg);
  } else if (!pair.rgb.img.empty()) {
    label = "RGB only";
    if (radar_on) {
      const auto returns = RecentRadarPoints(now);
      label =
          "RGB + radar | " + std::to_string(returns.size()) + " recent returns";
    }
    f.image = f.rgbCrop = pair.rgb.img;
    updateFocus(pair.rgb.img, -1);
  } else {
    label = radar_on ? "Radar only" : "No camera frames";
    f.image = SensorStatusView(now, radar_on);
  }
  cv::Mat display = makeDisplay(f, label);
  if (radar_on && !pair.ir.img.empty()) {
    g_people.render(display, now, kCamHfovDeg, pair.ir.img, g_overlay);
  } else if (radar_on && !pair.rgb.img.empty()) {
    // No thermal: radar boxes straight on the RGB picture. The RGB view is
    // wider than the Lepton's: kRgbW pixels vs 160 thermal pixels x scale.
    const double tanIr = std::tan(kCamHfovDeg * CV_PI / 360.0);
    const double rgbHfov =
        2.0 * std::atan(tanIr * kRgbW / (getView().scale * 160.0)) * 180.0 / CV_PI;
    g_people.render(display, now, rgbHfov, cv::Mat(), g_overlay);
  }
  lcdShow(display);
  recordScreen(display);
  if (pair.snapshot) saveSnapshot(f.image, f.rgbCrop, pair.ir.img, now);
}
}  // namespace

void submitPair(FramePair pair) {
  {
    std::lock_guard<std::mutex> lk(g_mx);
    if (g_queue.size() >= 2) {  // fusion is behind: drop the oldest
      g_queue.pop_front();
      ++g_skipped;
    }
    g_queue.push_back(std::move(pair));
  }
  g_cv.notify_one();
}

void wakeFusion() {
  // Synchronize with the final predicate check when no cameras are producing.
  std::lock_guard lock(g_mx);
  g_cv.notify_all();
}

static void RunFusion(bool live) {
  ThermalDenoise denoise;
  ThermalContrast contrast;
  ClearView clear;
  const float tanH = float(std::tan(kCamHfovDeg * CV_PI / 360.0));

  // For the fps numbers and the report printed every 5 s.
  uint64_t frames = 0, framesAtFps = 0, framesAtReport = 0, radarAtFps = 0;
  int64_t lastFps = nowNs(), lastReport = nowNs(), workNs = 0;
  double fps = 0.0, radarFps = 0.0, sumAbsErrMs = 0.0;

  for (;;) {
    FramePair pair;
    {
      std::unique_lock<std::mutex> lk(g_mx);
      const auto ready = [] { return !g_queue.empty() || !g_running; };
      if (live)
        g_cv.wait_for(lk, std::chrono::milliseconds(500), ready);
      else
        g_cv.wait(lk, ready);
      if (!g_running) return;
      if (!g_queue.empty()) {
        pair = std::move(g_queue.front());
        g_queue.pop_front();
      } else {
        pair.snapshot = g_snapshot.exchange(false);
      }
    }
    if (!g_useRgb) pair.rgb.img.release();  // switched off in the menu
    if (!g_useIr) pair.ir.img.release();
    recordPair(pair);  // only while recording
    const int64_t t0 = nowNs();
    if (pair.ir.img.empty() || pair.rgb.img.empty()) {
      ShowPartial(pair, contrast, t0);
      continue;
    }
    const ViewSettings v = getView();
    const bool radarOn = g_radarState == 2 && g_useRadar;

    // Where the radar's people are in the thermal image.
    std::vector<cv::Rect> moving;
    float nearestM = -1.0f;
    if (radarOn) {
      const cv::Mat& ir = pair.ir.img;
      const float fp = ir.cols * 0.5f / tanH;  // focal length in thermal pixels
      for (const auto& p : g_people.targets(t0)) {
        if (p.y < 0.5f || std::fabs(p.x / p.y) >= tanH)
          continue;  // outside the camera view
        const float range = std::hypot(p.x, p.y);
        if (nearestM < 0 || range < nearestM) nearestM = range;
        if (p.still) continue;
        const int cx = int(ir.cols * 0.5f + p.x / p.y * fp),
                  hw = std::max(2, int(0.3f * fp / p.y));
        const cv::Rect rc =
            cv::Rect(
                cv::Point(cx - hw, int(ir.rows * 0.5f - 0.8f * fp / p.y)),
                cv::Point(cx + hw, int(ir.rows * 0.5f + 1.0f * fp / p.y))) &
            cv::Rect(0, 0, ir.cols, ir.rows);
        if (rc.area() > 0) moving.push_back(rc);
      }
    }

    // 1. thermal: use the current raw frame without temporal averaging
    const cv::Mat& ir16 = pair.ir.img;
    const cv::Mat ir8 = contrast.run(ir16);
    if (radarOn) g_people.addThermal(ir16, t0, kCamHfovDeg);

    // 2. focus
    updateFocus(pair.rgb.img, nearestM);

    // 3. picture
    Fused f;
    try {
      f = fuse(pair.rgb.img, ir16, ir8, v, clear,
               pair.snapshot ? 0 : g_cfg.streamWidth);
    } catch (const std::exception& e) {
      std::cerr << "Fusion: " << e.what() << std::endl;
      requestQuit();
      return;
    }

    // 4. display
    const int64_t now = nowNs();
    ++frames;
    sumAbsErrMs += std::fabs(pair.errNs) / 1e6;
    if (now - lastFps >= 1'000'000'000LL) {
      const double secs = double(now - lastFps) / 1e9;
      const uint64_t rf = g_radarFrames;
      fps = double(frames - framesAtFps) / secs;
      radarFps = double(rf - radarAtFps) / secs;
      framesAtFps = frames;
      radarAtFps = rf;
      lastFps = now;
    }
    if (lcdOn() || recording()) {
      char status[300];
      std::snprintf(status, sizeof(status), "%.1f fps | %s | %s | %s | %s",
                    fps, pair.locked ? "in sync" : "syncing",
                    kModeNames[v.mode], focusText(v).c_str(),
                    radarText(radarFps).c_str());
      cv::Mat disp = makeDisplay(f, status);
      if (radarOn) {
        // Side by side: boxes over the RGB half only.
        cv::Mat area = v.mode == SIDE_BY_SIDE
                           ? disp(cv::Rect(0, 0, disp.cols / 2, disp.rows))
                           : disp;
        g_people.render(area, now, kCamHfovDeg, ir16, g_overlay);
      }
      lcdShow(disp);
      recordScreen(disp);
    }

    // 5. snapshot
    if (pair.snapshot)
      saveSnapshot(f.image, f.rgbCrop, pair.ir.img, pair.ir.tsNs);

    workNs += nowNs() - t0;
    if (now - lastReport >= 5'000'000'000LL) {
      const double n = double(std::max<uint64_t>(1, frames - framesAtReport));
      std::cout << std::fixed << std::setprecision(1)
                << n * 1e9 / double(now - lastReport) << " fps | "
                << (pair.locked ? "in sync" : "syncing") << ", off by "
                << std::setprecision(2) << sumAbsErrMs / n << " ms | "
                << focusText(v) << " | " << radarText(radarFps) << " | viewers "
                << g_viewers << " | skipped " << g_skipped << " | "
                << std::setprecision(0) << workNs / n / 1e6
                << " ms per frame (limit ~110)" << std::endl;
      lastReport = now;
      framesAtReport = frames;
      sumAbsErrMs = 0.0;
      workNs = 0;
    }
  }
}

void fuseLoop() { RunFusion(false); }
void LiveFuseLoop() { RunFusion(true); }

void setStatusText(const std::string& text) {
  std::lock_guard<std::mutex> lock(g_statusMx);
  g_extraStatus = text;
}