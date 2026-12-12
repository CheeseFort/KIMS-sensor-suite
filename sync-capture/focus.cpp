// focus.cpp - RGB focus: the camera's own continuous autofocus, always on.
// Also measures the sharpness number shown in the status line.

#include "app.hpp"

#ifndef FUSE_REPLAY
#include "IMX519.hpp"
#endif

#include <cstdio>
#include <opencv2/imgproc.hpp>

namespace {

std::atomic<float> g_sharp{0.0f};  // sharpness of the middle of the RGB image

// Sharpness = how strong the edges are (variance of the Laplacian).
float sharpness(const cv::Mat& rgb) {
  if (rgb.empty()) return 0.0f;
  const cv::Rect mid(rgb.cols * 3 / 8, rgb.rows * 3 / 8, rgb.cols / 4,
                     rgb.rows / 4);
  cv::Mat g, lap;
  cv::cvtColor(rgb(mid), g, cv::COLOR_BGR2GRAY);
  cv::Laplacian(g, lap, CV_16S, 3);
  cv::Scalar mean, sd;
  cv::meanStdDev(lap, mean, sd);
  return float(sd[0] * sd[0]);
}

}  // namespace

// Keep the same focus interface in both programs. Replay has no physical lens.
void applyFocus(const ViewSettings& v) {
#ifdef FUSE_REPLAY
  (void)v;
#else
  using libcamera::ControlValue;
  namespace controls = libcamera::controls;
  if (g_cam)
    g_cam->updateControl(controls::AfMode,
                         ControlValue(int32_t(controls::AfModeContinuous)));
  (void)v;
#endif
}

void updateFocus(const cv::Mat& rgb, float) { g_sharp = sharpness(rgb); }

std::string focusText(const ViewSettings&) {
  char b[48];
  std::snprintf(b, sizeof(b), "autofocus, sharp %.0f", double(g_sharp.load()));
  return b;
}