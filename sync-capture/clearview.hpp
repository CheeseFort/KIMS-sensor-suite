#pragma once

// clearview.cpp - builds one picture from the RGB and thermal cameras, in the
// style of FLIR's MSX:
//
// 1. The whole thermal image is shown in heat colours (blue = coldest in view,
//    then green, yellow, orange, red, white = hottest).
// 2. The fine detail of the RGB image (edges, text, texture) is drawn on top,
// so
//    you can see what things are. Smoke is removed from the RGB first.
// 3. A temperature bar on the right shows what the colours mean.

#include <opencv2/core.hpp>

// The heat colours of the clear view (blue = cold ... white = hot), as a colour
// map for cv::applyColorMap. Used everywhere a thermal picture is shown.
const cv::Mat& heatPalette();

class ClearView {
 public:
  // rgb: the RGB crop. tempC: the thermal image in deg C, stretched to the same
  // size.
  cv::Mat process(const cv::Mat& rgb, const cv::Mat& tempC);

  // How strongly the RGB detail is drawn, 0.1 .. 1 (the , and . keys).
  void setDetail(float k) { detail_ = k; }

 private:
  cv::Mat clearLuminance(const cv::Mat& rgb);

  float detail_ = 0.6f;
  float lo_ = 0, hi_ = 0;  // temperatures at the ends of the colour scale
  bool started_ = false;
  float bestContrast_ = 0;  // for the smoke estimate
  float smoke_ = 0;         // 0 clear .. 1 thick smoke
};
