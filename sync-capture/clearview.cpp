// clearview.cpp - see clearview.hpp.

#include "clearview.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <opencv2/imgproc.hpp>
#include <vector>

namespace {

constexpr float T_MIN =
    0.2f;  // limit on smoke removal, so noise isn't blown up
constexpr float MIN_SPAN_C =
    6.0f;  // the colour scale covers at least this many degrees

cv::Mat boxf(const cv::Mat& x, int r) {
  cv::Mat y;
  cv::boxFilter(x, y, CV_32F, cv::Size(2 * r + 1, 2 * r + 1));
  return y;
}

// Guided filter (He et al.): smooths p but keeps the edges of the guide image
// I.
cv::Mat guided(const cv::Mat& I, const cv::Mat& p, int r, float eps) {
  const cv::Mat mI = boxf(I, r), mp = boxf(p, r);
  const cv::Mat a =
      (boxf(I.mul(p), r) - mI.mul(mp)) / (boxf(I.mul(I), r) - mI.mul(mI) + eps);
  const cv::Mat b = mp - a.mul(mI);
  return boxf(a, r).mul(I) + boxf(b, r);
}

// Heat palette: cold -> hot = dark blue, blue, cyan, green, yellow, orange,
// red, white.
const cv::Mat& palette() {
  static cv::Mat lut;
  if (lut.empty()) {
    const float stops[][4] = {// position, B, G, R
                              {0.00f, 90, 0, 20},   {0.16f, 255, 60, 0},
                              {0.33f, 255, 220, 0}, {0.48f, 60, 220, 40},
                              {0.62f, 0, 240, 255}, {0.76f, 0, 140, 255},
                              {0.90f, 30, 20, 240}, {1.00f, 255, 255, 255}};
    lut.create(256, 1, CV_8UC3);
    for (int i = 0; i < 256; ++i) {
      const float u = i / 255.0f;
      int k = 0;
      while (k < 6 && u > stops[k + 1][0]) ++k;
      const float f = (u - stops[k][0]) / (stops[k + 1][0] - stops[k][0]);
      cv::Vec3b& c = lut.at<cv::Vec3b>(i);
      for (int j = 0; j < 3; ++j)
        c[j] = cv::saturate_cast<uchar>(
            stops[k][j + 1] + f * (stops[k + 1][j + 1] - stops[k][j + 1]));
    }
  }
  return lut;
}

}  // namespace

const cv::Mat& heatPalette() { return palette(); }

// The RGB image's brightness with the smoke taken out ("dark channel" method):
// in smoke every pixel is washed toward the smoke colour; the darkest colour
// channel nearby tells how much, and that amount is removed.
cv::Mat ClearView::clearLuminance(const cv::Mat& rgb) {
  const cv::Size full = rgb.size(),
                 small(std::max(8, rgb.cols / 4), std::max(8, rgb.rows / 4));
  cv::Mat gray, s8, s, gs;
  cv::cvtColor(rgb, gray, cv::COLOR_BGR2GRAY);
  cv::resize(rgb, s8, small, 0, 0, cv::INTER_AREA);
  s8.convertTo(s, CV_32FC3, 1.0 / 255);
  cv::resize(gray, gs, small, 0, 0, cv::INTER_AREA);
  gs.convertTo(gs, CV_32F, 1.0 / 255);

  // How smoky is it? Contrast now compared with the best contrast seen lately.
  cv::Scalar mean, sd;
  cv::meanStdDev(gs, mean, sd);
  const float contrast = float(sd[0]);
  bestContrast_ = std::max(contrast, bestContrast_ * 0.995f);
  const float now = std::clamp(
      (1.0f - contrast / std::max(bestContrast_, 1e-3f)) / 0.6f, 0.0f, 1.0f);
  smoke_ = smoke_ * 0.8f + now * 0.2f;
  if (smoke_ < 0.03f) return gray;  // clear air: nothing to remove

  // Smoke brightness = the brightest of the "darkest channel" pixels.
  std::vector<cv::Mat> ch;
  cv::split(s, ch);
  cv::Mat dark;
  cv::min(ch[0], ch[1], dark);
  cv::min(dark, ch[2], dark);
  cv::erode(dark, dark,
            cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));
  double dmax;
  cv::minMaxLoc(dark, nullptr, &dmax);
  const float A = std::clamp(float(dmax), 0.5f, 1.0f);

  // How much of the real scene gets through (1 = all), edges kept sharp, full
  // size.
  cv::Mat t = guided(gs, 1.0 - 0.9 * dark / A, 6, 1e-3f);
  t = 1.0 - smoke_ * (1.0 - t);
  cv::max(t, T_MIN, t);
  cv::resize(t, t, full, 0, 0, cv::INTER_LINEAR);

  cv::Mat g, out;
  gray.convertTo(g, CV_32F);
  cv::Mat((g - 255.0f * A) / t + 255.0f * A).convertTo(out, CV_8U);
  return out;
}

cv::Mat ClearView::process(const cv::Mat& rgb, const cv::Mat& tempC) {
  const int W = rgb.cols, H = rgb.rows;

  // ---- 1. colour scale: coldest .. hottest in view, changing slowly ---------
  cv::Mat tiny;
  cv::resize(tempC, tiny, cv::Size(80, 60), 0, 0, cv::INTER_AREA);
  std::vector<float> v(tiny.begin<float>(), tiny.end<float>());
  std::sort(v.begin(), v.end());
  float lo = v[v.size() / 100], hi = v[v.size() * 99 / 100];
  if (hi - lo < MIN_SPAN_C) {
    const float mid = 0.5f * (lo + hi);
    lo = mid - MIN_SPAN_C / 2;
    hi = mid + MIN_SPAN_C / 2;
  }
  if (!started_) {
    lo_ = lo;
    hi_ = hi;
    started_ = true;
  } else {
    lo_ += 0.15f * (lo - lo_);
    hi_ += 0.15f * (hi - hi_);
  }

  // ---- 2. thermal picture in heat colours
  // ------------------------------------
  cv::Mat t8, heat;
  tempC.convertTo(t8, CV_8U, 255.0 / (hi_ - lo_), -lo_ * 255.0 / (hi_ - lo_));
  cv::GaussianBlur(t8, t8, cv::Size(), 1.5);  // hide the Lepton's big pixels
  cv::applyColorMap(t8, heat, palette());

  // ---- 3. RGB detail drawn on top (like FLIR's MSX)
  // --------------------------- Fine detail = RGB brightness minus a blurred
  // copy of itself. Adding it to the thermal picture's brightness draws edges,
  // text and texture over the heat colours without changing the colours.
  cv::Mat y8 = clearLuminance(rgb), Yv;
  cv::createCLAHE(2.0, cv::Size(8, 8))->apply(y8, y8);
  y8.convertTo(Yv, CV_32F);
  const int r = std::max(2, W / 160);
  const cv::Mat detail = Yv - boxf(Yv, r);

  cv::Mat ycc;
  cv::cvtColor(heat, ycc, cv::COLOR_BGR2YCrCb);
  std::vector<cv::Mat> yc;
  cv::split(ycc, yc);
  cv::Mat Y;
  yc[0].convertTo(Y, CV_32F);
  cv::Mat(Y + detail * (4.0f * detail_)).convertTo(yc[0], CV_8U);
  cv::merge(yc, ycc);
  cv::Mat out;
  cv::cvtColor(ycc, out, cv::COLOR_YCrCb2BGR);

  // ---- 4. temperature bar on the right
  // ----------------------------------------
  const int bw = std::max(8, W / 50), bh = H / 2, bx = W - bw - 10,
            by = (H - bh) / 2;
  cv::Mat ramp(bh, 1, CV_8U), bar;
  for (int i = 0; i < bh; ++i)
    ramp.at<uchar>(i) = uchar(255 - 255 * i / (bh - 1));
  cv::applyColorMap(ramp, bar, palette());
  cv::Mat barArea = out(cv::Rect(bx, by, bw, bh));
  cv::resize(bar, barArea, barArea.size(), 0, 0, cv::INTER_NEAREST);
  cv::rectangle(out, cv::Rect(bx - 1, by - 1, bw + 2, bh + 2),
                cv::Scalar(255, 255, 255), 1);
  const double fs = std::max(0.4, W / 1300.0);
  auto label = [&](float c, int y) {
    char b[16];
    std::snprintf(b, sizeof(b), "%.0f C", c);
    const cv::Size sz =
        cv::getTextSize(b, cv::FONT_HERSHEY_SIMPLEX, fs, 1, nullptr);
    const cv::Point at(W - sz.width - 8, y);
    cv::putText(out, b, at, cv::FONT_HERSHEY_SIMPLEX, fs, cv::Scalar(0, 0, 0),
                3, cv::LINE_AA);
    cv::putText(out, b, at, cv::FONT_HERSHEY_SIMPLEX, fs,
                cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  };
  label(hi_, by - 8);
  label(lo_, by + bh + int(22 * fs / 0.5));
  return out;
}
