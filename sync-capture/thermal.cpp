// thermal.cpp - thermal image clean-up.

#include <algorithm>
#include <opencv2/imgproc.hpp>

#include "app.hpp"

// Running average of the thermal frames. A pixel follows the new frame straight
// away if it changed by more than 1.5 C or a moving person is there, so people
// don't smear.
cv::Mat ThermalDenoise::run(const cv::Mat& ir16,
                            const std::vector<cv::Rect>& moving) {
  cv::Mat f;
  ir16.convertTo(f, CV_32F);
  if (avg_.size() != f.size()) {
    avg_ = f.clone();
  } else {
    cv::Mat k(f.size(), CV_32F, cv::Scalar(0.35));
    k.setTo(1.0, cv::abs(f - avg_) > 150.0);
    for (const auto& rc : moving) k(rc).setTo(1.0);
    avg_ += k.mul(f - avg_);
  }
  cv::Mat out;
  avg_.convertTo(out, CV_16U);
  return out;
}

// Same idea as FLIR's own contrast (AGC), which the Lepton can't do itself
// while it outputs temperatures:
//  1. Range = 0.5 % .. 99.5 % of the temperatures, at least 4 C wide, changing
//  slowly.
//  2. Histogram equalisation with clipped bins (big flat walls don't use up all
//     the grey levels), mixed 70/30 with a plain linear scale. The curve
//     changes slowly so the picture doesn't flicker.
//  3. Fine detail is taken out first and added back after, boosted, so edges
//     stay sharp.
cv::Mat ThermalContrast::run(const cv::Mat& ir16) {
  constexpr int BINS = 256;

  // 1. range
  std::vector<uint16_t> v(ir16.begin<uint16_t>(), ir16.end<uint16_t>());
  const size_t iLo = v.size() / 200, iHi = v.size() * 199 / 200;
  std::nth_element(v.begin(), v.begin() + iLo, v.end());
  double lo = v[iLo];
  std::nth_element(v.begin(), v.begin() + iHi, v.end());
  double hi = v[iHi];
  if (hi - lo < 400.0) {
    const double mid = 0.5 * (lo + hi);
    lo = mid - 200.0;
    hi = mid + 200.0;
  }
  if (curve_.empty()) {
    lo_ = lo;
    hi_ = hi;
  } else {
    lo_ += 0.2 * (lo - lo_);
    hi_ += 0.2 * (hi - hi_);
  }
  lo = lo_;
  hi = hi_;

  // 3a. split into smooth base + fine detail
  cv::Mat f, base, detail;
  ir16.convertTo(f, CV_32F);
  cv::GaussianBlur(f, base, cv::Size(), 1.5);
  detail = f - base;

  // 2. clipped histogram of the base -> curve
  cv::Mat u;  // base scaled to 0 .. BINS-1
  base.convertTo(u, CV_32F, (BINS - 1) / (hi - lo),
                 -lo * (BINS - 1) / (hi - lo));
  std::vector<float> hist(BINS, 0.0f);
  for (int y = 0; y < u.rows; ++y) {
    const float* p = u.ptr<float>(y);
    for (int x = 0; x < u.cols; ++x)
      hist[std::clamp(int(p[x] + 0.5f), 0, BINS - 1)] += 1.0f;
  }
  const float clip = 0.0175f * float(u.total());
  std::vector<float> curve(BINS);
  float sum = 0.0f;
  for (int i = 0; i < BINS; ++i) {
    sum += std::min(hist[i], clip);
    curve[i] = sum;
  }
  for (int i = 0; i < BINS; ++i)
    curve[i] =
        0.7f * curve[i] / std::max(sum, 1.0f) + 0.3f * float(i) / (BINS - 1);
  if (curve_.empty()) curve_ = curve;
  for (int i = 0; i < BINS; ++i) curve_[i] += 0.25f * (curve[i] - curve_[i]);

  // 3b. apply the curve to the base, add the detail back
  const float detailGain = 1.6f * 255.0f / float(hi - lo);
  cv::Mat ir8(ir16.size(), CV_8U);
  for (int y = 0; y < u.rows; ++y) {
    const float* p = u.ptr<float>(y);
    const float* d = detail.ptr<float>(y);
    uchar* o = ir8.ptr<uchar>(y);
    for (int x = 0; x < u.cols; ++x) {
      const float t = std::clamp(p[x], 0.0f, float(BINS - 1));
      const int i = std::min(int(t), BINS - 2);
      const float c = curve_[i] + (t - i) * (curve_[i + 1] - curve_[i]);
      o[x] = cv::saturate_cast<uchar>(c * 255.0f + d[x] * detailGain);
    }
  }
  return ir8;
}
