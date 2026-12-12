#include "reset_buttons.hpp"

#include <atomic>
#include <cstdint>
#include <iostream>
#include <opencv2/imgproc.hpp>

#include "capture_clock.hpp"
#include "capture_settings.hpp"
#include "sensor_recovery.hpp"

namespace {
struct ResetButton {
  cv::Rect bounds;
  const char* label;
  const char* disabled_label;
  const bool& enabled;
  std::atomic<bool>& request;
  std::atomic<int64_t> highlight_until{0};
};

// Leave the REC button and its expanded touch region clear on the left.
ResetButton buttons[] = {
    {{170, 274, 94, 38},
     "Reset RGB",
     "RGB off",
     g_cfg.rgb,
     sensor_recovery::reset_rgb},
    {{274, 274, 86, 38},
     "Reset IR",
     "IR off",
     g_cfg.ir,
     sensor_recovery::reset_ir},
    {{370, 274, 102, 38},
     "Reset radar",
     "Radar off",
     g_cfg.radar,
     sensor_recovery::reset_radar},
};
}  // namespace

void DrawSensorResetButtons(cv::Mat& screen) {
  const auto now = MonotonicNs();
  for (const auto& button : buttons) {
    const auto rect = button.bounds & cv::Rect(0, 0, screen.cols, screen.rows);
    if (rect.empty()) continue;
    cv::Mat area = screen(rect);
    // Darken the underlying pixels enough for the label to remain legible.
    area.convertTo(area, -1, 0.62);
    const cv::Scalar ink = !button.enabled ? cv::Scalar::all(155)
                           : now < button.highlight_until.load()
                               ? cv::Scalar(128, 255, 128)
                               : cv::Scalar::all(255);
    cv::rectangle(area, {0, 0, area.cols, area.rows}, ink, 1, cv::LINE_AA);
    const char* text = button.enabled ? button.label : button.disabled_label;
    int baseline;
    const auto size =
        cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.48, 1, &baseline);
    cv::putText(area, text,
                {(area.cols - size.width) / 2, (area.rows + size.height) / 2},
                cv::FONT_HERSHEY_SIMPLEX, 0.48, ink, 1, cv::LINE_AA);
  }
}

bool HandleSensorResetTap(cv::Point location) {
  for (auto& button : buttons) {
    if (!button.bounds.contains(location)) continue;
    if (button.enabled) {
      button.request = true;
      button.highlight_until = MonotonicNs() + 1'000'000'000;
      std::clog << button.label << " requested\n";
    }
    return true;
  }
  return false;
}
