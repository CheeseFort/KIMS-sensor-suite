// reset_buttons.cpp - the pop-up menu shown on the LCD (see reset_buttons.hpp).
#include "reset_buttons.hpp"


#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <opencv2/imgproc.hpp>

#include "app.hpp"
#include "capture_settings.hpp"
#include "sensor_recovery.hpp"

namespace {
std::atomic<bool> g_open{false};
std::atomic<int> g_selected{kMenuRec};

struct Sensor {
  const char* name;
  std::atomic<bool>& use;       // on in the menu
  const bool& available;        // false when started with --no-...
  std::atomic<bool>& reset;     // asks its worker to restart it
};
Sensor& sensorFor(int item) {
  static Sensor rgb{"RGB", g_useRgb, g_cfg.rgb, sensor_recovery::reset_rgb};
  static Sensor ir{"IR", g_useIr, g_cfg.ir, sensor_recovery::reset_ir};
  static Sensor radar{"Radar", g_useRadar, g_cfg.radar, sensor_recovery::reset_radar};
  return item == kMenuRgb ? rgb : item == kMenuIr ? ir : radar;
}

// Tells the Lepton to recalibrate now with its shutter (FFC): the same command
// that works by hand, CCI register 0x0004 <- 0x0242 (SYS run FFC).
const char* leptonCalibrate() {  // nullptr = done, else what failed
  const int rc = std::system(
      "i2ctransfer -f -y 1 w4@0x2a 0x00 0x04 0x02 0x42 2>/dev/null || "
      "sudo -n i2ctransfer -f -y 1 w4@0x2a 0x00 0x04 0x02 0x42");
  return rc == 0 ? nullptr : "i2ctransfer failed";
}

void toggleSensor(int item) {
  Sensor& s = sensorFor(item);
  if (!s.available) {
    std::clog << s.name << ": not started (--no-...)\n";
    return;
  }
  if (s.use) {
    s.use = false;  // off: its data is no longer shown, recorded or tracked
    std::clog << s.name << ": off\n";
  } else {
    s.reset = true;  // back on: restart the sensor, then use it again
    s.use = true;
    std::clog << s.name << ": on (resetting)\n";
    // (IR: the thermal camera recalibrates when its stream restarts.)
  }
}
}  // namespace

bool MenuOpen() { return g_open; }

void MenuButtonNext() {
  if (!g_open) {
    g_selected = kMenuRec;
    g_open = true;
    return;
  }
  g_selected = (g_selected + 1) % kMenuCount;
}

void MenuButtonOk() {
  if (!g_open) {
    g_selected = kMenuRec;
    g_open = true;
    return;
  }
  switch (int(g_selected)) {
    case kMenuRec:
      toggleRecording();
      break;
    case kMenuRgb:
    case kMenuIr:
    case kMenuRadar:
      toggleSensor(g_selected);
      break;
    case kMenuCalibrate:
      std::thread([] {
        const char* err = leptonCalibrate();
        std::clog << (err ? "IR: recalibration failed\n" : "IR: recalibrated\n");
      }).detach();
      break;
    case kMenuClose:
      g_open = false;
      break;
  }
}

void DrawMenu(cv::Mat& screen, bool recording, int recordingSeconds) {
  const cv::Rect frame(0, 0, screen.cols, screen.rows);
  constexpr int kW = 250, kRowH = 44, kPad = 8;
  const int h = kMenuCount * kRowH + 2 * kPad;
  const cv::Rect panel =
      cv::Rect((screen.cols - kW) / 2, (screen.rows - h) / 2, kW, h) & frame;
  if (panel.empty()) return;
  cv::Mat roi = screen(panel);
  roi.convertTo(roi, -1, 0.25);  // dark see-through background
  cv::rectangle(screen, panel, cv::Scalar::all(255), 1, cv::LINE_AA);

  for (int i = 0; i < kMenuCount; ++i) {
    const cv::Rect row(panel.x + kPad, panel.y + kPad + i * kRowH,
                       panel.width - 2 * kPad, kRowH - 6);
    char text[48];
    cv::Scalar ink = cv::Scalar::all(255);
    if (i == kMenuRec) {
      if (recording)
        std::snprintf(text, sizeof text, "Stop REC  %d:%02d",
                      recordingSeconds / 60, recordingSeconds % 60);
      else
        std::snprintf(text, sizeof text, "Start REC");
      cv::circle(screen, {row.x + 16, row.y + row.height / 2}, 8,
                 cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
    } else if (i == kMenuClose) {
      std::snprintf(text, sizeof text, "X  Close");
    } else if (i == kMenuCalibrate) {
      std::snprintf(text, sizeof text, "Recalibrate IR");
    } else {
      const Sensor& s = sensorFor(i);
      const bool on = s.available && s.use;
      std::snprintf(text, sizeof text, "%s: %s", s.name,
                    !s.available ? "n/a" : on ? "ON" : "OFF");
      ink = !s.available ? cv::Scalar::all(140)
            : on         ? cv::Scalar(120, 255, 120)   // green
                         : cv::Scalar(90, 90, 255);    // red
    }
    const int textX = row.x + (i == kMenuRec ? 34 : 12);
    cv::putText(screen, text, {textX, row.y + row.height / 2 + 8},
                cv::FONT_HERSHEY_SIMPLEX, 0.7, ink, 2, cv::LINE_AA);
    if (i == g_selected)
      cv::rectangle(screen, row, cv::Scalar(0, 255, 255), 3, cv::LINE_AA);  // yellow
  }
}

void LeptonCalibrateSoon() {
  std::thread([] {
    // Give the stream a few seconds to settle, then recalibrate; one retry.
    for (int attempt = 0; attempt < 2; ++attempt) {
      std::this_thread::sleep_for(std::chrono::seconds(3));
      const char* err = leptonCalibrate();
      if (!err) {
        std::clog << "IR: recalibrated\n";
        return;
      }
      std::clog << "IR: recalibration failed: " << err << '\n';
    }
  }).detach();
}
