// radar_task.cpp - starts the radar and passes its frames to the people
// tracker.

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <thread>

#include "app.hpp"
#include "radar.hpp"
#include "sensor_recovery.hpp"

namespace {

// Software reset: GPIO16 high = radar held in reset (PCB Q1 -> S2 NRST).
void resetRadarBoard() {
  const int asserted = std::system("pinctrl set 16 op dh");
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  const int released = std::system("pinctrl set 16 op dl");
  std::this_thread::sleep_for(std::chrono::milliseconds(500));  // let it boot
  if (asserted == 0 && released == 0)
    std::clog << "Radar: reset (GPIO16)\n";
  else
    std::cerr << "Radar: GPIO16 reset unavailable; attempting serial setup\n";
}

void OnLiveFrame(const RadarFrame& frame) {
  if (!g_useRadar) return;  // switched off in the menu
  recordRadar(frame);
  feedRadarFrame(frame);
}
void RunRadarSession() {
  const auto port = Radar::findPort();
  if (port.empty()) throw std::runtime_error("device not found");
  const auto& config = g_cfg.radarCfg;
  if (!std::filesystem::exists(config))
    throw std::runtime_error("missing " + config);

  Radar radar;
  LoadRadarHeight(config);
  g_radarState = 1;
  resetRadarBoard();
  std::string error;
  if (!radar.start(port, config, OnLiveFrame, error, g_running,
                   &sensor_recovery::reset_radar)) {
    throw std::runtime_error(error);
  }
  g_radarState = 2;
  std::clog << "Radar: streaming\n";
  while (g_running && !sensor_recovery::reset_radar && radar.running()) {
    std::this_thread::sleep_for(sensor_recovery::kPollInterval);
  }
  // The session owns the reader and serial descriptor. Join before rediscovery.
}
}  // namespace

void radarMain() {
  while (g_running) {
    sensor_recovery::reset_radar = false;
    try {
      RunRadarSession();
    } catch (const std::exception& error) {
      if (g_running) std::cerr << "Radar: " << error.what() << '\n';
    }
    g_radarState = -1;
    if (g_running && !sensor_recovery::reset_radar)
      std::clog << "Radar: reconnecting in 5 s\n";
    sensor_recovery::WaitForRetry(g_running, sensor_recovery::reset_radar);
  }
}
