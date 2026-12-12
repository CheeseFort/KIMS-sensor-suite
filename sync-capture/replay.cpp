// Playback shared by the hardware LCD and desktop window.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <sstream>
#include <thread>
#include <vector>

#include "app.hpp"
#include "radar.hpp"

namespace {
struct PairRec {
  int64_t t, irTs, rgbTs, err;
  bool locked;
  std::string ir, rgb;
};

bool ReadPairs(const std::string& dir, std::vector<PairRec>& pairs) {
  std::ifstream file(dir + "/frames.csv");
  if (!file) {
    std::cerr << "Replay: cannot open " << dir << "/frames.csv\n";
    return false;
  }
  std::string line;
  std::getline(file, line);  // header
  while (std::getline(file, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::stringstream row(line);
    std::string columns[8];
    for (auto& column : columns) std::getline(row, column, ',');
    if (columns[7].empty()) continue;
    try {
      pairs.push_back({std::stoll(columns[1]), std::stoll(columns[2]),
                       std::stoll(columns[3]), std::stoll(columns[4]),
                       columns[5] == "1", columns[6], columns[7]});
    } catch (const std::exception& e) {
      std::cerr << "Replay: bad frames.csv row: " << e.what() << '\n';
      return false;
    }
  }

  return true;
}

std::vector<RadarFrame> ReadRadar(const std::string& dir) {
  std::vector<RadarFrame> radar;
  std::ifstream file(dir + "/radar.csv");
  std::string line;
  while (std::getline(file, line)) {
    if (line.rfind("F,", 0) == 0) {
      RadarFrame frame;
      unsigned long long number = 0;
      long long timestamp = 0;
      if (std::sscanf(line.c_str(), "F,%lld,%llu", &timestamp, &number) == 2) {
        frame.tsNs = timestamp;
        frame.number = uint32_t(number);
        radar.push_back(std::move(frame));
      }
    } else if (line.rfind("P,", 0) == 0 && !radar.empty()) {
      RadarPoint point;
      int minor = 0;
      if (std::sscanf(line.c_str(), "P,%f,%f,%f,%f,%f,%d", &point.x, &point.y,
                      &point.z, &point.v, &point.snr, &minor) == 6) {
        point.minor = minor != 0;
        radar.back().points.push_back(point);
      }
    }
  }
  return radar;
}
void PlayFrames(const std::string& dir, ReplayDisplay output,
                const std::vector<PairRec>& pairs,
                const std::vector<RadarFrame>& radar) {
  const int64_t firstTime =
      pairs.empty()
          ? radar.front().tsNs
          : std::min(pairs.front().t,
                     radar.empty() ? pairs.front().t : radar.front().tsNs);

  // Let OpenCV create its window before feeding frames.
  if (output == ReplayDisplay::kDesktop) {
    for (int i = 0; i < 500 && g_running && !lcdOn(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if (!lcdOn() && g_running) {
      std::cerr << "Replay: desktop display did not start\n";
      requestQuit();
    }
  }

  // Playback now uses the recording's own monotonic clock.
  SetPlaybackTime(firstTime);
  std::thread fusion(fuseLoop);
  size_t pairIndex = 0, radarIndex = 0;

  while (g_running && (pairIndex < pairs.size() || radarIndex < radar.size())) {
    const bool radarNext = radarIndex < radar.size() &&
                           (pairIndex >= pairs.size() ||
                            radar[radarIndex].tsNs <= pairs[pairIndex].t);
    const int64_t due = radarNext ? radar[radarIndex].tsNs : pairs[pairIndex].t;
    FramePair pair;

    if (!radarNext) {
      const PairRec& rec = pairs[pairIndex];
      if (g_cfg.ir && rec.ir != "-")
        pair.ir.img = cv::imread(dir + "/" + rec.ir, cv::IMREAD_UNCHANGED);
      if (g_cfg.rgb && rec.rgb != "-")
        pair.rgb.img = cv::imread(dir + "/" + rec.rgb, cv::IMREAD_COLOR);
      pair.ir.tsNs = pair.ir.arrivedNs = rec.irTs;
      pair.rgb.tsNs = rec.rgbTs;
      pair.errNs = double(rec.err);
      pair.locked = rec.locked;
    }

    while (g_running && nowNs() < due)
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    if (!g_running) break;

    if (radarNext) {
      feedRadarFrame(radar[radarIndex++]);
      if (pairs.empty()) {
        pair.snapshot = g_snapshot.exchange(false);
        submitPair(std::move(pair));
      }
    } else {
      ++pairIndex;
      if (output == ReplayDisplay::kDesktop) {
        char status[64];
        std::snprintf(status, sizeof(status), "Frame %zu / %zu", pairIndex,
                      pairs.size());
        setStatusText(status);
      }

      if (g_snapshot.exchange(false)) pair.snapshot = true;
      submitPair(std::move(pair));
    }
  }

  if (g_running) {
    std::cout << "Replay: finished" << std::endl;
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
  }

  requestQuit();
  wakeFusion();
  wakeLcd();
  fusion.join();
}
}  // namespace

int runReplay(const std::string& dir, ReplayDisplay output) {
  namespace fs = std::filesystem;
  if (!fs::is_directory(dir)) {
    std::cerr << "Replay: not a recording directory: " << dir << '\n';
    return EXIT_FAILURE;
  }

  std::vector<PairRec> pairs;
  if (!ReadPairs(dir, pairs)) return EXIT_FAILURE;
  const auto radar = g_cfg.radar ? ReadRadar(dir) : std::vector<RadarFrame>{};
  if (pairs.empty() && radar.empty()) {
    std::cerr << "Replay: no recorded frames\n";
    return EXIT_FAILURE;
  }
  std::cout << "Replay: " << dir << ", " << pairs.size() << " image pairs, "
            << radar.size() << " radar frames\n";

  LoadRadarHeight(dir + "/radar.cfg");

  g_radarState = radar.empty() ? -1 : 2;
  printView(getView());
  std::thread keys(keyLoop);
  std::thread playback([&] { PlayFrames(dir, output, pairs, radar); });
  // OpenCV window creation and event processing belong on the main thread.
  lcdLoop();
  playback.join();
  keys.join();
  restoreTerminal();
  std::cout << "Stopped.\n";
  return EXIT_SUCCESS;
}
