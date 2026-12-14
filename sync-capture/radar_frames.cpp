// Camera-relative radar frames and snapshot history for capture and replay.

#include <cmath>
#include <cstdio>
#include <deque>
#include <fstream>
#include <iomanip>

#include "app.hpp"
#include "radar.hpp"

PeopleTracker g_people;
std::atomic<int> g_radarState{0};
std::atomic<uint64_t> g_radarFrames{0};
std::atomic<bool> g_useRgb{true}, g_useIr{true}, g_useRadar{true};

namespace {

// The last 3 s of radar points, saved with snapshots.
struct TimedPoint {
  int64_t tsNs;
  RadarPoint p;
};
std::mutex g_mx;
std::deque<TimedPoint> g_points;
int64_t latest_radar_time = 0;

}  // namespace

void feedRadarFrame(const RadarFrame& f) {
  if (!g_useRadar) return;  // switched off in the menu
  RadarFrame rf = f;
  for (auto& p : rf.points)
    p.x = -p.x;  // the radar's left/right is reversed compared with the cameras
  g_people.addFrame(rf);

  std::lock_guard<std::mutex> lk(g_mx);
  latest_radar_time = f.tsNs;
  for (const auto& p : rf.points) g_points.push_back({f.tsNs, p});
  while (!g_points.empty() && f.tsNs - g_points.front().tsNs > 3'000'000'000LL)
    g_points.pop_front();
  ++g_radarFrames;
}

std::vector<RadarPoint> RecentRadarPoints(int64_t now) {
  std::lock_guard lock(g_mx);
  std::vector<RadarPoint> result;
  if (now - latest_radar_time > 1'000'000'000) return result;
  for (auto it = g_points.rbegin();
       it != g_points.rend() && it->tsNs == latest_radar_time; ++it)
    result.push_back(it->p);
  return result;
}

std::string radarText(double fps) {
  char b[48];
  switch (g_radarState.load()) {
    case 1:
      return "radar starting";
    case 2:
      std::snprintf(b, sizeof(b), "radar %.1f fps", fps);
      return b;
    case -1:
      return "no radar";
    default:
      return "radar off";
  }
}

void writeRadarCsv(const std::string& path, int64_t tNs) {
  std::ofstream f(path);
  f << "t_rel_s,x,y,z,range_m,velocity_mps,snr,type\n"
    << std::fixed << std::setprecision(3);
  std::lock_guard<std::mutex> lk(g_mx);
  for (const auto& tp : g_points) {
    if (tp.tsNs < tNs - 1'000'000'000LL)
      continue;  // only the second before the snapshot
    const RadarPoint& p = tp.p;
    f << (tp.tsNs - tNs) / 1e9 << ',' << p.x << ',' << p.y << ',' << p.z << ','
      << std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z) << ',' << p.v << ','
      << p.snr << ',' << (p.minor ? "breathing" : "moving") << '\n';
  }
}

void LoadRadarHeight(const std::string& path) {
  std::ifstream cfg(path);
  for (std::string line; std::getline(cfg, line);) {
    float x, y, height;
    if (std::sscanf(line.c_str(), "sensorPosition %f %f %f", &x, &y, &height) ==
        3)
      g_people.setRadarHeight(height);
  }
}
