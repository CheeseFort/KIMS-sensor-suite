#pragma once

// people.cpp - finds and follows people with the radar, and draws their boxes.
//
// 1. Detect: radar points that are close together are grouped; each group is a
//    possible person. Points below the floor or above 2.5 m are ignored.
// 2. Track: each person is followed from frame to frame with a Kalman filter,
//    which smooths the position and estimates the speed.
// 3. Heat: warm blobs in the thermal image are matched to the tracked people.
//    A matched blob keeps the box on the person even when the radar loses them,
//    and makes a new person show up faster. With no heat the radar works alone,
//    but waits longer before drawing a box, so random reflections don't get
//    one.
// 4. Posture (standing / crouching / lying down) comes from the blob's shape,
// or
//    from the height of the radar points. It only changes after 2 s, at most
//    every 5 s, so the box doesn't jump.
//
// Box colours: green = radar + heat, cyan = radar only.

#include <cmath>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "radar.hpp"

class PeopleTracker {
 public:
  void setRadarHeight(float h);
  void addFrame(const RadarFrame& f);  // radar thread
  // Every fused frame: ir16 = Lepton image of the camera view (CV_16UC1, Kelvin
  // x 100).
  void addThermal(const cv::Mat& ir16, int64_t nowNs, double hfovDeg);
  // Draw over img (horizontal FOV hfovDeg; img shows the same view as the
  // Lepton). style 0: nothing, 1: small distance tags, 2: boxes.
  void render(cv::Mat& img, int64_t nowNs, double hfovDeg, const cv::Mat& ir16,
              int style);

  // Confirmed people seen in the last second (metres), for steering the
  // cameras.
  struct Target {
    float x, y, speed;
    bool still;
  };
  std::vector<Target> targets(int64_t nowNs);

 private:
  struct Det {
    float x, y, z, score, minor;
    int n;
    bool weak = false;  // too few points for a person on its own
  };
  enum Pose { STANDING = 0, LYING = 1 };
  struct Track {
    int id = 0;
    bool weak = false;  // started from weak radar points: shown only with heat
    cv::Matx41f x;      // x, y, vx, vy
    cv::Matx44f P;
    int hits = 1;
    float minor = 0;     // share of breathing points
    float z = 1.0f;      // median point height above the floor (m)
    int64_t lastNs = 0;  // last radar update
    int64_t heatNs = 0;  // last heat match
    int heatHits = 0;
    bool confirmed = false;
    cv::Rect2f
        blob;  // matched heat blob, Lepton pixels (valid if heatNs recent)
    int pose = STANDING, poseCand = STANDING;
    int64_t poseCandNs = 0, poseSetNs = 0;
    int64_t slowSinceNs =
        0;               // moving slower than walking pace since (0 = moving)
    int64_t moveNs = 0;  // last radar update with moving points (moves the box)
    int64_t walkNs = 0;  // last time it was walking (speed above SLOW)
    float x0 = 0, y0 = 0;    // where the track started (m)
    bool travelled = false;  // a radar detection > TRAVEL_M from its start: a person, not a static reflector
    float speed() const { return std::hypot(x(2), x(3)); }
  };
  struct Pt {
    int64_t tsNs;
    float x, y, z, snr;
    bool minor;
  };

  std::vector<Det> detect();
  void predict(Track& t, float dt, bool recent);
  void correct(Track& t, const Det& d, int64_t ns);
  void updatePose(Track& t, int cand, int64_t ns);
  bool still(const Track& t, int64_t ns) const;
  bool hasHeat(const Track& t, int64_t ns) const;
  bool visible(const Track& t, int64_t ns) const;
  // True while thermal frames are arriving. Without them the radar works on
  // its own: tracks are confirmed and shown from radar points alone.
  bool thermalLive(int64_t ns) const;
  int64_t thermalNs_ = 0;  // last thermal frame given to addThermal

  std::mutex mx_;
  float radarH_ = 1.0f;
  std::vector<std::pair<float, float>> fireDirs_;
  float fireRange_ = -1.0f;  // distance to the fire (m), from where it meets the floor
  bool inFireDir(float x, float y) const;  // a direction the heat camera cannot see through
  bool radarDecidesFor(const Track& t, int64_t ns) const;
  bool behindFire(float x, float y) const;  // in the fire's direction, clearly beyond it  // directions of fire (tan of bearing, from-to)
  int64_t lastNs_ = 0;
  int nextId_ = 1;
  std::deque<Pt> recent_;
  std::vector<Track> tracks_;
  std::map<int, cv::Rect2f> smooth_;  // drawn box per ID, smoothed
  struct Held {
    cv::Size2f size;
    int pose = 0;
  };
  std::map<int, Held>
      held_;  // box size per ID, changed only when clearly different
};
