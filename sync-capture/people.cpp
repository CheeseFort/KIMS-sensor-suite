// people.cpp - see people.hpp.

#include "people.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <opencv2/imgproc.hpp>
#include <set>
#include <tuple>

namespace {

constexpr double WIN_MAJOR_S = 0.35;  // moving points used per detection step
constexpr double WIN_MINOR_S =
    1.0;                        // breathing points (sparse) are kept longer
constexpr float EPS0 = 0.35f;   // DBSCAN radius at 0 m (m) ...
constexpr float EPS_K = 0.06f;  // ... plus this much per metre of range
constexpr float MINW =
    4.0f;  // DBSCAN core: neighbour weight (strong points count 2)
constexpr float SNR_STRONG = 40.0f;  // SNR at which a point counts double
constexpr float Z_MIN = -0.4f, Z_MAX = 2.5f;  // height gate above the floor (m)
constexpr float MAX_RANGE = 8.0f;             // m
constexpr float HIGH = 0.6f;                  // strong / weak detection split
constexpr float GATE_HI = 1.2f;               // m
constexpr float GATE_LO = 0.8f;
constexpr int MIN_NEW_PTS = 4;    // points needed to start a track
constexpr int CONFIRM_RADAR = 6;  // radar hits to confirm without heat (~0.7 s)
constexpr int CONFIRM_HEAT =
    3;  // heat matches to confirm a track the radar started
// Weak radar points (fewer or weaker than a person needs on their own) start a
// hidden track. It gets a box only while the heat camera sees a
// body-temperature, person-sized blob in the same direction.
constexpr int WEAK_MIN_PTS = 1;  // radar points needed to start a hidden track
constexpr int WEAK_CONFIRM_HEAT =
    4;  // heat matches before it is shown (~0.5 s)
constexpr float WEAK_HOLD_S =
    1.5f;  // dropped this long after the heat or radar is lost
constexpr int SHOW_RADAR_ONLY =
    15;  // radar hits before a box with no heat is drawn (~1.7 s)
constexpr float BEHIND_DEG = 8.0f;
constexpr float NEW_SEP =
    0.9f;  // no new track this close to an existing one (m)
constexpr float MERGE_SEP = 0.5f;  // two tracks this close are one person (m)
constexpr float HOLD_MOVE_S = 2.0f;
constexpr float HOLD_STILL_S = 10.0f;
constexpr double HEAT_RECENT_S =
    0.6;                         // heat matched this recently = "has heat"
constexpr double STILL_S = 2.0;  // slow for this long before "breathing"
constexpr float SLOW = 0.25f;    // m/s
constexpr double STOP_HOLD_S = 5.0;
// Without the thermal camera, a WEAK track (only "breathing"-type points, never
// a strong body cluster) gets a box only once one of its radar detections has
// been this far from where it started. Chairs, walls and other static
// reflectors never do. Tracks with strong points are shown as before.
constexpr float TRAVEL_M = 0.6f;
constexpr double HEAT_KEEP_S =
    10.0;  // heat alone keeps a box at most this long after the last radar
           // point    // after someone stops, their box stays this long without
           // heat
constexpr double POSE_HOLD_S = 2.0;  // a new posture must last this long ...
constexpr double POSE_EVERY_S =
    5.0;  // ... and posture changes at most this often
constexpr float SIZE_CHANGE =
    0.35f;  // box size changes only if the new size is 35 % different
constexpr float BODY_LO_K100 =
    (273.15f + 26.0f) * 100.0f;  // clothed body can read ~26 C
constexpr float BODY_SURE_K100 =
    (273.15f + 30.0f) * 100.0f;  // always warm enough
constexpr float BODY_HI_K100 =
    (273.15f + 45.0f) * 100.0f;        // hotter = fire, not a person
constexpr float WARMER_K100 = 250.0f;  // 2.5 C above the background
constexpr float COLD_WARMER_K100 =
    300.0f;  // a body: at least 3 C above the background (no fixed minimum:
             // outdoors in the cold, clothed people read only ~10-15 C)
// A warm blob only counts as a body if it is clearly warmer than the scene:
// its hottest pixel at least BODY_PEAK_C above the background, or
// BODY_PEAK_LOW_C above it while standing out BODY_EDGE_C from its own
// surroundings. Outdoors in the cold, trees, ground, cars and smoke reach only
// ~4-10 C above the background (with ~1-2.5 C of edge), people 10-25 C.
constexpr float BODY_PEAK_K100 = 1000.0f, BODY_PEAK_LOW_K100 = 700.0f,
                BODY_EDGE_K100 = 300.0f;
// Or skin temperature itself: a peak of at least SKIN_K100 (30 C) that is at
// least SKIN_ABOVE_K100 above the background. Indoors the background is warm
// (~28-29 C) so a person is only ~8 C above it, but their skin is ~33-37 C.
// Outdoor trees, ground, cars and smoke stayed below ~20 C.
constexpr float SKIN_K100 = (273.15f + 30.0f) * 100.0f, SKIN_ABOVE_K100 = 400.0f;
// The camera and radar disagree by a few degrees at the picture's edges: a
// person this far past the edge still gets a box (cut off by the edge).
// Background this warm (as warm as skin, which reads ~33-37 C): heat can't
// pick people out. A normal warm room (the Lepton reads walls ~28-29 C) is not.
constexpr float HOT_SCENE_K100 = (273.15f + 32.0f) * 100.0f;
constexpr float EDGE_SLACK = 1.12f;
// Radar alone (no thermal): a breathing person gives points in bursts with
// gaps. Their track survives gaps this long, and after this many hits it is
// shown even if it never moved (someone already still when it starts).
constexpr float WEAK_GAP_RADAR_S = 2.0f;
constexpr float WEAK_HOLD_RADAR_S = 4.0f;
constexpr int STILL_SHOW_HITS = 30;
constexpr float FIRE_DEPTH_M = 1.0f;  // this far beyond the fire's distance = behind it
constexpr int FIRE_MARGIN_PX = 8;  // thermal pixels around anything > 45 C that never count as a body
constexpr float DOWN_TOP_M =
    0.7f;  // "down" only if the top of the heat is below this height (m)

const float kPoseH[2] = {1.75f, 0.5f};  // box size (m): standing, down
const float kPoseW[2] = {0.6f, 1.7f};

// Colours (BGR): cyan = radar only, green = radar + heat.
// Neon magenta (BGR): not one of the heat colours, so it stands out on them.
// Every line also gets a black outline.
const cv::Scalar kBox(255, 0, 255), kDark(25, 25, 25), kWhite(255, 255, 255),
    kBlack(0, 0, 0);

double sec(int64_t ns) { return double(ns) / 1e9; }

cv::Rect chip(cv::Mat& img, const std::string& txt, cv::Point org,
              const cv::Scalar& col, double scale, bool below,
              const std::vector<cv::Rect>* avoid = nullptr) {
  int base = 0;
  const int thick = std::max(1, int(scale * 1.6 + 0.5));
  const cv::Size sz =
      cv::getTextSize(txt, cv::FONT_HERSHEY_SIMPLEX, scale, thick, &base);
  const int x = std::clamp(org.x, 2, std::max(2, img.cols - sz.width - 12));
  int y0 = below ? org.y : org.y - sz.height - 8;
  // Keep clear of the status line at the top of the screen.
  const int top = int(img.rows * 0.07);
  y0 = std::clamp(y0, top, std::max(top, img.rows - sz.height - 10));
  // Two people side by side: stack the labels instead of overlapping them.
  for (int tries = 0; avoid && tries < 4; ++tries) {
    const cv::Rect me(x, y0, sz.width + 10, sz.height + 8);
    bool hit = false;
    for (const auto& o : *avoid)
      if ((o & me).area() > 0) hit = true;
    if (!hit) break;
    y0 += sz.height + 10;
  }
  const cv::Rect rc = cv::Rect(x, y0, sz.width + 10, sz.height + 8) &
                      cv::Rect(0, 0, img.cols, img.rows);
  if (rc.area() <= 0) return rc;
  cv::Mat roi = img(rc), bg(rc.size(), img.type(), col);
  cv::addWeighted(bg, 0.85, roi, 0.15, 0.0, roi);
  cv::putText(img, txt, cv::Point(x + 5, y0 + sz.height + 3),
              cv::FONT_HERSHEY_SIMPLEX, scale, kWhite, thick, cv::LINE_AA);
  return rc;
}

// Corner brackets: reads as a box but leaves the person and the scene visible.
void brackets(cv::Mat& img, const cv::Rect& b, const cv::Scalar& col, int th,
              bool dashed) {
  const int L = std::max(8, std::min(b.width, b.height) / 4);
  const cv::Point c[4] = {{b.x, b.y},
                          {b.x + b.width, b.y},
                          {b.x, b.y + b.height},
                          {b.x + b.width, b.y + b.height}};
  const int sx[4] = {1, -1, 1, -1}, sy[4] = {1, 1, -1, -1};
  const int l = dashed ? L / 2 : L;
  for (int i = 0; i < 4; ++i) {  // black outline first
    cv::line(img, c[i], c[i] + cv::Point(sx[i] * l, 0), kBlack, th + 3,
             cv::LINE_AA);
    cv::line(img, c[i], c[i] + cv::Point(0, sy[i] * l), kBlack, th + 3,
             cv::LINE_AA);
  }
  for (int i = 0; i < 4; ++i) {
    cv::line(img, c[i], c[i] + cv::Point(sx[i] * l, 0), col, th, cv::LINE_AA);
    cv::line(img, c[i], c[i] + cv::Point(0, sy[i] * l), col, th, cv::LINE_AA);
  }
}

}  // namespace

void PeopleTracker::setRadarHeight(float h) {
  std::lock_guard<std::mutex> lk(mx_);
  radarH_ = h;
}

bool PeopleTracker::hasHeat(const Track& t, int64_t ns) const {
  return t.heatNs && sec(ns - t.heatNs) < HEAT_RECENT_S;
}

bool PeopleTracker::still(const Track& t, int64_t ns) const {
  return t.slowSinceNs && sec(ns - t.slowSinceNs) > STILL_S;
}

bool PeopleTracker::thermalLive(int64_t ns) const {
  return thermalNs_ && sec(ns - thermalNs_) < 2.0;
}

bool PeopleTracker::visible(const Track& t, int64_t ns) const {
  if (t.weak)  // weak radar: with heat, or where the radar alone decides
    return t.confirmed &&
           (hasHeat(t, ns) || (radarDecidesFor(t, ns) && t.hits >= SHOW_RADAR_ONLY));
  return t.confirmed && (hasHeat(t, ns) || t.hits >= SHOW_RADAR_ONLY);
}

void PeopleTracker::updatePose(Track& t, int cand, int64_t ns) {
  if (cand != t.poseCand) {
    t.poseCand = cand;
    t.poseCandNs = ns;
  }
  if (t.poseCand != t.pose && sec(ns - t.poseCandNs) > POSE_HOLD_S &&
      sec(ns - t.poseSetNs) > POSE_EVERY_S) {
    t.pose = t.poseCand;
    t.poseSetNs = ns;
  }
}

std::vector<PeopleTracker::Det> PeopleTracker::detect() {
  const int n = int(recent_.size());
  std::vector<float> w(n), eps(n);
  for (int i = 0; i < n; ++i) {
    w[i] = 1.0f + std::clamp(recent_[i].snr / SNR_STRONG, 0.0f, 1.0f);
    eps[i] = EPS0 + EPS_K * std::hypot(recent_[i].x, recent_[i].y);
  }
  std::vector<int> lab(n, -1);  // -1 unvisited, -2 noise
  auto near = [&](int i, float& wsum) {
    std::vector<int> nb;
    wsum = 0;
    for (int j = 0; j < n; ++j)
      if (std::hypot(recent_[i].x - recent_[j].x, recent_[i].y - recent_[j].y) <
          eps[i]) {
        nb.push_back(j);
        wsum += w[j];
      }
    return nb;
  };
  int cid = 0;
  for (int i = 0; i < n; ++i) {
    if (lab[i] != -1) continue;
    float ws;
    std::vector<int> q = near(i, ws);
    if (ws < MINW) {
      lab[i] = -2;
      continue;
    }
    lab[i] = cid;
    while (!q.empty()) {
      const int j = q.back();
      q.pop_back();
      if (lab[j] == -2) lab[j] = cid;
      if (lab[j] != -1) continue;
      lab[j] = cid;
      float wj;
      const std::vector<int> nb = near(j, wj);
      if (wj >= MINW) q.insert(q.end(), nb.begin(), nb.end());
    }
    ++cid;
  }

  std::vector<Det> dets;
  for (int c = 0; c < cid; ++c) {
    std::vector<float> xs, ys, zs;
    float snr = 0, minor = 0;
    for (int i = 0; i < n; ++i)
      if (lab[i] == c) {
        xs.push_back(recent_[i].x);
        ys.push_back(recent_[i].y);
        zs.push_back(recent_[i].z);
        snr += recent_[i].snr;
        minor += recent_[i].minor ? 1.0f : 0.0f;
      }
    const size_t m = xs.size();
    std::nth_element(xs.begin(), xs.begin() + m / 2, xs.end());
    std::nth_element(ys.begin(), ys.begin() + m / 2, ys.end());
    std::nth_element(zs.begin(), zs.begin() + m / 2, zs.end());
    const float score =
        1.0f - std::exp(-float(m) / 6.0f) * std::exp(-snr / 200.0f);
    dets.push_back(
        {xs[m / 2], ys[m / 2], zs[m / 2], score, minor / float(m), int(m)});
  }

  // Weak level: the points left over above (too few for a person) are grouped
  // by distance; each group is a weak detection.
  std::vector<int> grp(n, -1);
  for (int i = 0; i < n; ++i) {
    if (lab[i] != -2 || grp[i] >= 0) continue;
    std::vector<int> members{i}, q{i};
    grp[i] = i;
    while (!q.empty()) {
      const int a = q.back();
      q.pop_back();
      for (int j = 0; j < n; ++j)
        if (lab[j] == -2 && grp[j] < 0 &&
            std::hypot(recent_[a].x - recent_[j].x,
                       recent_[a].y - recent_[j].y) < eps[a]) {
          grp[j] = i;
          members.push_back(j);
          q.push_back(j);
        }
    }
    std::vector<float> xs, ys, zs;
    float minor = 0;
    for (int j : members) {
      xs.push_back(recent_[j].x);
      ys.push_back(recent_[j].y);
      zs.push_back(recent_[j].z);
      minor += recent_[j].minor ? 1.0f : 0.0f;
    }
    const size_t m = members.size();
    std::nth_element(xs.begin(), xs.begin() + m / 2, xs.end());
    std::nth_element(ys.begin(), ys.begin() + m / 2, ys.end());
    std::nth_element(zs.begin(), zs.begin() + m / 2, zs.end());
    Det d{xs[m / 2], ys[m / 2], zs[m / 2], 0.2f, minor / float(m), int(m)};
    d.weak = true;
    dets.push_back(d);
  }
  return dets;
}

void PeopleTracker::predict(Track& t, float dt, bool recent) {
  cv::Matx44f F = cv::Matx44f::eye();
  F(0, 2) = F(1, 3) = dt;
  const float a = dt * dt / 2;  // white acceleration noise, 1 m/s^2
  cv::Matx<float, 4, 2> G(a, 0, 0, a, dt, 0, 0, dt);
  t.x = F * t.x;
  t.P = F * t.P * F.t() + G * G.t();
  if (!recent) {  // no movement seen lately: the box stays where it is
    t.x(2) = 0.0f;
    t.x(3) = 0.0f;
  }
}

void PeopleTracker::correct(Track& t, const Det& d, int64_t ns) {
  const cv::Matx<float, 2, 4> Hm(1, 0, 0, 0, 0, 1, 0, 0);
  const float sd =
      0.08f + 0.04f * std::hypot(d.x, d.y);  // farther = less precise
  const cv::Matx22f R = cv::Matx22f::eye() * (sd * sd);
  const cv::Matx21f z(d.x, d.y);
  // Only a strong radar cluster (a body) moves a confirmed person's box; weak
  // stray points just keep it alive, so they can't pull it somewhere else. (A
  // walking person's points are often mostly "breathing" type, so the point
  // type can't decide.)
  if (!t.confirmed || (d.score >= HIGH && !d.weak)) {
    const cv::Matx22f S = Hm * t.P * Hm.t() + R;
    const cv::Matx<float, 4, 2> K = t.P * Hm.t() * S.inv();
    t.x = t.x + K * (z - Hm * t.x);
    t.P = (cv::Matx44f::eye() - K * Hm) * t.P;
    t.moveNs = ns;
  }
  ++t.hits;
  t.lastNs = ns;
  if (!t.travelled && std::hypot(d.x - t.x0, d.y - t.y0) > TRAVEL_M)
    t.travelled = true;  // measured on the raw detection, not the smoothed box
  t.minor = 0.7f * t.minor + 0.3f * d.minor;
  t.z = 0.85f * t.z + 0.15f * d.z;
  if (d.score >= HIGH)
    t.weak = false;  // strong radar points now: a normal track
  // Without the thermal camera, weak radar tracks are confirmed by the radar
  // alone after SHOW_RADAR_ONLY hits (~1.7 s); with it, the heat confirms them.
  if (!t.confirmed && (!t.weak || radarDecidesFor(t, ns)) &&
      t.hits >= (t.weak ? SHOW_RADAR_ONLY : CONFIRM_RADAR)) {
    t.confirmed = true;
    t.id = nextId_++;
  }
  if (!hasHeat(t, ns) && t.z > 0.0f &&
      t.z < 2.0f)  // no heat: posture from the radar height
    updatePose(t, t.z > 0.75f ? STANDING : t.pose,
               ns);  // "down" only comes from the heat
}

void PeopleTracker::addFrame(const RadarFrame& f) {
  std::lock_guard<std::mutex> lk(mx_);
  const int64_t ns = f.tsNs;
  for (const auto& p : f.points) {
    const float zw = p.z + radarH_;  // radar z is relative to the sensor
    const float r = std::hypot(p.x, p.y);
    // Points at the fire are kept: the flames give almost none (clutter
    // removal), but someone standing at the fire does. A box from radar alone
    // in the fire's direction is still blocked in render().
    if (p.y > 0.05f && r >= 0.5f && r <= MAX_RANGE && zw > Z_MIN && zw < Z_MAX)
      recent_.push_back({ns, p.x, p.y, zw, p.snr, p.minor});
  }
  recent_.erase(std::remove_if(recent_.begin(), recent_.end(),
                               [&](const Pt& p) {
                                 return sec(ns - p.tsNs) >
                                        (p.minor ? WIN_MINOR_S : WIN_MAJOR_S);
                               }),
                recent_.end());

  const std::vector<Det> dets = detect();
  const float dt =
      lastNs_ ? std::clamp(float(ns - lastNs_) / 1e9f, 0.01f, 1.0f) : 0.115f;
  lastNs_ = ns;
  for (auto& t : tracks_) predict(t, dt, sec(ns - t.moveNs) < 0.3);

  // Greedy nearest-first matching inside a gate.
  auto match = [](const std::vector<int>& ti, const std::vector<Track>& tr,
                  const std::vector<int>& di, const std::vector<Det>& ds,
                  float gate, std::set<int>& usedT, std::set<int>& usedD) {
    std::vector<std::tuple<float, int, int>> pairs;
    for (int i : ti)
      for (int j : di)
        pairs.emplace_back(
            std::hypot(tr[i].x(0) - ds[j].x, tr[i].x(1) - ds[j].y), i, j);
    std::sort(pairs.begin(), pairs.end());
    std::vector<std::pair<int, int>> out;
    for (const auto& [c, i, j] : pairs)
      if (c < gate && !usedT.count(i) && !usedD.count(j)) {
        out.emplace_back(i, j);
        usedT.insert(i);
        usedD.insert(j);
      }
    return out;
  };

  std::vector<int> all, hi, lo;
  for (int i = 0; i < int(tracks_.size()); ++i) all.push_back(i);
  for (int j = 0; j < int(dets.size()); ++j)
    (dets[j].score >= HIGH ? hi : lo).push_back(j);

  std::set<int> usedT, usedD;
  for (const auto& [i, j] :
       match(all, tracks_, hi, dets, GATE_HI, usedT, usedD))  // stage 1
    correct(tracks_[i], dets[j], ns);
  std::vector<int> rest;
  for (int i : all)
    if (!usedT.count(i) && (tracks_[i].confirmed || tracks_[i].weak))
      rest.push_back(i);
  for (const auto& [i, j] :
       match(rest, tracks_, lo, dets, GATE_LO, usedT, usedD))  // stage 2
    correct(tracks_[i], dets[j], ns);

  for (int j = 0; j < int(dets.size()); ++j) {  // new tracks
    if (usedD.count(j)) continue;
    const Det& d = dets[j];
    const bool weak =
        d.score < HIGH;  // weak: hidden until the heat camera confirms it
    if (d.n < (weak ? WEAK_MIN_PTS : MIN_NEW_PTS)) continue;
    bool blocked = false;  // next to a track (same person) or straight behind
                           // one (reflection)
    const float bd = std::atan2(d.x, d.y), rd = std::hypot(d.x, d.y);
    for (const auto& t : tracks_) {
      if (std::hypot(t.x(0) - d.x, t.x(1) - d.y) < NEW_SEP) blocked = true;
      if (t.confirmed && rd > std::hypot(t.x(0), t.x(1)) + 0.6f &&
          d.score < 0.8f &&
          std::fabs(bd - std::atan2(t.x(0), t.x(1))) <
              BEHIND_DEG * float(CV_PI) / 180.0f)
        blocked = true;
    }
    if (blocked) continue;
    Track t;
    t.weak = weak;
    t.x = cv::Matx41f(d.x, d.y, 0, 0);
    t.x0 = d.x;
    t.y0 = d.y;
    t.P = cv::Matx44f::diag(cv::Matx41f(0.1f, 0.1f, 1.0f, 1.0f));
    t.minor = d.minor;
    t.z = d.z;
    t.lastNs = t.moveNs = ns;
    t.pose = t.poseCand = STANDING;
    t.poseSetNs = t.poseCandNs = ns;
    tracks_.push_back(t);
  }

  // Merge tracks that sit on top of each other (one person, two tracks): keep
  // the one with more hits. Only when both are being updated now.
  for (size_t i = 0; i < tracks_.size(); ++i)
    for (size_t k = i + 1; k < tracks_.size(); ++k) {
      Track &a = tracks_[i], &c = tracks_[k];
      if (a.hits < 0 || c.hits < 0) continue;
      if (sec(ns - std::max(a.lastNs, a.heatNs)) > 0.3 ||
          sec(ns - std::max(c.lastNs, c.heatNs)) > 0.3)
        continue;
      if (std::hypot(a.x(0) - c.x(0), a.x(1) - c.x(1)) < MERGE_SEP)
        (a.hits + a.heatHits >= c.hits + c.heatHits ? c : a).hits = -1;
    }

  for (auto& t : tracks_) {
    if (t.speed() < SLOW) {
      if (!t.slowSinceNs) t.slowSinceNs = ns;
    } else {
      t.slowSinceNs = 0;
      t.walkNs = ns;
    }
  }

  tracks_.erase(
      std::remove_if(
          tracks_.begin(), tracks_.end(),
          [&](const Track& t) {
            if (t.hits < 0) return true;
            if (t.confirmed && sec(ns - t.lastNs) > HEAT_KEEP_S)
              return true;  // heat alone can't keep it forever (e.g. a fire)
            const double age = sec(ns - std::max(t.lastNs, t.heatNs));
            const bool radarOnly = radarDecidesFor(t, ns);
            const double hold = t.weak ? (radarOnly ? WEAK_HOLD_RADAR_S : WEAK_HOLD_S)
                                : t.speed() < SLOW ? HOLD_STILL_S
                                                   : HOLD_MOVE_S;
            return age > (t.confirmed ? hold
                                      : (t.weak && radarOnly ? WEAK_GAP_RADAR_S : 0.5));
          }),
      tracks_.end());
}

void PeopleTracker::addThermal(const cv::Mat& ir16, int64_t ns,
                               double hfovDeg) {
  if (ir16.empty()) return;

  // Warm = at least 3 C above the background (20th percentile), or anything
  // 30-45 C. Fire (> 45 C) and a margin around it never count, so its cooler
  // edges aren't a body.
  std::vector<uint16_t> v(ir16.begin<uint16_t>(), ir16.end<uint16_t>());
  const size_t k = v.size() / 5;
  std::nth_element(v.begin(), v.begin() + k, v.end());
  // A scene as warm as a body (a hot room, heavy hot smoke): the heat can't
  // tell people from the background, so it neither confirms nor hides
  // anyone. The radar alone decides, as if there were no thermal camera.
  if (float(v[k]) >= HOT_SCENE_K100) return;
  cv::Mat fire = ir16 >= BODY_HI_K100;
  cv::dilate(
      fire, fire,
      cv::Mat::ones(2 * FIRE_MARGIN_PX + 1, 2 * FIRE_MARGIN_PX + 1, CV_8U));
  // How warm the warmest non-fire things are (99.5th percentile): the body
  // threshold sits 60 % of the way up from the background, at least 3 C.
  // Outdoors in the cold (background ~4 C, people ~12 C) that is ~9 C; indoors
  // (21 C / 32 C) ~27 C, so warm walls and ceilings don't merge with people.
  std::vector<uint16_t> nf;
  nf.reserve(v.size());
  for (int r = 0; r < ir16.rows; ++r)
    for (int c = 0; c < ir16.cols; ++c)
      if (!fire.at<uchar>(r, c)) nf.push_back(ir16.at<uint16_t>(r, c));
  float top = float(v[k]);
  if (!nf.empty()) {
    const size_t q = nf.size() * 995 / 1000;
    std::nth_element(nf.begin(), nf.begin() + q, nf.end());
    top = float(nf[q]);
  }
  const float lo = std::min(
      float(v[k]) + std::max(COLD_WARMER_K100, 0.6f * (top - float(v[k]))),
      BODY_SURE_K100);
  const cv::Mat warm = (ir16 > lo) & (ir16 < BODY_HI_K100);
  cv::Mat lab, stats, cent;
  const int nb =
      cv::connectedComponentsWithStats(warm, lab, stats, cent, 8, CV_32S);
  // A warm area that touches the fire (rising smoke, heated ground) is part of
  // the fire.
  std::vector<char> nearFire(nb, 0);
  for (int r = 0; r < lab.rows; ++r)
    for (int c = 0; c < lab.cols; ++c)
      if (fire.at<uchar>(r, c)) nearFire[lab.at<int>(r, c)] = 1;
  // Nothing straight above or below the fire counts either (heat rising off
  // it).
  cv::Mat fireCols;
  cv::reduce(fire, fireCols, 0, cv::REDUCE_MAX);
  std::vector<cv::Rect2f> blobs;
  const cv::Rect frame(0, 0, ir16.cols, ir16.rows);
  for (int c = 1; c < nb; ++c) {
    if (nearFire[c] || stats.at<int>(c, cv::CC_STAT_AREA) < 4 ||
        fireCols.at<uchar>(
            0, std::clamp(int(cent.at<double>(c, 0)), 0, ir16.cols - 1)))
      continue;
    // Clearly warmer than the scene, and than its own surroundings.
    const cv::Rect br(stats.at<int>(c, cv::CC_STAT_LEFT),
                      stats.at<int>(c, cv::CC_STAT_TOP),
                      stats.at<int>(c, cv::CC_STAT_WIDTH),
                      stats.at<int>(c, cv::CC_STAT_HEIGHT));
    double peak;
    cv::minMaxLoc(ir16(br), nullptr, &peak, nullptr, nullptr, lab(br) == c);
    const float above = float(peak) - float(v[k]);
    const bool skin = float(peak) >= SKIN_K100 && above >= SKIN_ABOVE_K100;
    if (!skin && above < BODY_PEAK_LOW_K100) continue;
    if (!skin && above < BODY_PEAK_K100) {
      const cv::Rect ring =
          cv::Rect(br.x - 6, br.y - 6, br.width + 12, br.height + 12) & frame;
      cv::Mat around = lab(ring) != c;
      if (cv::countNonZero(around) == 0) continue;
      const double edge = cv::mean(ir16(br), lab(br) == c)[0] -
                          cv::mean(ir16(ring), around)[0];
      if (edge < BODY_EDGE_K100) continue;
    }
    blobs.emplace_back(float(stats.at<int>(c, cv::CC_STAT_LEFT)),
                         float(stats.at<int>(c, cv::CC_STAT_TOP)),
                         float(stats.at<int>(c, cv::CC_STAT_WIDTH)),
                         float(stats.at<int>(c, cv::CC_STAT_HEIGHT)));
  }

  std::lock_guard<std::mutex> lk(mx_);
  thermalNs_ = ns;
  const float tanH = float(std::tan(hfovDeg * CV_PI / 360.0));
  const float fpIr = ir16.cols * 0.5f / tanH, cxIr = ir16.cols * 0.5f;

  // Directions with fire in them (plus the margin), used to tell who is
  // behind the fire.
  // The fire's distance, from the bottom of the biggest fire area (where it
  // meets the floor; the camera is about at the radar's height and level).
  fireRange_ = -1.0f;
  {
    cv::Mat hot = ir16 >= BODY_HI_K100, fl, fs, fc;
    const int nf = cv::connectedComponentsWithStats(hot, fl, fs, fc, 8, CV_32S);
    int big = 0;
    for (int c = 1; c < nf; ++c)
      if (!big || fs.at<int>(c, cv::CC_STAT_AREA) > fs.at<int>(big, cv::CC_STAT_AREA))
        big = c;
    if (big) {
      const float bottom = float(fs.at<int>(big, cv::CC_STAT_TOP) + fs.at<int>(big, cv::CC_STAT_HEIGHT));
      if (bottom > ir16.rows * 0.5f + 2.0f)
        fireRange_ = radarH_ * fpIr / (bottom - ir16.rows * 0.5f);
    }
  }
  fireDirs_.clear();
  for (int c = 0; c < ir16.cols; ++c) {
    if (!fireCols.at<uchar>(0, c)) continue;
    int e = c;
    while (e + 1 < ir16.cols && fireCols.at<uchar>(0, e + 1)) ++e;
    fireDirs_.emplace_back((c - 0.5f - cxIr) / fpIr, (e + 0.5f - cxIr) / fpIr);
    c = e;
  }

  // One blob per track, one track per blob: nearest bearing first, body-sized
  // only.
  std::vector<std::tuple<float, int, int>> pairs;
  for (int i = 0; i < int(tracks_.size()); ++i) {
    const Track& t = tracks_[i];
    const float y = t.x(1);
    if (y < 0.5f || std::fabs(t.x(0) / y) >= EDGE_SLACK * tanH) continue;
    const float ce = cxIr + t.x(0) / y * fpIr, he = 1.75f * fpIr / y;
    const float gate = std::max(
        0.9f * fpIr / y, 6.0f);  // radar direction is only good to ~5-7 deg
    for (int j = 0; j < int(blobs.size()); ++j) {
      const cv::Rect2f& b = blobs[j];
      const float dx = std::fabs(b.x + b.width / 2 - ce);
      // Lower limit: 0.2 of a standing person (0.35 = 0.6 m for weak radar
      // points), or 0.1 if as wide as a body lying down (0.8 m), so small hot
      // things like monitors, routers and PCs don't count.
      const float minH = t.weak ? 0.35f : 0.2f;
      const bool tallEnough =
          b.height > minH * he ||
          (b.height > 0.1f * he && b.width > 0.8f * fpIr / y);
      const bool size =
          tallEnough && b.height < 1.6f * he && b.width < 2.0f * fpIr / y;
      if (dx < gate && size) pairs.emplace_back(dx, i, j);
    }
  }
  std::sort(pairs.begin(), pairs.end());
  std::set<int> usedT, usedB;
  for (const auto& [d, i, j] : pairs) {
    if (usedT.count(i) || usedB.count(j)) continue;
    usedT.insert(i);
    usedB.insert(j);
    Track& t = tracks_[i];
    const cv::Rect2f& b = blobs[j];
    // The blob's bearing is a second measurement of where the person is.
    const float xb = (b.x + b.width / 2 - cxIr) / fpIr * t.x(1);
    const cv::Matx14f Hm(1, 0, 0, 0);
    const float sd = 0.1f + 0.02f * t.x(1);
    const float S = (Hm * t.P * Hm.t())(0, 0) + sd * sd;
    const cv::Matx41f K = t.P * Hm.t() * (1.0f / S);
    t.x = t.x + K * (xb - t.x(0));
    t.P = (cv::Matx44f::eye() - K * Hm) * t.P;
    t.heatNs = ns;
    ++t.heatHits;
    t.blob = b;
    if (!t.confirmed && (t.weak ? t.hits >= 2 && t.heatHits >= WEAK_CONFIRM_HEAT
                                : t.hits >= 2 && t.heatHits >= CONFIRM_HEAT)) {
      t.confirmed = true;
      t.id = nextId_++;
    }
    const float ratio =
        b.height / std::max(1.0f, b.width);  // IR pixels are square
    // Down only when the heat is only low: wide, its top near the floor, and no
    // body heat (> 1 C above the background) above it, e.g. a cooler upper
    // body.
    const float topM = radarH_ + (ir16.rows * 0.5f - b.y) / fpIr * t.x(1);
    bool heatAbove = false;
    const cv::Rect above = cv::Rect(int(b.x), int(b.y - 1.2f * fpIr / t.x(1)),
                                    int(b.width), int(1.2f * fpIr / t.x(1))) &
                           cv::Rect(0, 0, ir16.cols, ir16.rows);
    if (above.area() > 0)
      heatAbove = cv::countNonZero(ir16(above) > float(v[k]) + 100.0f) >
                  above.area() / 10;
    updatePose(t,
               ratio > 1.3f                                       ? STANDING
               : ratio < 0.75f && topM < DOWN_TOP_M && !heatAbove ? LYING
                                                                  : t.pose,
               ns);
  }
}

bool PeopleTracker::inFireDir(float x, float y) const {
  if (y < 0.5f) return false;
  for (const auto& [a, b] : fireDirs_)
    if (x / y >= a && x / y <= b) return true;
  return false;
}

bool PeopleTracker::radarDecidesFor(const Track& t, int64_t ns) const {
  if (!thermalLive(ns)) return true;  // no (useful) thermal camera
  const float x = t.x(0), y = t.x(1);
  if (!inFireDir(x, y)) return false;  // the heat camera sees them
  // In the fire's direction the heat camera is blind, so the radar decides
  // for a body that has walked (a person who came up to or past the fire)
  // and for anything clearly behind the fire. A track that never moved, at
  // or in front of the fire, is what the flames and the fire pit itself
  // give: no box.
  if (t.travelled) return true;
  return fireRange_ > 0 && std::hypot(x, y) > fireRange_ + FIRE_DEPTH_M;
}

bool PeopleTracker::behindFire(float x, float y) const {
  if (fireRange_ < 0 || y < 0.5f || std::hypot(x, y) < fireRange_ + FIRE_DEPTH_M)
    return false;
  for (const auto& [a, b] : fireDirs_)
    if (x / y >= a && x / y <= b) return true;
  return false;
}

std::vector<PeopleTracker::Target> PeopleTracker::targets(int64_t nowNs) {
  std::lock_guard<std::mutex> lk(mx_);
  std::vector<Target> out;
  for (const auto& t : tracks_)
    if (visible(t, nowNs) && sec(nowNs - std::max(t.lastNs, t.heatNs)) < 1.0)
      out.push_back({t.x(0), t.x(1), t.speed(), still(t, nowNs)});
  return out;
}

void PeopleTracker::render(cv::Mat& img, int64_t nowNs, double hfovDeg,
                           const cv::Mat& ir16, int style) {
  std::lock_guard<std::mutex> lk(mx_);
  const int W = img.cols, H = img.rows;
  const float tanH = float(std::tan(hfovDeg * CV_PI / 360.0));
  const float fp = W * 0.5f / tanH, cx = W * 0.5f, cy = H * 0.5f, h = radarH_;
  const float sx = ir16.empty() ? 1.0f : float(W) / ir16.cols;
  // Lines and labels grow with the picture, so they read the same at 640 px
  // as on a 1920 px window.
  const double k = std::max(1.0, W / 640.0);
  const int lw = int(std::lround(k));
  const double tNow = sec(nowNs);
  char b[96];
  std::vector<cv::Rect> drawn, labels;
  // Close up, a 1.75 m box would grow past the picture and its floor ring
  // off the bottom. Boxes are drawn as if the person were at least this far
  // away, so close up they keep one steady size with the ring in view.
  const float dFit = h * fp / std::max(1.0f, H * 0.93f - cy);

  for (const auto& t : tracks_) {
    if (!visible(t, nowNs)) continue;
    const float x = t.x(0), y = t.x(1);
    if (y < 0.4f) continue;
    const float u = x / y / tanH, r = std::hypot(x, y);
    const double age = sec(nowNs - std::max(t.lastNs, t.heatNs));

    if (std::fabs(u) >=
        EDGE_SLACK) {  // outside the camera view: small arrow at that edge
      if (style < 1) continue;
      const bool left = u < 0;
      const int xe = left ? 8 : W - 8, s = left ? 1 : -1, yc = H / 2;
      const cv::Point tri[3] = {
          {xe, yc}, {xe + s * 16, yc - 12}, {xe + s * 16, yc + 12}};
      cv::polylines(img, std::vector<cv::Point>(tri, tri + 3), true, kBlack, 4,
                    cv::LINE_AA);
      cv::fillConvexPoly(img, tri, 3, kBox, cv::LINE_AA);
      if (style == 1) {
        std::snprintf(b, sizeof b, "%.1f m", r);
        chip(img, b, cv::Point(left ? xe + 20 : xe - 70, yc + 16), kDark, 0.45 * k,
             true);
      }
      continue;
    }

    // Who decides: the heat camera, or the radar alone. The radar alone
    // decides with no thermal camera, in a scene too warm for heat to help,
    // and in directions the heat camera can't see through (fire, hot smoke),
    // except for still, weak radar points at the fire itself (moving flames).
    const bool radarDecides = radarDecidesFor(t, nowNs);
    if (radarDecides) {
      // The radar must still see them (a breathing person: within the gaps
      // between their bursts of points).
      if (sec(nowNs - t.lastNs) > (t.weak ? WEAK_HOLD_RADAR_S : 1.5)) continue;
      if (t.weak && !t.travelled && t.hits < STILL_SHOW_HITS)
        continue;  // weak and never moved: shown once seen for a while
    } else {
      // The heat camera can see them: a person who isn't moving needs body
      // heat there, so radar points on a cold spot (reflections) get no box.
      // Someone the heat camera confirmed who was walking keeps their box for
      // STOP_HOLD_S after stopping.
      if (t.speed() < SLOW && !hasHeat(t, nowNs) &&
          (!t.walkNs || sec(nowNs - t.walkNs) > STOP_HOLD_S || t.heatHits == 0))
        continue;
      // Still, weak radar points at the fire itself: flames.
      const bool knownPerson =
          t.heatHits > 0 && t.walkNs && sec(nowNs - t.walkNs) < STOP_HOLD_S;
      if (!knownPerson && !hasHeat(t, nowNs) && inFireDir(x, y)) continue;
    }

    // Box: size from the locked posture and the radar range; position from the
    // heat blob when there is one (it is where the person really is in the
    // picture), else from the radar position standing on the floor.
    const bool heat = hasHeat(t, nowNs) && !ir16.empty();
    // Fixed real size (1.75 m standing), held until the size on screen changes
    // by more than SIZE_CHANGE, so it doesn't keep changing. Bottom always on
    // the floor.
    const float yd = std::max(y, dFit);  // drawing distance
    const cv::Size2f want(kPoseW[t.pose] * fp / yd, kPoseH[t.pose] * fp / yd);
    Held& hs = held_[t.id];
    if (hs.size.area() <= 0 || hs.pose != t.pose ||
        std::fabs(want.height / hs.size.height - 1.0f) > SIZE_CHANGE) {
      hs.size = want;
      hs.pose = t.pose;
    }
    const float bw = hs.size.width, bh = hs.size.height;
    const cv::Point2f floor(cx + x / y * fp, cy + h / yd * fp);
    const float bcx = heat ? (t.blob.x + t.blob.width / 2) * sx : floor.x;
    const float bottom = floor.y;
    const cv::Rect2f target(bcx - bw / 2, bottom - bh, bw, bh);
    cv::Rect2f& sm = smooth_[t.id];
    if (sm.area() <= 0)
      sm = target;
    else
      // Glide, don't snap: size changes slowly, position a bit faster.
      sm = cv::Rect2f(sm.x * 0.7f + target.x * 0.3f,
                      sm.y * 0.8f + target.y * 0.2f,
                      sm.width * 0.9f + target.width * 0.1f,
                      sm.height * 0.9f + target.height * 0.1f);
    const cv::Rect dbox(cvRound(sm.x), cvRound(sm.y), cvRound(sm.width),
                        cvRound(sm.height));
    if ((dbox & cv::Rect(0, 0, W, H)).area() <= 0) continue;
    bool dup = false;  // two tracks on one body: draw it once
    for (const auto& o : drawn)
      if ((o & dbox).area() > 0.4 * std::min(o.area(), dbox.area())) dup = true;
    if (dup) continue;
    drawn.push_back(dbox);

    const bool isStill = still(t, nowNs);
    const cv::Scalar col = kBox;

    if (style < 2) {
      if (style == 1) {
        std::snprintf(b, sizeof b, "%.1f m", r);
        chip(img, b,
             cv::Point(dbox.x + dbox.width / 2 - 24, dbox.y + dbox.height + 6),
             kDark, 0.45 * k, true);
      }
      continue;
    }

    // Rings pulse slowly when the person is still.
    const double pulse =
        isStill ? 0.5 + 0.5 * std::sin(tNow * 2 * CV_PI / 3.0) : 1.0;
    auto ring = [&](cv::Point2f c, float rx) {
      const cv::Size axes(cvRound(rx * (0.85 + 0.15 * pulse)),
                          cvRound(rx * 0.28));
      cv::ellipse(img, c, axes, 0, 0, 360, kBlack, 5 * lw, cv::LINE_AA);
      cv::ellipse(img, c, axes, 0, 0, 360, col, 2 * lw, cv::LINE_AA);
      return axes;
    };
    // Waist ring: always shown (the floor is often out of view: the camera
    // sits low and people are close).
    const float waistY = t.pose == LYING ? dbox.y + dbox.height * 0.5f
                                         : dbox.y + dbox.height * 0.55f;
    const float waistRx = std::max(6.0f, t.pose == LYING ? dbox.height * 0.7f
                                                         : dbox.width * 0.6f);
    ring({dbox.x + dbox.width * 0.5f, waistY}, waistRx);
    // Floor ring under the box, only when it is in the picture and above the
    // bottom row of on-screen buttons.
    const cv::Point2f foot(dbox.x + dbox.width * 0.5f,
                           float(dbox.y + dbox.height));
    const float rx =
        std::max(6.0f, std::max(0.3f * fp / yd, dbox.width * 0.55f));
    if (foot.y + rx * 0.28f < H * 0.84f) ring(foot, rx);

    brackets(img, dbox, col, 3 * lw, age > 1.0);  // short ticks: not seen > 1 s

    // Lying down is always said; otherwise the posture, or breathing when
    // still.
    const char* label = t.pose == LYING                       ? "down"
                        : isStill && (t.minor > 0.3f || heat) ? "breathing"
                                                              : "standing";
    std::snprintf(b, sizeof b, "%.1f m  %s", r, label);  // distance + label
    labels.push_back(chip(img, b, cv::Point(dbox.x, dbox.y - 2), col * 0.3,
                          0.75 * k, false, &labels));
  }

  for (auto it = smooth_.begin(); it != smooth_.end();)
    it = std::any_of(tracks_.begin(), tracks_.end(),
                     [&](const Track& t) { return t.id == it->first; })
             ? std::next(it)
             : smooth_.erase(it);
  for (auto it = held_.begin(); it != held_.end();)
    it = std::any_of(tracks_.begin(), tracks_.end(),
                     [&](const Track& t) { return t.id == it->first; })
             ? std::next(it)
             : held_.erase(it);
}
