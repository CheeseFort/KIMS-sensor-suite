#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Point {
  double t, x, y, z, range, velocity, snr;
};

std::vector<Point> readRadar(const fs::path& file) {
  std::ifstream in(file);
  std::string line;
  std::getline(in, line);  // CSV header

  std::vector<Point> points;

  while (std::getline(in, line)) {
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream ss(line);

    Point p{};
    std::string type;

    if (ss >> p.t >> p.x >> p.y >> p.z >> p.range >> p.velocity >> p.snr >>
        type) {
      if (std::isfinite(p.range) && std::isfinite(p.velocity))
        points.push_back(p);
    }
  }

  return points;
}

cv::Mat drawMap(const std::vector<Point>& points, const std::string& title,
                bool velocityMap) {
  constexpr int W = 900, H = 710;
  constexpr int L = 85, R = 825, T = 75, B = 615;

  cv::Mat img(H, W, CV_8UC3, cv::Scalar(28, 28, 28));

  cv::rectangle(img, {L, T}, {R, B}, cv::Scalar(45, 45, 45), -1);

  // Fixed coordinates: x = -5..5 m, y = 0..10 m
  for (int m = -5; m <= 5; ++m) {
    int x = L + cvRound((m + 5) / 10.0 * (R - L));
    cv::line(img, {x, T}, {x, B}, cv::Scalar(75, 75, 75), 1);

    cv::putText(img, std::to_string(m), {x - 8, B + 22},
                cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(210, 210, 210), 1);
  }

  for (int m = 0; m <= 10; ++m) {
    int y = B - cvRound(m / 10.0 * (B - T));
    cv::line(img, {L, y}, {R, y}, cv::Scalar(75, 75, 75), 1);

    cv::putText(img, std::to_string(m) + "m", {L - 43, y + 5},
                cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(210, 210, 210), 1);
  }

  // Plot actual radar points.
  for (const Point& p : points) {
    if (p.x < -5 || p.x > 5 || p.y < 0 || p.y > 10) continue;

    int x = L + cvRound((p.x + 5) / 10.0 * (R - L));
    int y = B - cvRound(p.y / 10.0 * (B - T));

    cv::Scalar color;

    if (!velocityMap) {
      // Near = red, far = blue.
      double f = std::clamp(p.range / 10.0, 0.0, 1.0);
      color = cv::Scalar(255 * f, 80, 255 * (1 - f));
    } else {
      // Positive = red, negative = blue, near-zero = gray.
      double f = std::clamp(std::abs(p.velocity) / 2.0, 0.0, 1.0);

      if (p.velocity > 0.1)
        color = cv::Scalar(50, 70, 100 + 155 * f);
      else if (p.velocity < -0.1)
        color = cv::Scalar(100 + 155 * f, 70, 50);
      else
        color = cv::Scalar(180, 180, 180);
    }

    cv::circle(img, {x, y}, 4, color, -1, cv::LINE_AA);
  }

  cv::putText(img, title, {85, 35}, cv::FONT_HERSHEY_SIMPLEX, 0.8,
              cv::Scalar(255, 255, 255), 2);

  cv::putText(img, "Radar X position (m)", {350, 675}, cv::FONT_HERSHEY_SIMPLEX,
              0.55, cv::Scalar(220, 220, 220), 1);

  const std::string legend =
      velocityMap ? "Blue: negative   Gray: near zero   Red: positive (m/s)"
                  : "Red: near   Blue: far   Distance from radar (m)";

  cv::putText(img, legend, {85, 695}, cv::FONT_HERSHEY_SIMPLEX, 0.42,
              cv::Scalar(220, 220, 220), 1);

  return img;
}

int main() {
  const fs::path input = "fused";
  const fs::path output = "radar_maps";

  if (!fs::exists(input)) {
    std::cerr << "Missing fused/ directory\n";
    return 1;
  }

  fs::create_directories(output);

  std::vector<fs::path> files;
  for (const auto& entry : fs::directory_iterator(input)) {
    std::string name = entry.path().filename().string();
    if (name.size() >= 10 &&
        name.compare(name.size() - 10, 10, "_radar.csv") == 0)
      files.push_back(entry.path());
  }

  std::sort(files.begin(), files.end());

  int completed = 0;

  for (const auto& file : files) {
    auto all = readRadar(file);
    if (all.empty()) continue;

    // Use the latest 0.25 seconds to reduce motion smearing.
    double latest = all.front().t;
    for (const auto& p : all) latest = std::max(latest, p.t);

    std::vector<Point> recent;
    for (const auto& p : all)
      if (p.t >= latest - 0.25) recent.push_back(p);

    std::string name = file.filename().string();
    std::string base = name.substr(0, name.size() - 10);

    cv::imwrite((output / (base + "_depth.png")).string(),
                drawMap(recent, base + " - Radar Depth", false));

    cv::imwrite((output / (base + "_velocity.png")).string(),
                drawMap(recent, base + " - Radar Velocity", true));

    std::cout << base << ": " << all.size() << " recorded points, "
              << recent.size() << " plotted\n";

    ++completed;
  }

  std::cout << "Processed " << completed
            << " recordings. Images saved in radar_maps/\n";
  return 0;
}
