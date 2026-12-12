// snapshot.cpp - space bar: saves the picture and the raw data behind it.
//
// In the folder "fused":
//   snap_0001_fused.jpg   the picture
//   snap_0001_rgb.png     the RGB crop, full size
//   snap_0001_ir.png      the raw thermal frame (16-bit, Kelvin x 100)
//   snap_0001_radar.csv   the radar points of the second before

#include <cstdio>
#include <filesystem>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <thread>

#include "app.hpp"

void saveSnapshot(const cv::Mat& fused, const cv::Mat& rgb, const cv::Mat& ir16,
                  int64_t tNs) {
  namespace fs = std::filesystem;
  const fs::path dir = "fused";
  fs::create_directories(dir);

  // Next free number.
  static int n = 0;
  char name[32];
  do std::snprintf(name, sizeof(name), "snap_%04d", ++n);
  while (fs::exists(dir / (std::string(name) + "_fused.jpg")));
  const std::string base = (dir / name).string();

  if (g_radarState == 2) writeRadarCsv(base + "_radar.csv", tNs);

  // Writing the big PNGs is slow, so it runs in the background.
  // The fusion thread joins the last write when it exits.
  static thread_local std::jthread writer;
  writer = std::jthread([base, fused = fused.clone(), rgb = rgb.clone(),
                         ir16 = ir16.clone()] {
    const bool ok =
        cv::imwrite(base + "_fused.jpg", fused,
                    {cv::IMWRITE_JPEG_QUALITY, 92}) &&
        (rgb.empty() || cv::imwrite(base + "_rgb.png", rgb,
                                    {cv::IMWRITE_PNG_COMPRESSION, 1})) &&
        (ir16.empty() ||
         cv::imwrite(base + "_ir.png", ir16, {cv::IMWRITE_PNG_COMPRESSION, 1}));
    std::cout << (ok ? "saved " : "could not save ") << base << std::endl;
  });
}
