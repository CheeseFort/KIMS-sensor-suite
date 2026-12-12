// Hardware-free entry point for replaying a recorded capture on a desktop.
#include <algorithm>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>

#include "app.hpp"

std::atomic<bool> g_running{true};
std::atomic<int> g_viewers{0};
std::atomic<float> g_lensReported{-1.0f};
IMX519* g_cam = nullptr;

void requestQuit() {
  g_running = false;
  wakeFusion();
  wakeLcd();
}

static void printUsage(const char* program) {
  std::cerr << "Usage: " << program
            << " [--no-rgb] [--no-ir] [--no-radar] [--stream-width N] "
               "[--extrinsic-calibration FILE]"
               " [--rgb-calibration FILE] RECORDING_DIRECTORY\n"
            << "Example: " << program << " rec/rec_0003\n";
}

int main(int argc, char** argv) {
  g_cfg.streamWidth = 1920;
  std::string recordingDir;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--stream-width" && i + 1 < argc) {
      if (!SetStreamWidth(argv[++i])) return EXIT_FAILURE;
    } else if (arg == "--extrinsic-calibration" && i + 1 < argc) {
      g_cfg.extrinsicCalibration = argv[++i];
    } else if (arg == "--rgb-calibration" && i + 1 < argc) {
      g_cfg.rgbCalibration = argv[++i];
    } else if (arg == "--no-rgb") {
      g_cfg.rgb = false;
    } else if (arg == "--no-ir") {
      g_cfg.ir = false;
    } else if (arg == "--no-radar") {
      g_cfg.radar = false;
    } else if (arg == "--help" || arg == "-h") {
      printUsage(argv[0]);
      return EXIT_SUCCESS;
    } else if (!arg.empty() && arg[0] != '-' && recordingDir.empty()) {
      recordingDir = arg;
    } else {
      printUsage(argv[0]);
      return EXIT_FAILURE;
    }
  }

  if (recordingDir.empty()) {
    printUsage(argv[0]);
    return EXIT_FAILURE;
  }

  try {
    initializeConfigPaths();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return EXIT_FAILURE;
  }
  std::signal(SIGINT, [](int) { g_running = false; });
  std::signal(SIGTERM, [](int) { g_running = false; });

  if (!loadView(recordingDir + "/align.yml"))
    loadView(g_cfg.alignFile);  // Fall back to the installation configuration.

  return runReplay(recordingDir, ReplayDisplay::kDesktop);
}
