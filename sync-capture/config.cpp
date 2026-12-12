#include <algorithm>
#include <charconv>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>

#include "capture_settings.hpp"

Settings g_cfg;
CameraSyncSettings g_cameraSync;

void initializeConfigPaths() {
  namespace fs = std::filesystem;
  const fs::path config =
      fs::read_symlink("/proc/self/exe").parent_path() / "config";
  if (g_cfg.rgb && g_cfg.ir && !fs::is_directory(config)) {
    throw std::runtime_error("Configuration directory not found: " +
                             config.string());
  }
  g_cfg.configDir = config.string();
  g_cfg.alignFile = (config / "align.yml").string();
  if (g_cfg.radarCfg.empty())
    g_cfg.radarCfg = (config / "iwrl6432_still_far.cfg").string();
  if (g_cfg.extrinsicCalibration.empty())
    g_cfg.extrinsicCalibration = (config / "candidate_rgb_to_ir.yml").string();
  if (g_cfg.rgbCalibration.empty())
    g_cfg.rgbCalibration = (config / "rgb_calibration_170cm.yml").string();
}

namespace {
std::optional<int> ParsePositiveInteger(std::string_view input) {
  int value = 0;
  const char* end = input.data() + input.size();
  const auto result = std::from_chars(input.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end || value < 1)
    return std::nullopt;
  return value;
}
}  // namespace

bool SetStreamWidth(std::string_view input) {
  const auto value = ParsePositiveInteger(input);
  if (!value) {
    std::cerr << "--stream-width requires a positive integer\n";
    return false;
  }
  g_cfg.streamWidth = std::max(160, *value);
  return true;
}

bool SetStreamPort(std::string_view input) {
  const auto value = ParsePositiveInteger(input);
  if (!value || *value > 65535) {
    std::cerr << "--port requires an integer from 1 to 65535\n";
    return false;
  }
  g_cfg.port = *value;
  return true;
}
