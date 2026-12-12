#pragma once

// Find the Lepton's /dev/videoN by its V4L2 name. The number changes between
// boots (the RGB camera's unicam node can take /dev/video0), so never hard-code
// it.

#include <filesystem>
#include <fstream>
#include <string>

inline std::string findLeptonDevice() {
  namespace fs = std::filesystem;
  std::error_code ec;
  for (const auto& e : fs::directory_iterator("/sys/class/video4linux", ec)) {
    std::ifstream f(e.path() / "name");
    std::string name;
    std::getline(f, name);
    if (name.find("Lepton") != std::string::npos ||
        name.find("lepton") != std::string::npos)
      return "/dev/" + e.path().filename().string();
  }
  return {};
}
