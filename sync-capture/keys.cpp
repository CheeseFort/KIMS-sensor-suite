// keys.cpp - keyboard (typed in the SSH terminal, no Enter) and saved settings.
//
// Keyboard shortcuts are defined in handleKey().

#include <poll.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <opencv2/core.hpp>

#include "app.hpp"

std::atomic<bool> g_snapshot{false};
std::atomic<bool> g_sweep{false};
std::atomic<int> g_overlay{2};
std::atomic<bool> g_showText{true};
const char* const kModeNames[MODE_COUNT] = {"blend", "side by side",
                                            "thermal only", "clear view"};

namespace {

std::mutex g_viewMx;
ViewSettings g_view;

termios g_oldTerm{};
std::atomic<bool> g_termRaw{false};

void saveView(const ViewSettings& v) {
  cv::FileStorage fs(g_cfg.alignFile, cv::FileStorage::WRITE);
  fs << "cx" << v.cx << "cy" << v.cy << "scale" << v.scale << "angle_deg"
     << v.angleDeg << "heat" << v.heat << "manual_focus" << int(v.manualFocus)
     << "lens_pos" << v.lensPos << "focus_bias" << v.focusBias;
  std::cout << "saved settings to " << g_cfg.alignFile << std::endl;
}

void handleKey(char c) {
  ViewSettings v = getView();
  bool focusChanged = false;
  switch (c) {
    case 'a':
      v.cx -= 2;
      break;
    case 'd':
      v.cx += 2;
      break;
    case 'w':
      v.cy -= 2;
      break;
    case 's':
      v.cy += 2;
      break;
    case 'A':
      v.cx -= 10;
      break;
    case 'D':
      v.cx += 10;
      break;
    case 'W':
      v.cy -= 10;
      break;
    case 'S':
      v.cy += 10;
      break;
    case '+':
    case '=':
      v.scale *= 1.01;
      break;
    case '-':
    case '_':
      v.scale /= 1.01;
      break;
    case '[':
      v.angleDeg -= 0.5;
      break;
    case ']':
      v.angleDeg += 0.5;
      break;
    case 'o':
      v.mode = (v.mode + 1) % MODE_COUNT;
      break;
    case ',':
      v.heat = std::max(0.1, v.heat - 0.1);
      break;
    case '.':
      v.heat = std::min(1.0, v.heat + 0.1);
      break;
    case 'f':
      v.manualFocus = !v.manualFocus;
      if (v.manualFocus && g_lensReported >= 0)
        v.lensPos = g_lensReported;  // hold the focus where it is now
      focusChanged = true;
      break;
    case 'j':
      v.manualFocus = true;
      v.lensPos = std::max(0.0, v.lensPos - 0.1);
      focusChanged = true;
      break;
    case 'k':
      v.manualFocus = true;
      v.lensPos = std::min(15.0, v.lensPos + 0.1);
      focusChanged = true;
      break;
    case 'p':
      saveView(v);
      return;
    case 'F':
      g_sweep = true;
      std::cout << "focus sweep: keep the camera still for ~15 s" << std::endl;
      return;
    case ' ':
      g_snapshot = true;
      return;
    case 'r': {
      static const char* names[] = {"off", "distance tags", "boxes"};
      g_overlay = (g_overlay + 1) % 3;
      std::cout << "radar: " << names[g_overlay] << std::endl;
      return;
    }
    case 'h':
      g_showText = !g_showText;
      return;
    case 'v':
      toggleRecording();  // same as the REC button
      return;
    case 'q':
      requestQuit();
      return;
    default:
      return;
  }
  setView(v);
  if (focusChanged) applyFocus(v);
  printView(v);
}

}  // namespace

void handleKeyPress(int key) {
  if (key >= 0 && key <= 255) handleKey(static_cast<char>(key));
}

ViewSettings getView() {
  std::lock_guard<std::mutex> lk(g_viewMx);
  return g_view;
}

void setView(const ViewSettings& v) {
  std::lock_guard<std::mutex> lk(g_viewMx);
  g_view = v;
}

bool loadView(const std::string& path) {
  if (!std::filesystem::exists(path)) return false;
  cv::FileStorage fs(path, cv::FileStorage::READ);
  if (!fs.isOpened()) return false;
  ViewSettings v;
  auto read = [&](const char* key, double& value) {
    if (!fs[key].empty()) value = double(fs[key]);
  };
  double manual = 0;
  read("cx", v.cx);
  read("cy", v.cy);
  read("scale", v.scale);
  read("angle_deg", v.angleDeg);
  read("heat", v.heat);
  read("manual_focus", manual);
  read("lens_pos", v.lensPos);
  read("focus_bias", v.focusBias);
  v.manualFocus = manual != 0;
  setView(v);
  return true;
}

void printView(const ViewSettings& v) {
  char b[200];
  std::snprintf(b, sizeof(b),
                "thermal at (%.0f, %.0f)  size %.2f  rotation %.1f | %s | "
                "detail %.1f | %s",
                v.cx, v.cy, v.scale, v.angleDeg, kModeNames[v.mode], v.heat,
                focusText(v).c_str());
  std::cout << b << std::endl;
}

void restoreTerminal() {
  if (g_termRaw.exchange(false)) tcsetattr(STDIN_FILENO, TCSANOW, &g_oldTerm);
}

// Reads single key presses from the terminal.
void keyLoop() {
  if (!isatty(STDIN_FILENO)) return;
  if (tcgetattr(STDIN_FILENO, &g_oldTerm) == 0) {
    termios t = g_oldTerm;
    t.c_lflag &= ~(ICANON | ECHO);  // no Enter needed, don't print the key
    t.c_cc[VMIN] = 1;
    t.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSANOW, &t) == 0) g_termRaw = true;
  }
  while (g_running) {
    pollfd p{STDIN_FILENO, POLLIN, 0};
    if (poll(&p, 1, 100) <= 0) continue;
    char c;
    if (read(STDIN_FILENO, &c, 1) == 1) handleKey(c);
  }
  restoreTerminal();
}
