// main.cpp - fuse_capture: live RGB + thermal + radar for the firefighter
// sensor head.
//
// Starts the cameras, the radar and the worker threads, then matches frames in
// time (cameras.cpp) until you press q. See app.hpp for what each file does and
// keys.cpp for the keys.
//
// Usage: ./fuse_capture [--port N] [--stream-width N] [--radar-cfg FILE]
// [--no-radar] [--no-rgb] [--no-ir] [--window]

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/in.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

#include "FLIRLepton35.hpp"
#include "IMX519.hpp"
#include "reset_buttons.hpp"
#include "app.hpp"
#include "lepton_find.hpp"
#include "sensor_recovery.hpp"

std::atomic<bool> g_running{true};
IMX519* g_cam = nullptr;

static std::string
    g_replayDir;  // ./fuse_capture rec/rec_0001 = replay that recording

void requestQuit() { g_running = false; }

static bool parseArgs(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const char* value = i + 1 < argc ? argv[i + 1] : nullptr;
    if (a == "--port" && value) {
      if (!SetStreamPort(argv[++i])) return false;
    } else if (a == "--stream-width" && value) {
      if (!SetStreamWidth(argv[++i])) return false;
    } else if (a == "--radar-cfg" && value)
      g_cfg.radarCfg = argv[++i];
    else if (a == "--no-rgb")
      g_cfg.rgb = false;
    else if (a == "--no-ir")
      g_cfg.ir = false;
    else if (a == "--no-radar")
      g_cfg.radar = false;
    else if (a == "--window")
      g_cfg.window = true;
    else if (std::filesystem::is_directory(a))
      g_replayDir = a;
    else {
      std::cerr
          << "Usage: fuse_capture [options]\n"
             "  --port N            browser port (default 8080)\n"
             "  --stream-width N    width of the live image (default 640)\n"
             "  --radar-cfg FILE    radar config (default "
             "iwrl6432_still_far.cfg)\n"
             "  --no-radar          disable radar acquisition\n"
             "  --no-rgb            disable RGB acquisition\n"
             "  --no-ir             disable thermal acquisition\n"
             "  --window            also show the screen in a window (ssh -X /\n"
             "                      MobaXterm)\n";
      return false;
    }
  }
  return true;
}

static std::string getLocalIp() {
  ifaddrs* interfaces = nullptr;
  if (getifaddrs(&interfaces) != 0) return "Unavailable";

  std::string ip = "Unavailable";

  for (ifaddrs* i = interfaces; i; i = i->ifa_next) {
    if (!i->ifa_addr || i->ifa_addr->sa_family != AF_INET) continue;

    char address[INET_ADDRSTRLEN];
    auto* addr = reinterpret_cast<sockaddr_in*>(i->ifa_addr);

    if (!inet_ntop(AF_INET, &addr->sin_addr, address, sizeof(address)))
      continue;

    // Skip 127.x (this Pi only) and 169.254.x (no network yet); prefer Wi-Fi /
    // Ethernet over anything else (e.g. a USB network).
    if (std::strncmp(address, "127.", 4) == 0 || std::strncmp(address, "169.254.", 8) == 0)
      continue;
    const bool main = std::strncmp(i->ifa_name, "wlan", 4) == 0 || std::strncmp(i->ifa_name, "eth", 3) == 0;
    if (ip == "Unavailable" || main) ip = address;
    if (main) break;
  }

  freeifaddrs(interfaces);
  return ip;
}

static void statusUpdateLoop() {
  while (g_running) {
    const std::string ip = getLocalIp();
    setStatusText("\nIP: " + ip);

    // Refresh every 30 seconds; every 3 s while there is no network yet (at boot
    // the program usually starts before Wi-Fi is connected).
    const int wait = ip == "Unavailable" ? 3 : 30;
    for (int i = 0; i < wait && g_running; ++i)
      std::this_thread::sleep_for(std::chrono::seconds(1));
  }
}

namespace {
void ThermalLoop() {
  while (g_running) {
    sensor_recovery::reset_ir = false;
    bool opened = false;
    try {
      const auto device = findLeptonDevice();
      if (device.empty()) throw std::runtime_error("device not found");
      FLIRLepton35 camera(device.c_str());
      opened = true;
      ResetCameraPairing(CameraSensor::kIr);
      std::clog << "Thermal: streaming from " << device << '\n';
      LeptonCalibrateSoon();  // fresh shutter calibration for this stream
      camera.run(onIrFrame, g_running, &sensor_recovery::reset_ir);
    } catch (const std::exception& error) {
      std::cerr << "Thermal: " << error.what() << "; retrying in 5 s\n";
    }
    if (opened) ResetCameraPairing(CameraSensor::kIr);
    sensor_recovery::WaitForRetry(g_running, sensor_recovery::reset_ir);
  }
}

void RgbLoop(IMX519& camera) {
  while (g_running) {
    sensor_recovery::reset_rgb = false;
    try {
      if (camera.configure() == 0) {
        ResetCameraPairing(CameraSensor::kRgb);
        startCameraCallbacks(camera);
        applyFocus(getView());
        if (camera.beginCapture() == 0) {
          std::clog << "RGB: capture started\n";
          pairLoop(camera);
        }
      }
    } catch (const std::exception& error) {
      std::cerr << "RGB: " << error.what() << '\n';
    }
    camera.cleanup();
    ResetCameraPairing(CameraSensor::kRgb);
    g_lensReported = -1.0f;
    if (g_running && !sensor_recovery::reset_rgb)
      std::clog << "RGB: reconnecting in 5 s\n";
    sensor_recovery::WaitForRetry(g_running, sensor_recovery::reset_rgb);
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (!parseArgs(argc, argv)) return EXIT_FAILURE;
  std::signal(SIGINT, [](int) { requestQuit(); });
  std::signal(SIGTERM, [](int) { requestQuit(); });
  std::signal(SIGPIPE, SIG_IGN);  // a browser closing must not stop the program

  try {
    initializeConfigPaths();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return EXIT_FAILURE;
  }
  if (loadView(g_cfg.alignFile))
    std::cout << "Loaded settings from align.yml\n";
  if (!g_replayDir.empty()) {
    DisableRecordingForReplay();
    return runReplay(g_replayDir, ReplayDisplay::kHardware);
  }

  IMX519 cam;
  g_cam = &cam;  // Stable until all users of the camera controls have joined.
  cam.setStreamSize(kRgbW, kRgbH);
  std::thread irThread;
  if (g_cfg.ir) irThread = std::thread(ThermalLoop);
  std::thread fusion(LiveFuseLoop);
  std::thread lcd(lcdLoop);  // the picture goes to the LCD only (no website)
  std::thread window;
  if (g_cfg.window) window = std::thread(windowLoop);  // copy of the LCD on the desktop
  std::thread buttons(buttonLoop);  // UP / OK / DOWN push buttons
  std::thread status(statusUpdateLoop);
  std::thread radar;
  if (g_cfg.radar) radar = std::thread(radarMain);
  std::thread keys(keyLoop);

  std::cout << "Keys: w a s d move | + - size | [ ] rotate | , . "
               "detail | f j k focus | F focus sweep\n"
               "      r radar boxes | h hide text | p save settings | space "
               "snapshot | q quit\n";
  printView(getView());

  if (g_cfg.rgb)
    RgbLoop(cam);
  else
    while (g_running)
      std::this_thread::sleep_for(sensor_recovery::kPollInterval);
  stopRecordingAtExit();

  // Shutdown.
  requestQuit();
  wakeFusion();
  wakeLcd();
  keys.join();
  restoreTerminal();
  fusion.join();
  lcd.join();
  if (window.joinable()) window.join();
  buttons.join();
  status.join();
  if (radar.joinable()) radar.join();
  if (irThread.joinable()) irThread.join();
  g_cam = nullptr;
  std::cout << "\nStopped.\n";
  return EXIT_SUCCESS;
}
