#ifndef SYNC_CAPTURE_CAPTURE_SETTINGS_HPP_
#define SYNC_CAPTURE_CAPTURE_SETTINGS_HPP_

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

// IR/RGB synchronization
//
// All timing, queue, and phase-lock controls live here. The signed offset is
// added to the IR timestamp before pairing: positive values make the IR frame
// appear later; negative values make it appear earlier. Units are nanoseconds.
//
struct CameraSyncSettings {
  int64_t irToRgbOffsetNs = -50'000'000;

  double initialFramePeriodUs = 114943.0;  // Lepton frame period (8.7 fps)
  std::size_t irQueueMax = 8;
  std::size_t rgbQueueMax = 6;
  int64_t pairTimeoutNs = 500'000'000;
  double inSyncToleranceNs = 10e6;
  int requiredInSyncFrames = 10;

  double periodMinRatio = 0.5;
  double periodMaxRatio = 1.5;
  int periodEstimateFastSamples = 20;
  double periodEstimateSlowGain = 0.02;
  int requiredPeriodSamples = 10;

  double steeringMinPeriodRatio = 0.9;
  double steeringMaxPeriodRatio = 1.1;
  double steeringProportionalGain = 0.08;
  double steeringIntegralGain = 0.002;
};

extern CameraSyncSettings g_cameraSync;

// command line

struct Settings {
  int port = 8080;        // browser stream port
  int streamWidth = 640;  // width of the live image
  bool radar = true;
  bool rgb = true;
  bool ir = true;
  bool window = false;  // --window: also show the LCD picture in a desktop window (X11 / MobaXterm)

  std::string configDir;
  std::string radarCfg;
  std::string alignFile;
  std::string extrinsicCalibration;
  std::string rgbCalibration;
};

extern Settings g_cfg;

void initializeConfigPaths();

bool SetStreamWidth(std::string_view value);
bool SetStreamPort(std::string_view value);

#endif  // SYNC_CAPTURE_CAPTURE_SETTINGS_HPP_
