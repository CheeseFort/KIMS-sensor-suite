#pragma once

// Shared settings and state, and what each .cpp file provides.
//
//   main.cpp        live start-up, command line, shutdown
//   replay_main.cpp desktop replay start-up and shutdown
//   cameras.cpp     camera frames in, time matching, RGB steering
//   thermal.cpp     thermal image: noise filter and 16-bit -> 8-bit contrast
//   fusion.cpp      fusion thread: lines the cameras up, builds the image
//   clearview.cpp   the picture: thermal in heat colours + RGB detail on top
//   focus.cpp       continuous RGB autofocus and sharpness
//   people.cpp      radar people tracking and the boxes
//   radar.cpp       talks to the radar board
//   radar_task.cpp  starts the hardware radar
//   radar_frames.cpp tracks recent points from live and recorded radar
//   stream.cpp      browser stream
//   keys.cpp        keyboard, saved settings (align.yml)
//   snapshot.cpp    saves a snapshot (space bar)

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "capture_clock.hpp"
#include "capture_settings.hpp"
#include "people.hpp"

class IMX519;

// fixed numbers

constexpr unsigned kRgbW = 2328, kRgbH = 1748;  // RGB camera, full view
constexpr double kCamHfovDeg = 57.0;  // width of the fused view (the Lepton's)

// settings changed by keys (saved in align.yml)

enum Mode { BLEND = 0, SIDE_BY_SIDE, THERMAL_ONLY, CLEAR_VIEW, MODE_COUNT };
extern const char* const kModeNames[MODE_COUNT];

struct ViewSettings {
  double cx = kRgbW / 2.0,
         cy = kRgbH / 2.0;  // where the thermal centre lands in the RGB frame
  double scale = kRgbW * 0.84 / 160.0;  // RGB pixels per thermal pixel
  double angleDeg = 0.0;
  int mode = CLEAR_VIEW;
  double heat =
      0.6;  // how strongly the RGB detail is drawn (blend amount in blend mode)
  bool manualFocus = false;
  double lensPos = 0.5;  // manual focus, dioptres (1 / metres)
  double focusBias =
      0.0;  // correction added to the radar focus (from the focus sweep)
};
ViewSettings getView();
void setView(const ViewSettings& v);

// shared state

extern std::atomic<bool> g_running;
extern std::atomic<bool> g_snapshot;  // space bar pressed
extern std::atomic<bool> g_sweep;     // F pressed: run a focus sweep
extern std::atomic<int>
    g_overlay;  // radar drawing: 0 off, 1 distance tags, 2 boxes
extern std::atomic<bool> g_showText;  // status line on the image
extern std::atomic<int> g_viewers;    // browsers connected
extern std::atomic<int>
    g_radarState;  // 0 off, 1 starting, 2 running, -1 not available
extern std::atomic<uint64_t> g_radarFrames;
// Sensors switched on in the LCD menu (all on at start). Off: the sensor keeps
// running, but its data is not shown, recorded or tracked.
extern std::atomic<bool> g_useRgb, g_useIr, g_useRadar;
extern IMX519* g_cam;
extern PeopleTracker g_people;

void requestQuit();

// cameras.cpp

struct IrFrame {
  int64_t tsNs = 0, arrivedNs = 0;
  cv::Mat img;  // 16-bit, Kelvin x 100
};
struct RgbFrame {
  int64_t tsNs = 0;
  cv::Mat img;  // BGR
};
struct FramePair {
  IrFrame ir;
  RgbFrame rgb;
  double errNs = 0;     // RGB time - (thermal time + configured offset)
  bool locked = false;  // cameras in step
  bool snapshot = false;
};

void startCameraCallbacks(IMX519& cam);
void onIrFrame(const struct IRFrameView& f);
void pairLoop(IMX519& cam);  // Returns on quit or RGB frame timeout.
enum class CameraSensor { kRgb, kIr };
void ResetCameraPairing(CameraSensor sensor);
extern std::atomic<float>
    g_lensReported;  // lens position the camera reports (dioptres)

// thermal.cpp

// Averages thermal frames to cut noise, except where something changed.
class ThermalDenoise {
 public:
  cv::Mat run(const cv::Mat& ir16, const std::vector<cv::Rect>& moving);

 private:
  cv::Mat avg_;
};

// 16-bit temperatures -> 8-bit picture with good contrast.
class ThermalContrast {
 public:
  cv::Mat run(const cv::Mat& ir16);

 private:
  double lo_ = 0, hi_ = 0;
  std::vector<float> curve_;
};

// fusion.cpp

void submitPair(FramePair pair);  // from the pairing thread
void fuseLoop();
void LiveFuseLoop();
std::vector<RadarPoint> RecentRadarPoints(int64_t now);
void wakeFusion();
void setStatusText(const std::string& text);

// focus.cpp

void applyFocus(const ViewSettings& v);  // after a focus key
void updateFocus(const cv::Mat& rgb,
                 float nearestM);  // every frame; nearestM < 0 = nobody
std::string focusText(const ViewSettings& v);

// radar_task.cpp

void radarMain();  // thread: configure the radar and feed the tracker
void LoadRadarHeight(const std::string& path);
std::string radarText(double fps);
void writeRadarCsv(const std::string& path, int64_t tNs);

// stream.cpp

void serverLoop();
void encoderLoop();
void publishFrame(const cv::Mat& img);
void wakeStream();
void printUrls();

// display.cpp

void lcdLoop();                    // thread: sends pictures to the LCD
void windowLoop();                 // thread (--window): copy of the LCD in a desktop window
void lcdShow(const cv::Mat& img);  // newest picture for the LCD
bool lcdOn();
void wakeLcd();

// record.cpp

bool recording();
void toggleRecording();               // REC button / v key
void recordPair(const FramePair& p);  // fusion thread
void recordRadar(
    const RadarFrame& f);  // radar thread (raw frame, radar's own axes)
void recordScreen(const cv::Mat& img);  // fusion thread: what the screen shows
void drawRecButton(cv::Mat& img);       // LCD thread
void buttonLoop();                      // thread: UP / OK / DOWN push buttons
void stopRecordingAtExit();
void DisableRecordingForReplay();
enum class ReplayDisplay { kHardware, kDesktop };
int runReplay(const std::string& dir,
              ReplayDisplay display);  // ./fuse_capture rec/rec_0001
void feedRadarFrame(
    const RadarFrame& f);  // radar_task.cpp: a radar frame from a recording

// keys.cpp

bool loadView(
    const std::string& path = "align.yml");  // from align.yml or a recording
void keyLoop();
void handleKeyPress(int key);  // shared by terminal and desktop-window input
void restoreTerminal();
void printView(const ViewSettings& v);

// snapshot.cpp

void saveSnapshot(const cv::Mat& fused, const cv::Mat& rgb, const cv::Mat& ir16,
                  int64_t tNs);
