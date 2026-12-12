#include <iostream>

#include "app.hpp"

// The replay executable does not write recordings or use the touchscreen.
bool recording() { return false; }
void toggleRecording() {
  std::cout << "REC: unavailable in fuse_replay" << std::endl;
}
void recordPair(const FramePair&) {}
void recordRadar(const RadarFrame&) {}
void recordScreen(const cv::Mat&) {}
void drawRecButton(cv::Mat&) {}
void touchLoop() {}
void stopRecordingAtExit() {}
