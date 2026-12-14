#ifndef SYNC_CAPTURE_RESET_BUTTONS_HPP_
#define SYNC_CAPTURE_RESET_BUTTONS_HPP_

#include <opencv2/core.hpp>

// Pop-up menu on the LCD, driven by the two hardware buttons (hw_buttons.cpp).
// Hidden until a button is pressed. Items:
//   REC        start / stop recording
//   RGB: ON    each sensor can be switched off; switching it back on resets it
//   IR: ON
//   Radar: ON
//   Recalibrate IR   thermal camera shutter calibration, right away
//   X Close    hides the menu
enum MenuItem {
  kMenuRec, kMenuRgb, kMenuIr, kMenuRadar, kMenuCalibrate, kMenuClose, kMenuCount
};

bool MenuOpen();
void MenuButtonNext();  // opens the menu, or moves the highlight down
void MenuButtonOk();    // opens the menu, or presses the highlighted item

// Recalibrates the thermal camera (shutter FFC) a few seconds from now, in the
// background. Called every time the thermal stream (re)starts: at start-up,
// when IR is switched back on, and after automatic recovery.
void LeptonCalibrateSoon();

// Coordinates are native LCD pixels (480 x 320), after fitting the image.
void DrawMenu(cv::Mat& screen, bool recording, int recordingSeconds);

#endif  // SYNC_CAPTURE_RESET_BUTTONS_HPP_
