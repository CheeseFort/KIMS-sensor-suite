#ifndef SYNC_CAPTURE_RESET_BUTTONS_HPP_
#define SYNC_CAPTURE_RESET_BUTTONS_HPP_

#include <opencv2/core.hpp>

// Coordinates are native LCD pixels, after fitting the camera image.
void DrawSensorResetButtons(cv::Mat& screen);
bool HandleSensorResetTap(cv::Point location);

#endif  // SYNC_CAPTURE_RESET_BUTTONS_HPP_
