#pragma once

// Local copy of rgb-camera-cpp/IMX519 for fuse_capture.
// Changes from the original:
//  - setStreamSize() chooses the output size before configure()
//  - the lens position is passed in the frame metadata
//  - requestComplete() no longer dereferences a missing buffer

#include <libcamera/libcamera.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

struct RGBFrameView {
  const uint8_t* pixels = nullptr;

  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t stride = 0;

  struct {
    uint64_t sequence = 0;

    int64_t sensorTimestampNs = 0;
    bool timestampValid = false;

    float lensPosition = 0.0f;  // dioptres (1 / distance in m)
    bool lensPositionValid = false;
  } metadata;
};

class IMX519 {
 public:
  using FrameCallback = std::function<void(const RGBFrameView&)>;

  IMX519() = default;
  ~IMX519();

  IMX519(const IMX519&) = delete;
  IMX519& operator=(const IMX519&) = delete;

  IMX519(IMX519&&) = delete;
  IMX519& operator=(IMX519&&) = delete;

  // Call before configure(). The output is RGB888 at this size.
  void setStreamSize(unsigned int width, unsigned int height);

  int configure();
  int beginCapture();
  void cleanup();

  bool updateControl(const libcamera::ControlId& id,
                     const libcamera::ControlValue& value);

  void setFrameCallback(FrameCallback callback);

 private:
  struct MappedFrame {
    void* base = nullptr;
    size_t length = 0;
    const uint8_t* pixels = nullptr;
  };

  void requestComplete(libcamera::Request* request);
  void applyLatestControls(libcamera::Request* request);

  const uint8_t* getFrameData(libcamera::FrameBuffer* buffer);

  unsigned int width_ = 1280;
  unsigned int height_ = 720;

  static constexpr char kCameraId[] = "/base/soc/i2c0mux/i2c@1/imx519@1a";

  bool acquired_ = false;
  bool streaming_ = false;
  std::unique_ptr<libcamera::CameraManager> cameraManager_;
  std::shared_ptr<libcamera::Camera> camera_;
  std::unique_ptr<libcamera::CameraConfiguration> configuration_;

  std::unique_ptr<libcamera::FrameBufferAllocator> allocator_;
  libcamera::Stream* stream_ = nullptr;

  std::vector<std::unique_ptr<libcamera::Request>> requests_;

  std::map<libcamera::FrameBuffer*, MappedFrame> mappedFrames_;

  std::mutex controlsMutex_;
  std::unique_ptr<libcamera::ControlList> controls_;

  std::mutex callbackMutex_;
  FrameCallback frameCallback_;
};
