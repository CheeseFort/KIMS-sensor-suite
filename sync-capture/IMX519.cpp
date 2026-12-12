// Local copy of rgb-camera-cpp/IMX519.cpp (see IMX519.hpp for the changes).

#include "IMX519.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <iostream>

using namespace libcamera;

IMX519::~IMX519() { cleanup(); }

void IMX519::setStreamSize(unsigned int width, unsigned int height) {
  width_ = width;
  height_ = height;
}

// -----------------------------------------------------------------------------
// Camera configuration
// -----------------------------------------------------------------------------

int IMX519::configure() {
  int ret = 0;

  cameraManager_ = std::make_unique<CameraManager>();

  ret = cameraManager_->start();
  if (ret) {
    std::cerr << "Failed to start camera manager\n";
    cleanup();
    return ret;
  }

  camera_ = cameraManager_->get(kCameraId);
  if (!camera_) {
    // Media paths can differ between Pi models. Select an unambiguous IMX519.
    for (const auto& candidate : cameraManager_->cameras()) {
      const auto model = candidate->properties().get(properties::Model);
      if (!model || *model != "imx519") continue;
      if (camera_) {
        std::cerr << "Multiple IMX519 cameras found; expected " << kCameraId
                  << '\n';
        camera_.reset();
        cleanup();
        return -ENODEV;
      }
      camera_ = candidate;
    }
  }
  if (!camera_) {
    std::cerr << "Failed to get the IMX519\n";
    cleanup();
    return -ENODEV;
  }

  ret = camera_->acquire();
  if (ret) {
    std::cerr << "Failed to acquire camera\n";
    cleanup();
    return ret;
  }

  acquired_ = true;
  configuration_ = camera_->generateConfiguration({StreamRole::Viewfinder});

  if (!configuration_ || configuration_->empty()) {
    std::cerr << "Failed to generate camera configuration\n";
    cleanup();
    return -EINVAL;
  }

  StreamConfiguration& streamConfig = configuration_->at(0);

  streamConfig.size.width = width_;
  streamConfig.size.height = height_;
  streamConfig.pixelFormat = formats::RGB888;

  const CameraConfiguration::Status status = configuration_->validate();

  if (status == CameraConfiguration::Invalid) {
    std::cerr << "Invalid camera configuration\n";
    cleanup();
    return -EINVAL;
  }

  if (status == CameraConfiguration::Adjusted &&
      (streamConfig.size.width != width_ ||
       streamConfig.size.height != height_)) {
    std::cerr << "RGB size adjusted by libcamera to " << streamConfig.size.width
              << "x" << streamConfig.size.height << '\n';
  }

  if (streamConfig.pixelFormat != formats::RGB888) {
    std::cerr << "Failed to select RGB888 output\n";
    cleanup();
    return -EINVAL;
  }

  ret = camera_->configure(configuration_.get());
  if (ret) {
    std::cerr << "Failed to configure camera\n";
    cleanup();
    return ret;
  }

  // Initialize default camera controls.
  {
    using namespace libcamera::controls;

    std::lock_guard<std::mutex> lock(controlsMutex_);

    controls_ = std::make_unique<ControlList>(camera_->controls());

    controls_->set(AfMode, AfModeContinuous);
    controls_->set(AwbEnable, true);
    controls_->set(AeEnable, true);
  }

  camera_->requestCompleted.connect(this, &IMX519::requestComplete);

  return 0;
}

// -----------------------------------------------------------------------------
// Capture initialization
// -----------------------------------------------------------------------------

int IMX519::beginCapture() {
  if (!camera_ || !configuration_) {
    return -EINVAL;
  }

  int ret = 0;

  allocator_ = std::make_unique<FrameBufferAllocator>(camera_);

  for (StreamConfiguration& streamConfig : *configuration_) {
    ret = allocator_->allocate(streamConfig.stream());

    if (ret < 0) {
      std::cerr << "Failed to allocate camera buffers\n";
      cleanup();
      return ret;
    }
  }

  stream_ = configuration_->at(0).stream();

  const auto& buffers = allocator_->buffers(stream_);

  for (const auto& buffer : buffers) {
    std::unique_ptr<Request> request = camera_->createRequest();

    if (!request) {
      std::cerr << "Failed to create camera request\n";
      cleanup();
      return -ENOMEM;
    }

    ret = request->addBuffer(stream_, buffer.get());

    if (ret) {
      std::cerr << "Failed to add buffer to request\n";
      cleanup();
      return ret;
    }

    applyLatestControls(request.get());

    requests_.push_back(std::move(request));
  }

  ret = camera_->start();

  if (ret) {
    std::cerr << "Failed to start camera: " << ret << '\n';
    cleanup();
    return ret;
  }

  streaming_ = true;
  for (auto& request : requests_) {
    ret = camera_->queueRequest(request.get());

    if (ret) {
      std::cerr << "Failed to queue request: " << ret << '\n';
      cleanup();
      return ret;
    }
  }

  return 0;
}

// -----------------------------------------------------------------------------
// Camera controls
// -----------------------------------------------------------------------------

void IMX519::applyLatestControls(Request* request) {
  if (!request) {
    return;
  }

  std::lock_guard<std::mutex> lock(controlsMutex_);

  if (!controls_) {
    return;
  }

  for (const auto& [id, value] : *controls_) {
    request->controls().set(id, value);
  }
}

bool IMX519::updateControl(const ControlId& id, const ControlValue& value) {
  std::lock_guard<std::mutex> lock(controlsMutex_);

  if (!controls_) {
    return false;
  }

  controls_->set(id.id(), value);

  return true;
}

void IMX519::setFrameCallback(FrameCallback callback) {
  std::lock_guard<std::mutex> lock(callbackMutex_);

  frameCallback_ = std::move(callback);
}

// -----------------------------------------------------------------------------
// Frame buffer processing
// -----------------------------------------------------------------------------

const uint8_t* IMX519::getFrameData(FrameBuffer* buffer) {
  if (!buffer || buffer->planes().empty()) {
    return nullptr;
  }

  const FrameBuffer::Plane& plane = buffer->planes()[0];

  const unsigned int height = configuration_->at(0).size.height;

  const unsigned int sourceStride = configuration_->at(0).stride;

  const size_t requiredBytes = static_cast<size_t>(sourceStride) * height;

  const auto& metadataPlanes = buffer->metadata().planes();

  if (metadataPlanes.empty() || metadataPlanes[0].bytesused < requiredBytes ||
      plane.length < requiredBytes) {
    return nullptr;
  }

  auto it = mappedFrames_.find(buffer);

  if (it == mappedFrames_.end()) {
    const long pageSize = sysconf(_SC_PAGESIZE);

    if (pageSize <= 0) {
      return nullptr;
    }

    const off_t mapOffset =
        static_cast<off_t>(plane.offset / static_cast<size_t>(pageSize) *
                           static_cast<size_t>(pageSize));

    const size_t delta = plane.offset - mapOffset;
    const size_t mapLength = delta + requiredBytes;

    void* mapping = mmap(nullptr, mapLength, PROT_READ, MAP_SHARED,
                         plane.fd.get(), mapOffset);

    if (mapping == MAP_FAILED) {
      return nullptr;
    }

    MappedFrame mapped;

    mapped.base = mapping;
    mapped.length = mapLength;
    mapped.pixels = static_cast<const uint8_t*>(mapping) + delta;

    it = mappedFrames_.emplace(buffer, mapped).first;
  }

  return it->second.pixels;
}

// -----------------------------------------------------------------------------
// Request completion
// -----------------------------------------------------------------------------

void IMX519::requestComplete(Request* request) {
  if (!request || request->status() == Request::RequestCancelled) {
    return;
  }

  RGBFrameView frame;

  frame.metadata.sequence = request->sequence();

  frame.width = configuration_->at(0).size.width;
  frame.height = configuration_->at(0).size.height;
  frame.stride = configuration_->at(0).stride;

  const ControlList& metadata = request->metadata();

  const auto sensorTimestamp = metadata.get(controls::SensorTimestamp);
  if (sensorTimestamp.has_value()) {
    frame.metadata.sensorTimestampNs = sensorTimestamp.value();
    frame.metadata.timestampValid = true;
  }

  const auto lensPosition = metadata.get(controls::LensPosition);
  if (lensPosition.has_value()) {
    frame.metadata.lensPosition = lensPosition.value();
    frame.metadata.lensPositionValid = true;
  }

  bool frameBufferFailure = false;
  const auto bufferIt = request->buffers().find(stream_);

  if (bufferIt == request->buffers().end()) {
    frameBufferFailure = true;
  } else {
    frame.pixels = getFrameData(bufferIt->second);
    if (!frame.pixels) {
      frameBufferFailure = true;
    }
  }

  FrameCallback callback;
  {
    std::lock_guard<std::mutex> lock(callbackMutex_);
    callback = frameCallback_;
  }

  if (callback && !frameBufferFailure) {
    callback(frame);
  }

  request->reuse(Request::ReuseBuffers);

  applyLatestControls(request);

  const int ret = camera_->queueRequest(request);

  if (ret && ret != -EACCES) {  // -EACCES: the camera is stopping (on quit)
    std::cerr << "Failed to queue request: " << ret << '\n';
  }
}

// -----------------------------------------------------------------------------
// Cleanup
// -----------------------------------------------------------------------------

void IMX519::cleanup() {
  if (camera_) {
    if (streaming_) camera_->stop();
    streaming_ = false;
    camera_->requestCompleted.disconnect(this);
  }

  requests_.clear();

  for (const auto& [buffer, mapped] : mappedFrames_) {
    if (mapped.base && mapped.base != MAP_FAILED) {
      munmap(mapped.base, mapped.length);
    }
  }

  mappedFrames_.clear();

  if (allocator_ && stream_) {
    allocator_->free(stream_);
  }

  allocator_.reset();

  if (acquired_) {
    camera_->release();
    acquired_ = false;
  }

  {
    std::lock_guard<std::mutex> lock(controlsMutex_);
    controls_.reset();
  }

  {
    std::lock_guard<std::mutex> lock(callbackMutex_);
    frameCallback_ = nullptr;
  }

  camera_.reset();
  stream_ = nullptr;
  configuration_.reset();

  if (cameraManager_) {
    cameraManager_->stop();
  }

  cameraManager_.reset();
}
