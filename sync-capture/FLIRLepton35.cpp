#include "FLIRLepton35.hpp"

#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sensor_recovery.hpp"

extern "C" {
#include "lepton_vospi_funcs.h"
}

namespace {
static_assert(std::atomic<bool>::is_always_lock_free);
std::atomic<bool> standalone_running{true};
constexpr unsigned int kBufferCount =
    16;  // was 4: a short busy moment lost whole frames

int xioctl(int fd, unsigned long request, void* arg) {
  int rc;
  do {
    rc = ioctl(fd, request, arg);
  } while (rc < 0 && errno == EINTR);
  return rc;
}

[[noreturn]] void throwErrno(const char* operation) {
  throw std::runtime_error(std::string(operation) + ": " +
                           std::strerror(errno));
}

struct MappedBuffer {
  void* data = MAP_FAILED;
  std::size_t length = 0;
};
}  // namespace

struct FLIRLepton35::Impl {
  explicit Impl(const char* device) {
    try {
      openDevice(device);
      configureDevice(device);
      mapBuffers();
      queueBuffers();
      startStreaming();
    } catch (...) {
      cleanup();
      throw;
    }
  }

  ~Impl() { cleanup(); }

  int fd = -1;
  bool buffersRequested = false;
  bool streaming = false;
  std::vector<MappedBuffer> buffers;

  lepton_vospi_info info{};
  std::vector<std::uint16_t> pixels;
  std::size_t formatSizeImage = 0;

  bool assemblingFrame = false;
  bool currentFrameHasErrors = false;

  timeval frameTimestamp{};
  std::uint32_t frameTimestampFlags = 0;

  std::uint64_t completeFramesCount = 0;
  std::uint64_t badBuffersCount = 0;
  std::uint64_t badSubframesCount = 0;
  std::uint64_t rejectedFramesCount = 0;

  void openDevice(const char* device) {
    fd = open(device, O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) throwErrno("open video device");
  }

  void configureDevice(const char* device) {
    v4l2_capability cap{};
    if (xioctl(fd, VIDIOC_QUERYCAP, &cap) < 0) throwErrno("VIDIOC_QUERYCAP");

    const std::uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS)
                                   ? cap.device_caps
                                   : cap.capabilities;

    if (!(caps & V4L2_CAP_VIDEO_CAPTURE))
      throw std::runtime_error("Device lacks V4L2 video-capture support");
    if (!(caps & V4L2_CAP_STREAMING))
      throw std::runtime_error("Device lacks V4L2 streaming support");

    // Preserve the driver's raw format. Do not request RGB/YUYV conversion.
    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd, VIDIOC_G_FMT, &fmt) < 0) throwErrno("VIDIOC_G_FMT");

    formatSizeImage = fmt.fmt.pix.sizeimage;

    std::cerr << "Device: " << device
              << "\nV4L2 raw format: " << fmt.fmt.pix.width << "x"
              << fmt.fmt.pix.height << ", fourcc=0x" << std::hex
              << fmt.fmt.pix.pixelformat << std::dec
              << ", sizeimage=" << formatSizeImage
              << ", bytesperline=" << fmt.fmt.pix.bytesperline << '\n';

    if (init_lepton_info(&info, LEPTON_VERSION_3X, TELEMETRY_OFF) != 0)
      throw std::runtime_error("FLIR init_lepton_info() failed");

    const std::size_t width = info.image_params.pixel_width;
    const std::size_t height = info.image_params.pixel_height;
    if (width != 160 || height != 120)
      throw std::runtime_error("FLIR library did not report a 160x120 image");

    pixels.resize(width * height);
  }

  void mapBuffers() {
    v4l2_requestbuffers req{};
    req.count = kBufferCount;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;

    if (xioctl(fd, VIDIOC_REQBUFS, &req) < 0) throwErrno("VIDIOC_REQBUFS");

    buffersRequested = true;
    if (req.count < 2)
      throw std::runtime_error("Driver allocated fewer than two buffers");

    buffers.resize(req.count);

    for (unsigned int i = 0; i < req.count; ++i) {
      v4l2_buffer b{};
      b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      b.memory = V4L2_MEMORY_MMAP;
      b.index = i;

      if (xioctl(fd, VIDIOC_QUERYBUF, &b) < 0) throwErrno("VIDIOC_QUERYBUF");

      void* p = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                     b.m.offset);
      if (p == MAP_FAILED) throwErrno("mmap");

      buffers[i] = {p, b.length};
    }
  }

  void queueBuffers() {
    for (unsigned int i = 0; i < buffers.size(); ++i) {
      v4l2_buffer b{};
      b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      b.memory = V4L2_MEMORY_MMAP;
      b.index = i;
      if (xioctl(fd, VIDIOC_QBUF, &b) < 0) throwErrno("VIDIOC_QBUF initial");
    }
  }

  void startStreaming() {
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd, VIDIOC_STREAMON, &type) < 0) throwErrno("VIDIOC_STREAMON");
    streaming = true;
  }

  void resetAssembly() {
    // Reset FLIR's expected subframe-index state. The kernel driver
    // continues to handle VSYNC and SPI; this does not reset the camera.
    if (init_lepton_info(&info, LEPTON_VERSION_3X, TELEMETRY_OFF) != 0)
      throw std::runtime_error("Could not reset FLIR subframe state");

    assemblingFrame = false;
    currentFrameHasErrors = false;
    std::fill(pixels.begin(), pixels.end(), 0);
  }

  void consumeSubframe(std::uint16_t* raw, const timeval& timestamp,
                       std::uint32_t timestampFlags,
                       FLIRLepton35::FrameCallback callback) {
    // Lepton 3.x with telemetry disabled has four subframes.

    if (!is_subframe_index_valid(&info, raw)) {
      ++badSubframesCount;
      resetAssembly();
      return;
    }

    if (!assemblingFrame) {
      assemblingFrame = true;
      currentFrameHasErrors = false;

      frameTimestamp = timestamp;
      frameTimestampFlags = timestampFlags;

      std::fill(pixels.begin(), pixels.end(), 0);
    }

    int done = 0;
    const int lineErrors = extract_pixel_data(&info, raw, pixels.data(), &done);
    if (lineErrors != 0) {
      currentFrameHasErrors = true;
      ++badSubframesCount;
    }

    if (done) {
      if (!currentFrameHasErrors) {
        IRFrameView frame{pixels.data(),

                          (uint32_t)info.image_params.pixel_width,
                          (uint32_t)info.image_params.pixel_height,

                          frameTimestamp, frameTimestampFlags};
        callback(frame);
        ++completeFramesCount;
      } else {
        ++rejectedFramesCount;
      }

      assemblingFrame = false;
      currentFrameHasErrors = false;
    }
  }

  void run(FLIRLepton35::FrameCallback callback,
           const std::atomic<bool>& running, const std::atomic<bool>* reset) {
    if (!callback) throw std::invalid_argument("Frame callback is null");

    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN | POLLPRI;

    auto last_complete = std::chrono::steady_clock::now();
    while (running && !(reset && reset->load())) {
      if (std::chrono::steady_clock::now() - last_complete >=
          sensor_recovery::kFrameTimeout)
        throw std::runtime_error("no complete thermal frames for 5 s");
      int rc;
      do {
        rc = poll(&pfd, 1, sensor_recovery::kPollInterval.count());
      } while (rc < 0 && errno == EINTR && running);

      if (!running) break;
      if (rc < 0) throwErrno("poll");
      if (pfd.revents & (POLLHUP | POLLNVAL))
        throw std::runtime_error("V4L2 device was disconnected");
      if (pfd.revents & POLLERR) {
        if (!(pfd.revents & (POLLIN | POLLPRI)))
          throw std::runtime_error("V4L2 poll reported an error");
      }
      if (!(pfd.revents & (POLLIN | POLLPRI))) continue;

      v4l2_buffer b{};
      b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      b.memory = V4L2_MEMORY_MMAP;

      if (xioctl(fd, VIDIOC_DQBUF, &b) < 0) {
        if (errno == EAGAIN || errno == EINTR) continue;
        throwErrno("VIDIOC_DQBUF");
      }

      try {
        if (b.index >= buffers.size())
          throw std::runtime_error("Driver returned invalid buffer index");

        const auto& mapped = buffers[b.index];
        const bool bufferValid =
            !(b.flags & V4L2_BUF_FLAG_ERROR) &&
            b.bytesused >= info.subframe_params.subframe_data_byte_size &&
            b.bytesused <= mapped.length &&
            (formatSizeImage == 0 || b.bytesused >= formatSizeImage);

        if (!bufferValid) {
          ++badBuffersCount;
          resetAssembly();
        } else {
          const auto before = completeFramesCount;
          consumeSubframe(static_cast<std::uint16_t*>(mapped.data), b.timestamp,
                          b.flags, callback);
          if (completeFramesCount != before)
            last_complete = std::chrono::steady_clock::now();
        }
      } catch (...) {
        // Return a dequeued buffer before propagating an exception.
        (void)xioctl(fd, VIDIOC_QBUF, &b);
        throw;
      }

      if (xioctl(fd, VIDIOC_QBUF, &b) < 0) throwErrno("VIDIOC_QBUF");
    }
  }

  void cleanup() noexcept {
    if (fd >= 0 && streaming) {
      v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      (void)xioctl(fd, VIDIOC_STREAMOFF, &type);
      streaming = false;
    }

    for (auto& b : buffers) {
      if (b.data != MAP_FAILED) {
        (void)munmap(b.data, b.length);
        b.data = MAP_FAILED;
      }
    }
    buffers.clear();

    if (fd >= 0 && buffersRequested) {
      v4l2_requestbuffers req{};
      req.count = 0;
      req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      req.memory = V4L2_MEMORY_MMAP;
      (void)xioctl(fd, VIDIOC_REQBUFS, &req);
      buffersRequested = false;
    }

    if (fd >= 0) {
      close(fd);
      fd = -1;
    }
  }
};

FLIRLepton35::FLIRLepton35(const char* device) : impl_(new Impl(device)) {}

FLIRLepton35::~FLIRLepton35() = default;

void FLIRLepton35::run(FrameCallback callback) {
  run(callback, standalone_running);
}

void FLIRLepton35::requestStop() noexcept { standalone_running.store(false); }

void FLIRLepton35::run(FrameCallback callback, const std::atomic<bool>& running,
                       const std::atomic<bool>* reset) {
  impl_->run(callback, running, reset);
}

std::uint64_t FLIRLepton35::completeFrames() const {
  return impl_->completeFramesCount;
}

std::uint64_t FLIRLepton35::badBuffers() const {
  return impl_->badBuffersCount;
}

std::uint64_t FLIRLepton35::badSubframes() const {
  return impl_->badSubframesCount;
}

std::uint64_t FLIRLepton35::rejectedFrames() const {
  return impl_->rejectedFramesCount;
}
