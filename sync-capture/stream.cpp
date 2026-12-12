// stream.cpp - live picture in a browser (a stream of JPEGs over HTTP).

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <thread>

#include "app.hpp"

std::atomic<int> g_viewers{0};

namespace {

// Newest picture waiting to be turned into a JPEG.
std::mutex g_imgMx;
std::condition_variable g_imgCv;
cv::Mat g_img;

// Newest JPEG, sent to every browser.
std::mutex g_jpgMx;
std::condition_variable g_jpgCv;
std::vector<uchar> g_jpg;
uint64_t g_jpgSeq = 0;

bool sendAll(int fd, const void* data, size_t len) {
  const char* p = static_cast<const char*>(data);
  while (len > 0) {
    const ssize_t n = send(fd, p, len, MSG_NOSIGNAL);
    if (n <= 0) return false;
    p += n;
    len -= size_t(n);
  }
  return true;
}

// One browser: send each new JPEG until it disconnects.
void serveBrowser(int fd) {
  timeval tv{2, 0};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  char req[1024] = {};
  (void)!recv(fd, req, sizeof(req) - 1, 0);
  if (std::strstr(req, "favicon")) {
    const char* nf = "HTTP/1.0 404 Not Found\r\nContent-Length: 0\r\n\r\n";
    sendAll(fd, nf, std::strlen(nf));
    return;
  }
  const char* hdr =
      "HTTP/1.0 200 OK\r\nCache-Control: no-cache\r\nConnection: close\r\n"
      "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n";
  if (!sendAll(fd, hdr, std::strlen(hdr))) return;

  uint64_t seen = 0;
  while (g_running) {
    std::vector<uchar> jpg;
    {
      std::unique_lock<std::mutex> lk(g_jpgMx);
      g_jpgCv.wait_for(lk, std::chrono::milliseconds(500),
                       [&] { return g_jpgSeq != seen || !g_running; });
      if (!g_running || g_jpgSeq == seen) continue;
      seen = g_jpgSeq;
      jpg = g_jpg;
    }
    char part[128];
    const int n = std::snprintf(
        part, sizeof(part),
        "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n",
        jpg.size());
    if (!sendAll(fd, part, size_t(n)) || !sendAll(fd, jpg.data(), jpg.size()) ||
        !sendAll(fd, "\r\n", 2))
      break;
  }
}

}  // namespace

// Waits for browsers to connect; each one gets its own thread.
void serverLoop() {
  const int s = socket(AF_INET, SOCK_STREAM, 0);
  const int one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_ANY);
  addr.sin_port = htons(uint16_t(g_cfg.port));
  if (s < 0 || bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
      listen(s, 4) < 0) {
    std::cerr << "Stream: can't use port " << g_cfg.port << " ("
              << std::strerror(errno) << "). Try --port 8081\n";
    if (s >= 0) close(s);
    return;
  }
  while (g_running) {
    pollfd p{s, POLLIN, 0};
    if (poll(&p, 1, 200) <= 0) continue;
    const int c = accept(s, nullptr, nullptr);
    if (c < 0) continue;
    ++g_viewers;
    std::thread([c] {
      serveBrowser(c);
      close(c);
      --g_viewers;
    }).detach();
  }
  close(s);
}

// Hands a picture to the encoder thread.
void publishFrame(const cv::Mat& img) {
  {
    std::lock_guard<std::mutex> lk(g_imgMx);
    g_img = img;
  }
  g_imgCv.notify_one();
}

// Turns pictures into JPEGs on its own thread, so it doesn't slow the fusion.
void encoderLoop() {
  while (g_running) {
    cv::Mat img;
    {
      std::unique_lock<std::mutex> lk(g_imgMx);
      g_imgCv.wait_for(lk, std::chrono::milliseconds(200),
                       [] { return !g_img.empty() || !g_running; });
      if (!g_running || g_img.empty()) continue;
      img = g_img;
      g_img.release();
    }
    std::vector<uchar> jpg;
    cv::imencode(".jpg", img, jpg, {cv::IMWRITE_JPEG_QUALITY, 98});
    {
      std::lock_guard<std::mutex> lk(g_jpgMx);
      g_jpg.swap(jpg);
      ++g_jpgSeq;
    }
    g_jpgCv.notify_all();
  }
}

void wakeStream() {
  g_imgCv.notify_all();
  g_jpgCv.notify_all();
}

// Prints the address to open in a browser.
void printUrls() {
  ifaddrs* list = nullptr;
  if (getifaddrs(&list) != 0) return;
  for (ifaddrs* a = list; a; a = a->ifa_next) {
    if (!a->ifa_addr || a->ifa_addr->sa_family != AF_INET) continue;
    char ip[INET_ADDRSTRLEN];
    inet_ntop(AF_INET, &reinterpret_cast<sockaddr_in*>(a->ifa_addr)->sin_addr,
              ip, sizeof(ip));
    if (std::strncmp(ip, "127.", 4) != 0)
      std::cout << "Open in a browser:  http://" << ip << ':' << g_cfg.port
                << '\n';
  }
  freeifaddrs(list);
}
