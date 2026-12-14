# Builds fuse_capture (sensor hardware) and fuse_replay (desktop playback).

# Prefer a project-local FLIR checkout, then the original home-directory layout.
REPO_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
FLIR_DIR ?= $(if $(wildcard $(REPO_ROOT)/Lepton/lepton_vospi_lib/lepton_vospi_funcs.h),$(REPO_ROOT)/Lepton/lepton_vospi_lib,$(HOME)/Lepton/lepton_vospi_lib)
PKG_CONFIG ?= pkg-config

CXX ?= g++
CC  ?= gcc

CXXFLAGS ?= -O2 -std=c++20 -Wall -Wextra -Wno-deprecated-enum-enum-conversion
CFLAGS   ?= -O2 -Wall -Wextra

# Query only the packages used by the requested target. Stop on lookup failure
# so the compiler never runs with silently missing include paths.
pkg_flags = $(shell $(PKG_CONFIG) $(1) $(2))$(if $(filter-out 0,$(.SHELLSTATUS)),$(error Cannot locate $(2) with $(PKG_CONFIG). See BUILD.md))

OPENCV_CFLAGS = $(call pkg_flags,--cflags,opencv4)
OPENCV_LIBS   = $(call pkg_flags,--libs,opencv4)
CAMERA_CFLAGS = $(call pkg_flags,--cflags,libcamera)
CAMERA_LIBS   = $(call pkg_flags,--libs,libcamera)
CAPTURE_CFLAGS = $(OPENCV_CFLAGS) $(CAMERA_CFLAGS)
CAPTURE_LIBS   = $(OPENCV_LIBS) $(CAMERA_LIBS) -lpthread
REPLAY_LIBS    = $(OPENCV_LIBS) -lpthread

COMMON_OBJS = config.o capture_clock.o thermal.o fusion.o clearview.o people.o \
              keys.o snapshot.o replay.o radar_frames.o

CAPTURE_OBJS = $(COMMON_OBJS) main.o cameras.o focus.o \
               radar.o radar_task.o stream.o IMX519.o \
               display.o gpio.o hw_buttons.o record.o reset_buttons.o FLIRLepton35.o lepton_vospi_funcs.o

REPLAY_OBJS = $(COMMON_OBJS) replay_main.o desktop_recording.o focus_replay.o desktop_display.o

CAPTURE_DEPS = $(CAPTURE_OBJS:.o=.d)
REPLAY_DEPS  = $(REPLAY_OBJS:.o=.d)

.PHONY: all clean run
all: fuse_capture fuse_replay

run: fuse_capture
	./fuse_capture

fuse_capture: $(CAPTURE_OBJS)
	$(CXX) $(LDFLAGS) $^ -o $@ $(CAPTURE_LIBS)

radar_csv_maps: radar_csv_maps.o
	$(CXX) $(LDFLAGS) $^ -o $@ $(OPENCV_LIBS)

fuse_replay: $(REPLAY_OBJS)
	$(CXX) $(LDFLAGS) $^ -o $@ $(REPLAY_LIBS)

# Common code needs OpenCV only. This rule lets fuse_replay build without
# libcamera, the Lepton driver, or any sensor-specific development packages.
%.o: %.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -I. $(OPENCV_CFLAGS) -MMD -MP -MF $(@:.o=.d) -MT $@ -c $< -o $@

# RGB capture and live startup use libcamera.
main.o cameras.o focus.o IMX519.o: %.o: %.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -I. $(CAPTURE_CFLAGS) -MMD -MP -MF $(@:.o=.d) -MT $@ -c $< -o $@

focus_replay.o: focus.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -DFUSE_REPLAY -I. $(OPENCV_CFLAGS) \
		-MMD -MP -MF $(@:.o=.d) -MT $@ -c $< -o $@

FLIR_HEADER = $(FLIR_DIR)/lepton_vospi_funcs.h
FLIR_SOURCE = $(FLIR_DIR)/lepton_vospi_funcs.c

FLIRLepton35.o: FLIRLepton35.cpp $(FLIR_HEADER)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -I"$(FLIR_DIR)" -MMD -MP -c $< -o $@

lepton_vospi_funcs.o: $(FLIR_SOURCE) $(FLIR_HEADER)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I"$(FLIR_DIR)" -MMD -MP -c $< -o $@

# Included .d files may also declare empty fallback rules for these headers.
$(FLIR_HEADER) $(FLIR_SOURCE):
	@echo "Missing $@. Clone https://github.com/FLIR/Lepton.git into ./Lepton or set FLIR_DIR to its lepton_vospi_lib directory. See BUILD.md." >&2
	@exit 1

-include $(sort $(CAPTURE_DEPS) $(REPLAY_DEPS) radar_csv_maps.d)

clean:
	rm -f fuse_capture fuse_replay radar_csv_maps *.o *.d
