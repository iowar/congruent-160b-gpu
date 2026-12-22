# SPDX-License-Identifier: LicenseRef-MITNC-1.0 | Copyright (c) 2026 iowar
# congruent-160b-gpu — Zero-Spill 3-Tier GPU 64-bit Monsky 2-Selmer & Tunnell Engine

NVCC        ?= nvcc
CXX         ?= g++
DETECTED_SM := $(shell command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. ' | grep -E '^[0-9]+$$')
CUDA_ARCH   ?= $(if $(DETECTED_SM),sm_$(DETECTED_SM),sm_86)

INCLUDES    = -Iinclude
CXXFLAGS    = -O3 -std=c++17 -Wall -Wextra -pthread $(INCLUDES)
NVCCFLAGS   = -O3 -std=c++17 -arch=$(CUDA_ARCH) $(INCLUDES) \
              -Xptxas -v --ptxas-options=--warn-on-spills \
              -Xcompiler "-O3 -Wall -Wextra -pthread"
LDFLAGS     = -lm

TARGET      = congruent_160b_gpu
BUILD_DIR   = build

HEADERS     = include/congruent/types.h \
              include/congruent/arith_dev.cuh \
              include/congruent/monsky.cuh \
              include/congruent/tunnell.cuh

CU_OBJS     = $(BUILD_DIR)/monsky_engine.o \
              $(BUILD_DIR)/tunnell_engine.o
CXX_OBJS    = $(BUILD_DIR)/cli_io.o \
              $(BUILD_DIR)/main.o
OBJS        = $(CU_OBJS) $(CXX_OBJS)

.PHONY: all clean verify paper

all: $(TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: src/%.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(NVCC) -arch=$(CUDA_ARCH) -Xcompiler -pthread $(OBJS) -o $@ $(LDFLAGS)

verify:
	./verify/verify_all.sh

paper:
	@if command -v tectonic >/dev/null 2>&1; then \
		tectonic paper/congruent_160b.tex; \
	elif command -v pdflatex >/dev/null 2>&1; then \
		(cd paper && pdflatex -interaction=nonstopmode congruent_160b.tex && pdflatex -interaction=nonstopmode congruent_160b.tex); \
	else \
		echo "Install tectonic or pdflatex to rebuild paper/congruent_160b.pdf" >&2; exit 1; \
	fi

clean:
	rm -rf $(BUILD_DIR) $(TARGET) scan_results.json tunnell_results.json paper/*.aux paper/*.log paper/*.out
