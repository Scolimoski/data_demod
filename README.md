# DAS Data Processing Application

[![Version](https://img.shields.io/badge/version-2.0.0-blue.svg)](https://github.com/yourusername/das-processor)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-Enabled-brightgreen.svg)](https://developer.nvidia.com/cuda-toolkit)
[![MATLAB](https://img.shields.io/badge/MATLAB-Compatible-orange.svg)](https://www.mathworks.com/products/matlab.html)

## Overview

A high-performance Distributed Acoustic Sensing (DAS) data processing application that leverages CUDA-enabled GPUs for accelerated computation. The application loads MATLAB `.mat` files containing sensor data, performs format conversion to double precision, and executes DAS processing algorithms on GPU hardware.

## Features

- 🚀 **GPU-Accelerated Processing**: Leverages NVIDIA CUDA for high-performance DAS computations
- 📊 **Multi-Format Support**: Handles MATLAB numeric types (double, single, int32) with automatic conversion
- 🔧 **Debug Mode**: Comprehensive device information and processing diagnostics
- 💾 **Raw Data Export**: Optional mode to save processed data back to MATLAB format
- 🎯 **Optimized Memory Management**: Configurable CUDA stack size for deep kernel operations

## Prerequisites

### Required Dependencies
- **NVIDIA CUDA Toolkit** (version compatible with your GPU)
- **MATLAB C API** (libmat, libmx)
- **C Compiler** with CUDA support (GCC, MSVC, or Clang)

### Hardware Requirements
- NVIDIA GPU with CUDA Compute Capability 3.0+
- Sufficient GPU memory for dataset processing
- Recommended: GPU with 4GB+ VRAM for large DAS datasets

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/das-processor.git
cd das-processor
