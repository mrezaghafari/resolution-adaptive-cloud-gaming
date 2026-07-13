# 🚀Resolution-Adaptive Streaming Framework for Cloud Gaming

The framework compares conventional **native-resolution encoding** with **resolution-adaptive encoding**, where the input content is first encoded at a lower spatial resolution and then reconstructed to the target resolution using different upscaling algorithms. 

The objective is to investigate the trade-off between bitrate efficiency, visual quality, and computational complexity under real-time cloud gaming constraints.

The overall evaluation pipeline is illustrated below:

                   ┌─────────────────────────┐
                   │    Input Game Video     │
                   └────────────┬────────────┘
                                │
                                ▼
                   ┌─────────────────────────┐
                   │  (Optional) Downsample  │
                   └────────────┬────────────┘
                                │
                                ▼
                   ┌─────────────────────────┐
                   │ Low-Latency Video Enc   │ (NVENC / x264 / x265)
                   └────────────┬────────────┘
                                │
                                ▼
                   ┌─────────────────────────┐
                   │ Compressed Video Stream │
                   └────────────┬────────────┘
                                │
                                ▼
                   ┌─────────────────────────┐
                   │   Decode & Reconstruct  │ (Upscaling Algorithms)
                   └────────────┬────────────┘
                                │
                                ▼
                   ┌─────────────────────────┐
                   │   Quality Evaluation    │ (VMAF / Metrics)
                   └─────────────────────────┘

The framework supports both **GPU-based hardware encoders** (NVIDIA NVENC) and **CPU-based software encoders** (x264/x265), enabling a comprehensive comparison of different codec configurations for cloud gaming scenarios.

---

# 1. ⚙️ Requirements

## Hardware

- NVIDIA GPU with NVENC support (for GPU encoding experiments)
- CUDA-enabled NVIDIA driver
- Sufficient storage for intermediate YUV files

Recommended:

- NVIDIA RTX series GPU
- Ubuntu 24.04 LTS
- CUDA-capable driver


## Software

Tested environment:

- Ubuntu 24.04 LTS
- FFmpeg 7.x
- NVIDIA Driver >= 550
- CUDA toolkit
- Python 3.10+

---

# 2. FFmpeg Installation

The experiments require an FFmpeg build with support for:

- NVIDIA NVENC encoders
- libx264
- libx265
- libvmaf
- libplacebo (optional)
- CUDA/NPP acceleration (optional)

The default Ubuntu FFmpeg package usually does **not** include NVENC support. Therefore, a custom FFmpeg build is recommended.

---

## 2.1 🛠️ Install Dependencies

```bash
sudo apt update

sudo apt install -y \
    build-essential \
    pkg-config \
    nasm \
    yasm \
    cmake \
    git \
    wget \
    curl \
    libx264-dev \
    libx265-dev \
    libvmaf-dev \
    libass-dev \
    libfreetype6-dev
