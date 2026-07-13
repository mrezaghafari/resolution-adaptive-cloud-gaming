# 🚀 Resolution-Adaptive Streaming Framework for Cloud Gaming

This repository provides an experimental framework for evaluating **resolution-adaptive streaming strategies for cloud gaming**.

The framework compares conventional **native-resolution encoding** with **resolution-adaptive encoding** for 4K video games, where the input game content is first encoded at a reduced spatial resolution and subsequently reconstructed to the target resolution using different upscaling techniques.

The objective is to investigate the best trade-off between:

- 📉 **Bandwidth efficiency**
- 🎮 **Perceptual quality**
- ⚡ **Encoding/decoding complexity**
---

# 🧩 Framework Components

The framework is organized as an end-to-end evaluation pipeline for exploring resolution-adaptive streaming configurations in cloud gaming.

| Component | Description |
|-----------|-------------|
| `run_SRExp_anon.sh` | Main execution script that performs the resolution-adaptive streaming experiments, including encoding, decoding, reconstruction, and quality evaluation. |
| `compute_video_complexity_anon.py` | Computes video content characteristics using spatial and temporal complexity analysis to characterize different game sequences. |
| `run_lpips_anon.py` | Calculates LPIPS perceptual quality scores between reference and reconstructed video frames. |
| `rd_ladder_optimizer_anon.py` | Performs rate-distortion optimization over generated encoding candidates and selects the optimal streaming configuration for each game content. |

## 📌 Overview

The proposed evaluation pipeline consists of the following stages:

```
                    ┌─────────────────────────┐
                    │    Input Game Video     │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │ (Optional) Downsampling │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │   Low-Latency Encoding  │
                    │  NVENC / x264 / x265    │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │   Compressed Bitstream  │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │ Decode & Reconstruction │
                    │  (Upscaling Methods)    │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │  Quality Evaluation     │
                    │ VMAF / PSNR / SSIM /    │
                    │ LPIPS                   │
                    └─────────────────────────┘
```

The complete framework workflow is illustrated below:

<p align="center">
  <img src="./images/CCA.png" width="850">
</p>

---

# ✨ Features

- ✅ Native-resolution vs. resolution-adaptive encoding comparison
- ✅ Support for spatial downsampling and reconstruction
- ✅ Evaluation of multiple upscaling algorithms
- ✅ Low-latency encoding configurations for cloud gaming
- ✅ GPU and CPU encoder support
- ✅ Objective quality evaluation using:
  - VMAF
  - PSNR
  - SSIM
  - LPIPS

Supported encoders:

- **GPU-based hardware encoding**
  - NVIDIA NVENC (H.264 / HEVC)

- **CPU-based software encoding**
  - x264
  - x265

---

# ⚙️ Requirements

## Hardware

Recommended configuration:

- NVIDIA GPU with NVENC support
- CUDA-enabled NVIDIA driver
- RTX-series GPU recommended

## Software

The framework has been tested with:

| Component | Version |
|-----------|---------|
| OS | Ubuntu 24.04 LTS |
| FFmpeg | 7.x |
| NVIDIA Driver | ≥ 550 |
| Python | ≥ 3.10 |
| CUDA | Compatible CUDA toolkit |
| LPIPS | Latest version |

---

# 🛠️ FFmpeg Installation

The experiments require an FFmpeg build with support for:

- NVIDIA NVENC encoders
- `libx264`
- `libx265`
- `libvmaf`
- `libplacebo` (optional)
- CUDA/NPP acceleration (optional)

The default Ubuntu FFmpeg package generally does **not** provide NVENC support. Therefore, a custom FFmpeg build is recommended.

---

## 1. Install Dependencies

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
```

---

# 📂 Repository Structure

```
.
├── README.md
│
├── images/
│ └── CCA.png
│
├── results/
│ └── result.png
│
├── run_SRExp_anon.sh
│ Main experiment execution script
│
├── compute_video_complexity_anon.py
│ Video complexity analysis module
│
├── rd_ladder_optimizer_anon.py
│ Rate-distortion ladder optimization module
│
└── run_lpips_anon.py
LPIPS perceptual quality evaluation
```

---

# 📊 Evaluation Metrics

The framework evaluates encoded sequences using multiple objective quality metrics:

| Metric | Purpose |
|--------|---------|
| VMAF | Perceptual video quality assessment |
| PSNR | Pixel-level fidelity |
| SSIM | Structural similarity |
| LPIPS | Deep perceptual similarity |

---
