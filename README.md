# Pure NVIDIA Omniverse (RTX Path Tracing) on Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kobingogo/omniverse-rtx-on-colab/blob/main/omniverse_rtx_on_colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-76B900.svg)](./LICENSE)

> **Zero Blender. Zero Three.js. Zero local RTX GPU.**  
> Unlock hardware **Vulkan 1.4 (`VK_KHR_ray_tracing_pipeline`) + Tensor Core OptiX AI Denoiser (`nvoptix.bin`)** inside Google Colab in 30 seconds (no kernel modifications) and run native **NVIDIA Omniverse (`isaacsim==6.2.0.0`) Headless RTX Path Tracing** on NVIDIA's official **Vera Rubin NVL72**, **GB300 NVL72 (10.3M-poly liquid-cooled cutaway)**, and **Vertiv XDU1350 1.35 MW CDU** OpenUSD + `.mdl` assets.

![Before: Three.js WebGL vs After: Pure NVIDIA Omniverse RTX on Google Colab](./assets/card1_threejs_vs_omniverse.png)

![Twin 144-GPU NVIDIA GB300 NVL72 Liquid-Cooled Cutaway Path-Traced inside Google Colab](./assets/hero_gb300_cutaway.png)

---

## How the 30-Second Unlock Works (Zero Kernel Changes)

Standard Google Colab GPU containers ship with the NVIDIA host kernel driver (e.g. `580.82.07`) and CUDA runtime, but **omit userspace Vulkan, GLX, RTCore, and OptiX graphics libraries**, causing Omniverse Kit to crash immediately with `vkCreateInstance: Found no drivers!`.

Our 30-second bootstrap fixes this purely in userspace:
1. Reads the exact host driver version from `nvidia-smi` (e.g. `580.82.07`).
2. Downloads NVIDIA's official matching `.run` installer over IPv4 and runs `--extract-only` (zero kernel module touch).
3. Copies 13 userspace `.so` libraries (`libGLX_nvidia`, `libEGL_nvidia`, `libnvidia-rtcore`, `libnvoptix`, etc.), registers `/etc/vulkan/icd.d/nvidia_icd.json` + `10_nvidia.json`, and installs **`/usr/share/nvidia/nvoptix.bin`** (60.9 MB Tensor Core OptiX AI Denoiser weights).
4. Runs `ldconfig` → `vulkaninfo` immediately reports **Vulkan 1.4.312** + **`VK_KHR_ray_tracing_pipeline`**.
5. Installs official **`isaacsim[all,extscache]==6.2.0.0`** into an isolated Python 3.12 virtualenv via `uv` (`~100s`) and runs headless Path Tracing with `MPLBACKEND=Agg`.

---

## Verified Benchmarks (Google Colab L4 & G4 Blackwell)

| Stage | Colab L4 (23 GiB Ada RTX) | Colab G4 (96 GiB RTX PRO 6000 Blackwell) |
| :--- | :---: | :---: |
| Unlock Vulkan 1.4 RTX + OptiX `nvoptix.bin` | `28.6s` | `28.5s` |
| Download 33 Official OpenUSD + `.mdl` + 4K Textures | `9.9s` | `2.1s` |
| `uv` Install `isaacsim[all,extscache]==6.2.0.0` (169 pkgs) | `101s` | `115s` |
| Cold MDL / RTX Shader Compile (15 OpenUSD Racks) | `~3.8m` (`15.1 GiB RAM`) | **`77s`** (`17.3 GiB RAM`) |
| **1920×1080 RTX Path Tracing + OptiX Denoiser** | **`~2.2s / shot` (96 SPP)** | **`4.3s / frame` (288 SPP, 288 frames → 12s MP4)** |

> **GPU Note**: Use **L4** (best price/perf), **G4 Blackwell** (fastest), or **T4** (supported, slower initial 2-core shader compile). Avoid **A100 / H100** which lack hardware RT Cores.

---

## Bonus: Upstream NVIDIA SimReady DSX OpenUSD Bug Auto-Fixed

While inspecting the newly published `nvidia/simready-dsx` (`VR_nvl72/simready_usd/geometry/vera_rubin_geometry.usd`, Nov 23, 2026), we caught an upstream bug where **`/world/Network_Bezel_Continuous`** mistakenly carries `!resetXformStack!`, causing the network switch bezel to detach from instanced racks and float at world origin `(0, 0, 2.2)`.

![Upstream NVIDIA SimReady DSX Floating Bezel Bug Before & After 6-Line Python Fix](./assets/card2_nvidia_usd_bug_fix.png)

Both [`scripts/03_render_dsx_video_rtx.py`](./scripts/03_render_dsx_video_rtx.py) and [`omniverse_rtx_on_colab.ipynb`](./omniverse_rtx_on_colab.ipynb) automatically sanitize `SetResetXformStack(False)` into a sibling `*_clean.usd` layer before staging so every bezel snaps cleanly onto its rack.

---

## Quick Start

### Option A — 1-Click Google Colab Notebook (Recommended)
Click [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kobingogo/omniverse-rtx-on-colab/blob/main/omniverse_rtx_on_colab.ipynb), select **Runtime → Change runtime type → L4 GPU** (or G4), and click **Run all**.
- Set `MODE = "preview"` in Step 3 for 3 quick 1080p hero stills.
- Set `MODE = "full"` in Step 3 to render the complete 288-frame (12s @ 24fps, 1920×1080) H.264 MP4 video.

### Option B — Headless CLI (`google-colab-cli`)
```bash
colab new --gpu L4 -s omniverse   # or --gpu G4 for fastest 288-SPP video
colab exec --timeout 600 -s omniverse -f scripts/01_setup_omniverse_colab.py
colab exec --timeout 900 -s omniverse -f scripts/03_render_dsx_video_rtx.py
colab download -s omniverse /content/omniverse_dsx_ai_factory_1080p.mp4 ./renders/
colab stop -s omniverse
```

---

## Official OpenUSD Assets Used (CC BY 4.0)
- [`nvidia/simready-dsx`](https://huggingface.co/datasets/nvidia/simready-dsx) — `VR_nvl72` (**Vera Rubin NVL72**: 227 kW DC, 96% liquid cooling, `Golden_Shadow_v002` + `OmniPBR_ClearCoat.mdl`) & `GB300` (**GB300 NVL72**: 136 kW DC, 10.3M-poly internal cutaway).
- [`Vertiv/simready-assets`](https://huggingface.co/datasets/Vertiv/simready-assets) — `XDU1350` (1.35 MW Liquid-to-Liquid CDU).
