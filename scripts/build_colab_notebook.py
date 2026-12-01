#!/usr/bin/env python3
"""Generate a clean, GitHub/Google-Colab-ready .ipynb notebook for running pure
NVIDIA Omniverse (Isaac Sim 6.2) Hardware RTX Path Tracing + OptiX AI Denoiser
directly inside Google Colab (T4 / L4 / G4) — zero Blender, zero local RTX GPU!
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_NB = ROOT / "omniverse_rtx_on_colab.ipynb"


def md_cell(text: str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code_cell(code: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().splitlines()],
    }


CELL_1_MD = """
# Pure NVIDIA Omniverse (RTX Path Tracing) on Google Colab — Zero Blender, Zero Local RTX GPU

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kobingogo/omniverse-rtx-on-colab/blob/main/omniverse_rtx_on_colab.ipynb)

Most developers think **NVIDIA Omniverse / Isaac Sim RTX Path Tracing** cannot run on Google Colab because Colab's container strips userspace Vulkan/GLX/OptiX graphics libraries (`vkCreateInstance: Found no drivers!`).

This notebook unlocks **hardware Vulkan 1.4 + `VK_KHR_ray_tracing_pipeline` + OptiX AI Denoiser (`nvoptix.bin`)** inside any Colab RTX GPU (`L4` recommended, `G4` Blackwell fastest, `T4` also supported) with **zero kernel modifications**, installs official **`isaacsim[all,extscache]==6.2.0.0`**, and renders NVIDIA's brand-new official **OpenUSD + MDL AI Factory assets** (`nvidia/simready-dsx` **Vera Rubin NVL72** & **GB300 NVL72** + `Vertiv/simready-assets` **XDU1350 1.35 MW Liquid CDU**) straight to **1080p stills or a 12s 24fps GTC Keynote video**.

### Runtime Requirements
- **GPU**: `L4` (23 GiB Ada RTX, 52 GiB RAM — **best price/perf**: ~2.3s/frame @ 1080p warm cache, ~0.35 CU total) or `G4` (96 GiB Blackwell RTX PRO 6000) or `T4` (works, slower initial 2-core shader compile).
- **Avoid**: `A100` / `H100` (datacenter compute GPUs without hardware RT Cores).
"""

CELL_2_MD = """
## Step 1 — Unlock Hardware Vulkan 1.4 RTX + OptiX AI Denoiser (~30s)
Extracts the **exact version-matched** NVIDIA userspace libraries (`libGLX_nvidia`, `libnvidia-rtcore`, `libnvoptix`, `nvidia_icd.json`, and 60.9 MB `nvoptix.bin` AI denoiser weights) from NVIDIA's official `.run` installer via `--extract-only` (no kernel touch!).
"""

CELL_2_CODE = r"""
import shutil, subprocess, time
from pathlib import Path

t0 = time.time()
def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Failed ({p.returncode}): {cmd}\n{p.stderr[-1500:]}")
    return (p.stdout + p.stderr).strip()

gpu = sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
ver = sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader").splitlines()[0].strip()
print(f"GPU: {gpu} | Driver: {ver}")

if not Path("/etc/vulkan/icd.d/nvidia_icd.json").exists():
    # Force IPv4 because Colab containers sometimes stall on IPv6
    sh("apt-get -o Acquire::ForceIPv4=true update -qq && "
       "apt-get -o Acquire::ForceIPv4=true install -y -qq libvulkan1 vulkan-tools libglvnd0 libegl1 libglu1-mesa libxt6 libxmu6 ffmpeg >/dev/null 2>&1")
    run_file = Path(f"/tmp/NVIDIA-Linux-x86_64-{ver}.run")
    for url in (
        f"https://us.download.nvidia.com/tesla/{ver}/NVIDIA-Linux-x86_64-{ver}.run",
        f"https://us.download.nvidia.com/XFree86/Linux-x86_64/{ver}/NVIDIA-Linux-x86_64-{ver}.run",
    ):
        if subprocess.run(["curl", "-4", "-fsSL", url, "-o", str(run_file)]).returncode == 0 and run_file.stat().st_size > 50_000_000:
            break
    ext = Path("/tmp/nv_userspace")
    shutil.rmtree(ext, ignore_errors=True)
    sh(f"sh {run_file} --extract-only --target {ext}")
    run_file.unlink(missing_ok=True)

    dst = Path("/usr/lib/x86_64-linux-gnu")
    prefixes = (
        "libGLX_nvidia.so", "libEGL_nvidia.so", "libGLESv1_CM_nvidia.so", "libGLESv2_nvidia.so",
        "libnvidia-glcore.so", "libnvidia-glsi.so", "libnvidia-glvkspirv.so", "libnvidia-tls.so",
        "libnvidia-rtcore.so", "libnvoptix.so", "libnvidia-gpucomp.so", "libnvidia-eglcore.so",
        "libnvidia-vulkan-producer.so",
    )
    for f in ext.iterdir():
        if f.is_file() and f.name.startswith(prefixes):
            shutil.copy2(f, dst / f.name)
            base = f.name.split(".so")[0]
            for suf in (".so.0", ".so.1", ".so"):
                lnk = dst / f"{base}{suf}"
                if not lnk.exists():
                    try: lnk.symlink_to(f.name)
                    except FileExistsError: pass

    Path("/etc/vulkan/icd.d").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ext / "nvidia_icd.json", "/etc/vulkan/icd.d/nvidia_icd.json")
    Path("/usr/share/glvnd/egl_vendor.d").mkdir(parents=True, exist_ok=True)
    if (ext / "10_nvidia.json").exists():
        shutil.copy2(ext / "10_nvidia.json", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    Path("/usr/share/nvidia").mkdir(parents=True, exist_ok=True)
    for ob in ext.rglob("nvoptix.bin"):
        shutil.copy2(ob, "/usr/share/nvidia/nvoptix.bin")
        print(f"Installed OptiX AI Denoiser weights: {ob.stat().st_size/1e6:.1f} MB")
        break
    shutil.rmtree(ext, ignore_errors=True)
    sh("ldconfig")

print(sh("VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json vulkaninfo 2>&1 | grep -E 'deviceName|VK_KHR_ray_tracing_pipeline' | head -n 4"))
print(f"Done in {time.time()-t0:.1f}s")
"""

CELL_3_MD = """
## Step 2 — Download Official NVIDIA DSX + Vertiv OpenUSD/MDL Assets & Install Isaac Sim 6.2 (~2 min on L4)
Downloads unmodified official OpenUSD + `.mdl` + 4K PBR texture packages (`CC BY 4.0`) from Hugging Face:
- **`nvidia/simready-dsx`** → `VR_nvl72` (Vera Rubin NVL72, 227 kW, `Golden_Shadow_v002` + `OmniPBR_ClearCoat.mdl`) & `GB300` (10.3M-poly 72-GPU liquid-cooled cutaway)
- **`Vertiv/simready-assets`** → `XDU1350` (1.35 MW Liquid-to-Liquid CDU)

Then installs **`isaacsim[all,extscache]==6.2.0.0`** into an isolated Python 3.12 virtualenv via `uv`.
"""

CELL_3_CODE = r"""
import json, os, shutil, subprocess, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

t0 = time.time()
RAW_ROOT = Path("/content/dsx_usd")
TARGETS = [
    ("nvidia/simready-dsx", "VR_nvl72"),
    ("nvidia/simready-dsx", "GB300"),
    ("Vertiv/simready-assets", "XDU1350"),
]

def fetch_tree(repo, folder):
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{folder}?recursive=true"
    out = subprocess.check_output(["curl", "-4", "-fsSL", url], timeout=45)
    return [x for x in json.loads(out.decode()) if x.get("type") == "file"]

def download_one(args):
    repo, path, size = args
    dest = RAW_ROOT / repo.replace("/", "__") / path
    if dest.exists() and size > 0 and dest.stat().st_size == size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(path, safe='/')}"
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    subprocess.run(["curl", "-4", "-fsSL", "--retry", "3", url, "-o", str(tmp)], check=True, timeout=180)
    tmp.replace(dest)

jobs = [(r, f["path"], f.get("size", 0)) for r, fld in TARGETS for f in fetch_tree(r, fld) if "/.thumbs/" not in f["path"] and "/.metadata/" not in f["path"]]
with ThreadPoolExecutor(max_workers=10) as pool:
    list(pool.map(download_one, jobs))
print(f"[{time.time()-t0:.1f}s] Downloaded {len(jobs)} official USD/MDL files")

uv_bin = shutil.which("uv") or "/root/.local/bin/uv"
if not Path(uv_bin).exists():
    subprocess.run("curl -4 -LsSf https://astral.sh/uv/install.sh | sh", shell=True, check=True)
if not Path("/content/omni_py312/bin/python").exists():
    subprocess.run(f"{uv_bin} venv /content/omni_py312 --python 3.12", shell=True, check=True)

env = os.environ.copy()
env["UV_HTTP_TIMEOUT"] = "300"
subprocess.run(
    f"{uv_bin} pip install --python /content/omni_py312/bin/python "
    f"--extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match "
    f"'isaacsim[all,extscache]==6.2.0.0' pillow",
    shell=True, check=True, env=env,
)
print(f"Isaac Sim 6.2.0.0 ready in {time.time()-t0:.1f}s!")
"""

CELL_4_MD = """
## Step 3 — Render Native Omniverse RTX Path Tracing (`preview` 3 Stills or `full` 12s 1080p 24fps MP4)
Set `MODE = "preview"` (~4 min cold shader compile on L4, then ~2.3s/frame) to preview 3 hero keyframes first, or `MODE = "full"` (~6 min warm cache) to render all **288 frames (12s @ 24fps, 1920×1080)** and export a broadcast H.264 MP4!

> **Tip**: Because the render runs in a clean `/content/omni_py312/bin/python` subprocess with `MPLBACKEND=Agg`, your Colab Jupyter kernel stays 100% responsive and clean.
"""

# Embed the exact inner render script directly from scripts/03_render_dsx_video_rtx.py!
video_launcher = (ROOT / "scripts/03_render_dsx_video_rtx.py").read_text(encoding="utf-8")
marker_start = "RENDER_SCRIPT.write_text(r'''"
marker_end = "''')\n\nenv = os.environ.copy()"
s_idx = video_launcher.index(marker_start) + len(marker_start)
e_idx = video_launcher.index(marker_end)
inner_code = video_launcher[s_idx:e_idx].strip()

CELL_4_CODE = f'''
import os, subprocess
from pathlib import Path

MODE = "preview"  # Change to "full" for 288-frame 12s 1080p 24fps MP4!

Path("/content/render_dsx_video_inner.py").write_text(r\'\'\'
{inner_code}
\'\'\')

env = os.environ.copy()
env.update({{
    "OMNI_KIT_ACCEPT_EULA": "YES",
    "VK_ICD_FILENAMES": "/etc/vulkan/icd.d/nvidia_icd.json",
    "__GLX_VENDOR_LIBRARY_NAME": "nvidia",
    "MPLBACKEND": "Agg",
    "OMNI_VIDEO_MODE": MODE,
}})

subprocess.run(["/content/omni_py312/bin/python", "/content/render_dsx_video_inner.py"], env=env, check=True)
'''

CELL_5_MD = """
## Step 4 — Display Rendered 1080p Stills / Video Inline
"""

CELL_5_CODE = r"""
from IPython.display import Image as IPyImage, Video, display
from pathlib import Path

mp4 = Path("/content/omniverse_dsx_ai_factory_1080p.mp4")
if mp4.exists():
    print(f"Video ready: {mp4} ({mp4.stat().st_size/1e6:.2f} MB)")
    display(Video(str(mp4), embed=True, width=960))
else:
    for p in sorted(Path("/content").glob("preview_*.png")):
        print(p.name)
        display(IPyImage(filename=str(p), width=960))
"""

nb = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {
            "provenance": [],
            "gpuType": "L4",
            "machine_shape": "hm",
        },
        "kernelspec": {
            "name": "python3",
            "display_name": "Python 3",
        },
        "language_info": {
            "name": "python",
        },
        "accelerator": "GPU",
    },
    "cells": [
        md_cell(CELL_1_MD),
        md_cell(CELL_2_MD),
        code_cell(CELL_2_CODE),
        md_cell(CELL_3_MD),
        code_cell(CELL_3_CODE),
        md_cell(CELL_4_MD),
        code_cell(CELL_4_CODE),
        md_cell(CELL_5_MD),
        code_cell(CELL_5_CODE),
    ],
}

OUT_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Wrote {OUT_NB} ({OUT_NB.stat().st_size/1024:.1f} KB, {len(nb['cells'])} cells)")
