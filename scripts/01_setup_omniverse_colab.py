#!/usr/bin/env python3
"""
Step 1 on Colab GPU (L4 / T4 High-RAM / G4):
1. Unlocks hardware Vulkan 1.4 + VK_KHR_ray_tracing_pipeline by installing
   exact version-matched NVIDIA userspace graphics/RT-core libraries (no kernel changes).
2. Installs uv + Python 3.12 venv + official NVIDIA Isaac Sim 6.2.0.0 (`isaacsim[all,extscache]`).
3. Downloads official NVIDIA SimReady DSX (`VR_nvl72`, `GB300`) and Vertiv (`XDU1350`)
   OpenUSD + MDL packages at datacenter fiber speed.
"""
import json
import os
import shutil
import subprocess
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

t0 = time.time()


def sh(cmd, check=True, env=None):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env)
    if check and p.returncode != 0:
        raise RuntimeError(f"CMD FAILED ({p.returncode}): {cmd}\nSTDOUT:\n{p.stdout[-2000:]}\nSTDERR:\n{p.stderr[-2000:]}")
    return (p.stdout + ("\n" + p.stderr if p.stderr else "")).strip()


gpu = sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
ver = sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader").splitlines()[0].strip()
ram = sh("free -h | grep Mem")
print(f"=== [0/3] GPU: {gpu} | Driver: {ver} | {ram} ===", flush=True)

# ── 1. Unlock Vulkan 1.4 + Hardware RTX Ray Tracing ───────────────────────
if not Path("/etc/vulkan/icd.d/nvidia_icd.json").exists():
    print("\n=== [1/3] Unlocking Hardware Vulkan RTX Userspace Libraries ===", flush=True)
    sh(
        "apt-get -o Acquire::ForceIPv4=true update -qq && "
        "apt-get -o Acquire::ForceIPv4=true install -y -qq libvulkan1 vulkan-tools libglvnd0 libegl1 libglu1-mesa libxt6 libxmu6 >/dev/null 2>&1"
    )
    run_file = Path(f"/tmp/NVIDIA-Linux-x86_64-{ver}.run")
    urls = [
        f"https://us.download.nvidia.com/tesla/{ver}/NVIDIA-Linux-x86_64-{ver}.run",
        f"https://us.download.nvidia.com/XFree86/Linux-x86_64/{ver}/NVIDIA-Linux-x86_64-{ver}.run",
    ]
    for url in urls:
        rc = subprocess.run(["curl", "-4", "-fsSL", url, "-o", str(run_file)]).returncode
        if rc == 0 and run_file.exists() and run_file.stat().st_size > 50_000_000:
            break
    extract_dir = Path("/tmp/nv_userspace")
    shutil.rmtree(extract_dir, ignore_errors=True)
    sh(f"sh {run_file} --extract-only --target {extract_dir}")
    run_file.unlink(missing_ok=True)

    dst_lib = Path("/usr/lib/x86_64-linux-gnu")
    prefixes = (
        "libGLX_nvidia.so",
        "libEGL_nvidia.so",
        "libGLESv1_CM_nvidia.so",
        "libGLESv2_nvidia.so",
        "libnvidia-glcore.so",
        "libnvidia-glsi.so",
        "libnvidia-glvkspirv.so",
        "libnvidia-tls.so",
        "libnvidia-rtcore.so",
        "libnvoptix.so",
        "libnvidia-gpucomp.so",
        "libnvidia-eglcore.so",
        "libnvidia-vulkan-producer.so",
    )
    for f in extract_dir.iterdir():
        if f.is_file() and f.name.startswith(prefixes):
            shutil.copy2(f, dst_lib / f.name)
            base = f.name.split(".so")[0]
            for suf in (".so.0", ".so.1", ".so"):
                link = dst_lib / f"{base}{suf}"
                if not link.exists():
                    try:
                        link.symlink_to(f.name)
                    except FileExistsError:
                        pass

    Path("/etc/vulkan/icd.d").mkdir(parents=True, exist_ok=True)
    if (extract_dir / "nvidia_icd.json").exists():
        shutil.copy2(extract_dir / "nvidia_icd.json", "/etc/vulkan/icd.d/nvidia_icd.json")
    Path("/usr/share/glvnd/egl_vendor.d").mkdir(parents=True, exist_ok=True)
    if (extract_dir / "10_nvidia.json").exists():
        shutil.copy2(extract_dir / "10_nvidia.json", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    Path("/usr/share/nvidia").mkdir(parents=True, exist_ok=True)
    for optix_bin in extract_dir.rglob("nvoptix.bin"):
        shutil.copy2(optix_bin, "/usr/share/nvidia/nvoptix.bin")
        print(f"  Installed OptiX denoiser weights: /usr/share/nvidia/nvoptix.bin ({optix_bin.stat().st_size/1e6:.1f} MB)", flush=True)
        break
    shutil.rmtree(extract_dir, ignore_errors=True)
    sh("ldconfig")
    rt_check = sh("VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json vulkaninfo 2>&1 | grep -E 'deviceName|VK_KHR_ray_tracing_pipeline' | head -n 4")
    print(f"[{time.time()-t0:.1f}s] Vulkan RTX Unlocked:\n{rt_check}", flush=True)
else:
    print(f"[{time.time()-t0:.1f}s] Vulkan RTX already unlocked.", flush=True)

# ── 2. Download Official NVIDIA DSX + Vertiv OpenUSD & MDL Packages ───────
RAW_ROOT = Path("/content/dsx_usd")
RAW_ROOT.mkdir(parents=True, exist_ok=True)
TARGETS = [
    ("nvidia/simready-dsx", "VR_nvl72"),
    ("nvidia/simready-dsx", "GB300"),
    ("Vertiv/simready-assets", "XDU1350"),
]


def fetch_tree(repo: str, folder: str):
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{folder}?recursive=true"
    out = subprocess.check_output(["curl", "-4", "-fsSL", url], timeout=45)
    return [x for x in json.loads(out.decode("utf-8")) if x.get("type") == "file"]


def download_one(args):
    repo, path, size = args
    dest = RAW_ROOT / repo.replace("/", "__") / path
    if dest.exists() and size > 0 and dest.stat().st_size == size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    q = urllib.parse.quote(path, safe="/")
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{q}"
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    subprocess.run(["curl", "-4", "-fsSL", "--retry", "3", url, "-o", str(tmp)], check=True, timeout=180)
    tmp.replace(dest)


print("\n=== [2/3] Downloading Official Unmodified OpenUSD + MDL Packages ===", flush=True)
jobs = []
for repo, folder in TARGETS:
    for f in fetch_tree(repo, folder):
        p = f["path"]
        if "/.thumbs/" in p or "/.metadata/" in p:
            continue
        jobs.append((repo, p, f.get("size", 0)))
with ThreadPoolExecutor(max_workers=10) as pool:
    list(pool.map(download_one, jobs))
print(f"[{time.time()-t0:.1f}s] Downloaded {len(jobs)} official USD/MDL/4K-texture files", flush=True)

# ── 3. Install uv + Python 3.12 + NVIDIA Isaac Sim 6.2.0.0 ────────────────
print("\n=== [3/3] Installing uv + Python 3.12 + NVIDIA Isaac Sim 6.2.0.0 ===", flush=True)
uv_bin = shutil.which("uv") or "/root/.local/bin/uv"
if not Path(uv_bin).exists():
    sh("curl -4 -LsSf https://astral.sh/uv/install.sh | sh")

venv_py = Path("/content/omni_py312/bin/python")
if not venv_py.exists():
    sh(f"{uv_bin} venv /content/omni_py312 --python 3.12")

# Install isaacsim core + extscache + Pillow using uv parallel wheel installer
import threading

env = os.environ.copy()
env["UV_HTTP_TIMEOUT"] = "300"
env["PIP_EXTRA_INDEX_URL"] = "https://pypi.nvidia.com"
cmd = (
    f"{uv_bin} pip install --python /content/omni_py312/bin/python "
    f"--extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match "
    f"'isaacsim[all,extscache]==6.2.0.0' pillow"
)
proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
tail = []
done_evt = threading.Event()


def heartbeat():
    while not done_evt.wait(20.0):
        print(f"  [{time.time()-t0:.0f}s] uv still downloading/installing isaacsim...", flush=True)


hb = threading.Thread(target=heartbeat, daemon=True)
hb.start()
assert proc.stdout is not None
for line in proc.stdout:
    s = line.strip()
    if s:
        tail.append(s)
        if len(tail) > 60:
            tail.pop(0)
    if any(k in s for k in ("Resolved ", "Prepared ", "Installed ", "Audited ", "Downloading", "error:", "Error")):
        print(" ", s, flush=True)
rc = proc.wait()
done_evt.set()
if rc != 0:
    print("\n--- LAST 40 LINES OF UV OUTPUT ---", flush=True)
    for l in tail[-40:]:
        print(" ", l, flush=True)
    raise RuntimeError(f"uv pip install isaacsim failed with code {rc}")

print(f"\n=== SETUP COMPLETE in {time.time()-t0:.1f}s! Ready for Pure Omniverse RTX Path Tracing ===", flush=True)
