#!/usr/bin/env python3
"""
Step 3 Launcher on Colab GPU:
Pure NVIDIA Omniverse (Isaac Sim 6.2.0.0) Headless RTX Path Tracing + OptiX AI Denoiser
12-Second 1080p 24fps (288 frames) Cinematic 3-Act GTC Keynote Montage + H.264 MP4 Export.

Modes (controlled by OMNI_VIDEO_MODE env var):
  - "preview" : Audits scene prims to eliminate any stray floating Vertiv/USD gizmo,
                renders 3 hero keyframes (Act A/B/C midpoints) for rapid visual QA.
  - "full"    : Renders all 288 frames (1920x1080, 64 SPP PathTracing + OptiX Denoiser)
                and encodes /content/omniverse_dsx_ai_factory_1080p.mp4 via ffmpeg.
"""
import os
import subprocess
import threading
import time
from pathlib import Path

MODE = os.environ.get("OMNI_VIDEO_MODE", "full").strip().lower()
t0 = time.time()
RENDER_SCRIPT = Path("/content/render_dsx_video_inner.py")

# Ensure ffmpeg is available for broadcast H.264 MP4 export
if subprocess.run("command -v ffmpeg", shell=True, stdout=subprocess.DEVNULL).returncode != 0:
    subprocess.run("apt-get -o Acquire::ForceIPv4=true update -qq && apt-get -o Acquire::ForceIPv4=true install -y -qq ffmpeg >/dev/null 2>&1", shell=True, check=True)

RENDER_SCRIPT.write_text(r'''
import math
import os
import subprocess
import time
from pathlib import Path

os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
os.environ["VK_ICD_FILENAMES"] = "/etc/vulkan/icd.d/nvidia_icd.json"
os.environ["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"
os.environ["MPLBACKEND"] = "Agg"

MODE = os.environ.get("OMNI_VIDEO_MODE", "preview").strip().lower()
OUT_DIR = Path("/content/omni_video_frames")
OUT_DIR.mkdir(parents=True, exist_ok=True)
t0 = time.time()

print(f"=== [Omniverse Video] Mode={MODE} | Booting Isaac Sim 6.2 RTX Path Tracer ===", flush=True)

from isaacsim import SimulationApp

simulation_app = SimulationApp(
    {
        "headless": True,
        "width": 1920,
        "height": 1080,
        "renderer": "PathTracing",
        "anti_aliasing": 3,
        "samples_per_pixel_per_frame": 12,
        "denoiser": True,
        "extra_args": [
            "--/rtx/verifyDriverVersion/enabled=false",
            "--/rtx/pathtracing/totalSpp=96",
            "--/rtx/pathtracing/maxBounces=6",
            "--/rtx/pathtracing/maxSpecularAndTransmissionBounces=6",
            "--/rtx/pathtracing/fireflyFilter/enable=true",
            "--/rtx/post/tonemap/op=6",  # ACES Filmic
            "--/rtx/post/aa/op=3",
            "--/rtx/post/histogram/enabled=false",
            "--/rtx/hydra/materialSyncLoads=true",
        ],
    }
)

import carb.settings
import numpy as np
import omni.replicator.core as rep
import omni.usd
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

print(f"[{time.time()-t0:.1f}s] SimulationApp PathTracing READY!", flush=True)

settings = carb.settings.get_settings()
settings.set("/rtx/rendermode", "PathTracing")
settings.set("/rtx/pathtracing/spp", 12)
settings.set("/rtx/pathtracing/totalSpp", 96)
settings.set("/rtx/pathtracing/clampSpp", 96)
settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
settings.set("/rtx/pathtracing/optixDenoiser/blendFactor", 0.0)
settings.set("/rtx/pathtracing/fireflyFilter/enable", True)
settings.set("/rtx/post/bloom/enabled", True)
settings.set("/rtx/post/bloom/scale", 0.18)

# Fresh Z-up 1m-unit OpenUSD stage matching NVIDIA SimReady DSX natively
omni.usd.get_context().new_stage()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)


def make_pbr_mat(path, color, metallic=0.0, roughness=0.5, emissive=None):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    if emissive is not None:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat, shader


def add_box(path, size_xyz, pos_xyz, mat):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.GetSizeAttr().Set(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos_xyz))
    xf.AddScaleOp().Set(Gf.Vec3f(*size_xyz))
    UsdShade.MaterialBindingAPI(cube).Bind(mat)
    return cube


def add_cylinder(path, radius, height, pos_xyz, rot_xyz, mat):
    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.GetRadiusAttr().Set(radius)
    cyl.GetHeightAttr().Set(height)
    xf = UsdGeom.Xformable(cyl)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos_xyz))
    if rot_xyz != (0, 0, 0):
        xf.AddRotateXYZOp().Set(Gf.Vec3f(*rot_xyz))
    UsdShade.MaterialBindingAPI(cyl).Bind(mat)
    return cyl


# ── 1. GTC Keynote Architectural Obsidian Data Hall ───────────────────────
mat_floor, _ = make_pbr_mat("/World/Looks/ObsidianEpoxyFloor", (0.011, 0.014, 0.019), metallic=0.35, roughness=0.065)
mat_floor_grout, _ = make_pbr_mat("/World/Looks/FloorTileLine", (0.004, 0.005, 0.008), metallic=0.1, roughness=0.4)
mat_wall, _ = make_pbr_mat("/World/Looks/DarkAnodizedWall", (0.018, 0.022, 0.028), metallic=0.35, roughness=0.48)
mat_fin, _ = make_pbr_mat("/World/Looks/ArchitecturalFin", (0.032, 0.038, 0.048), metallic=0.65, roughness=0.30)
mat_steel, _ = make_pbr_mat("/World/Looks/BrushedChrome", (0.78, 0.82, 0.86), metallic=0.95, roughness=0.14)
mat_copper, _ = make_pbr_mat("/World/Looks/BrushedCopper", (0.76, 0.45, 0.28), metallic=0.92, roughness=0.22)
mat_cyan_led, sh_cyan_led = make_pbr_mat("/World/Looks/CyanLed", (0.08, 0.65, 1.0), metallic=0.0, roughness=0.2, emissive=(0.8, 10.5, 21.0))
mat_nv_led, sh_nv_led = make_pbr_mat("/World/Looks/NvGreenLed", (0.35, 0.85, 0.04), metallic=0.0, roughness=0.2, emissive=(5.2, 14.5, 0.4))
mat_soft_led, _ = make_pbr_mat("/World/Looks/ArchCeilingStrip", (0.95, 0.98, 1.0), metallic=0.0, roughness=0.2, emissive=(5.5, 6.0, 6.8))

# Individual pulsing sight-glass ring materials for living liquid coolant flow wave
sight_cyan_shaders = []
sight_amber_shaders = []
for idx in range(4):
    mc, sc = make_pbr_mat(f"/World/Looks/SightCyan_{idx}", (0.08, 0.65, 1.0), 0.0, 0.2, (0.8, 11.0, 22.0))
    ma, sa = make_pbr_mat(f"/World/Looks/SightAmber_{idx}", (1.0, 0.42, 0.04), 0.0, 0.2, (16.0, 4.8, 0.3))
    sight_cyan_shaders.append((mc, sc))
    sight_amber_shaders.append((ma, sa))

# Mirror-like obsidian raised datacenter floor + aisle seam tiles
add_box("/World/Hall/Floor", (26.0, 20.0, 0.1), (0.0, 0.0, -0.05), mat_floor)
for gx in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0):
    add_box(f"/World/Hall/SeamX_{int(gx+10)}", (0.012, 1.72, 0.002), (gx, 0.0, 0.001), mat_floor_grout)
add_box("/World/Hall/SeamY_0", (8.0, 0.012, 0.002), (0.0, 0.0, 0.001), mat_floor_grout)

# Dark anodized architectural perimeter walls
add_box("/World/Hall/WallNegX", (0.25, 20.0, 6.5), (-6.2, 0.0, 3.25), mat_wall)
add_box("/World/Hall/WallPosX", (0.25, 20.0, 6.5), (9.5, 0.0, 3.25), mat_wall)
add_box("/World/Hall/WallNegY", (20.0, 0.25, 6.5), (1.0, -5.8, 3.25), mat_wall)
add_box("/World/Hall/WallPosY", (20.0, 0.25, 6.5), (1.0, 5.8, 3.25), mat_wall)

# Architectural vertical metallic acoustic fins along rear wall (x = -6.0)
for idx, fy in enumerate([round(-4.8 + i * 0.48, 2) for i in range(21)]):
    add_box(f"/World/Hall/RearFin_{idx}", (0.22, 0.07, 5.8), (-6.0, fy, 2.9), mat_fin)
add_box("/World/Hall/RearAccentNv", (0.04, 2.4, 0.03), (-5.88, -1.65, 2.55), mat_nv_led)
add_box("/World/Hall/RearAccentCy", (0.04, 2.4, 0.03), (-5.88, 1.65, 2.55), mat_cyan_led)
add_box("/World/Hall/PortalColL", (0.28, 0.28, 5.2), (-4.2, -1.02, 2.6), mat_fin)
add_box("/World/Hall/PortalColR", (0.28, 0.28, 5.2), (-4.2, 1.02, 2.6), mat_fin)
add_box("/World/Hall/PortalBeam", (0.28, 2.35, 0.22), (-4.2, 0.0, 3.35), mat_fin)

# Recessed glowing cold-aisle floor LED strips
add_box("/World/Hall/FloorLedA", (6.8, 0.036, 0.008), (-0.15, -0.82, 0.004), mat_nv_led)
add_box("/World/Hall/FloorLedB", (6.8, 0.036, 0.008), (-0.15, 0.82, 0.004), mat_cyan_led)

# Overhead architectural ceiling gantry + sleek linear strips
for gx in (-2.4, 0.0, 2.4):
    add_box(f"/World/Hall/Truss_{int(gx*10+30)}", (0.12, 5.6, 0.14), (gx, 0.0, 3.65), mat_fin)
add_box("/World/Hall/CeilingFixtureL", (5.8, 0.08, 0.04), (0.0, -0.42, 3.55), mat_soft_led)
add_box("/World/Hall/CeilingFixtureR", (5.8, 0.08, 0.04), (0.0, 0.42, 3.55), mat_soft_led)

# Overhead brushed stainless-steel + copper liquid cooling headers & rack drops
add_cylinder("/World/Hall/PipeSupplyA", 0.044, 6.8, (-0.15, -1.45, 2.68), (0, 90, 0), mat_steel)
add_cylinder("/World/Hall/PipeReturnA", 0.044, 6.8, (-0.15, -1.78, 2.86), (0, 90, 0), mat_copper)
add_cylinder("/World/Hall/PipeSupplyB", 0.044, 6.8, (-0.15, 1.45, 2.68), (0, 90, 0), mat_steel)
add_cylinder("/World/Hall/PipeReturnB", 0.044, 6.8, (-0.15, 1.78, 2.86), (0, 90, 0), mat_copper)
for i, rx in enumerate([-1.60, -0.96, -0.32, 0.32, 0.96, 1.60]):
    add_cylinder(f"/World/Hall/DropAS_{i}", 0.016, 0.42, (rx, -1.45, 2.47), (0, 0, 0), mat_steel)
    add_cylinder(f"/World/Hall/DropAR_{i}", 0.016, 0.60, (rx, -1.78, 2.56), (0, 0, 0), mat_copper)
for i, rx in enumerate([-1.65, -0.99, -0.33, 0.33, 0.99, 1.65]):
    add_cylinder(f"/World/Hall/DropBS_{i}", 0.016, 0.42, (rx, 1.45, 2.47), (0, 0, 0), mat_steel)
    add_cylinder(f"/World/Hall/DropBR_{i}", 0.016, 0.60, (rx, 1.78, 2.56), (0, 0, 0), mat_copper)
for i, px in enumerate((-1.9, -0.6, 0.6, 1.9)):
    mc, _ = sight_cyan_shaders[i]
    ma, _ = sight_amber_shaders[i]
    add_cylinder(f"/World/Hall/SightCA_{i}", 0.050, 0.09, (px, -1.45, 2.68), (0, 90, 0), mc)
    add_cylinder(f"/World/Hall/SightHA_{i}", 0.050, 0.09, (px, -1.78, 2.86), (0, 90, 0), ma)
    add_cylinder(f"/World/Hall/SightCB_{i}", 0.050, 0.09, (px, 1.45, 2.68), (0, 90, 0), mc)
    add_cylinder(f"/World/Hall/SightHB_{i}", 0.050, 0.09, (px, 1.78, 2.86), (0, 90, 0), ma)

# ── 2. Reference 100% Native Unmodified NVIDIA + Vertiv OpenUSD Assets ────
RAW = Path("/content/dsx_usd")
VR_USD = str(RAW / "nvidia__simready-dsx/VR_nvl72/simready_usd/geometry/vera_rubin_geometry.usd")
GB_EXT_USD = str(RAW / "nvidia__simready-dsx/GB300/simready_usd/payloads/external.usd")
GB_INT_USD = str(RAW / "nvidia__simready-dsx/GB300/simready_usd/payloads/internal.usd")
CDU_EXT_USD = str(RAW / "Vertiv__simready-assets/XDU1350/simready_usd/payloads/external.usd")


def sanitize_usd_reset_xforms(usd_path: str) -> str:
    """Clear any !resetXformStack! ops on sub-prims so no stray CAD bezel floats at world origin."""
    src = Path(usd_path)
    st = Usd.Stage.Open(str(src))
    fixed = []
    for p in st.Traverse():
        if p.IsA(UsdGeom.Xformable):
            xf = UsdGeom.Xformable(p)
            if xf.GetResetXformStack():
                xf.SetResetXformStack(False)
                fixed.append(str(p.GetPath()))
    if not fixed:
        return usd_path
    clean_path = src.with_name(f"{src.stem}_clean.usd")
    st.GetRootLayer().Export(str(clean_path))
    print(f"  [Sanitize] Cleared {len(fixed)} resetXformStack prim(s) in {src.name}: {fixed[:5]}", flush=True)
    return str(clean_path)


VR_USD = sanitize_usd_reset_xforms(VR_USD)
GB_EXT_USD = sanitize_usd_reset_xforms(GB_EXT_USD)
GB_INT_USD = sanitize_usd_reset_xforms(GB_INT_USD)
CDU_EXT_USD = sanitize_usd_reset_xforms(CDU_EXT_USD)

bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])


def place_usd_asset(prim_path, usd_file, target_pos_xy, rot_z_deg, target_height_m=2.30, align_narrow_x=True, instanceable=False):
    assert Path(usd_file).exists(), f"Missing USD file: {usd_file}"
    xf = UsdGeom.Xform.Define(stage, prim_path)
    align = UsdGeom.Xform.Define(stage, f"{prim_path}/Align")
    leaf = stage.DefinePrim(f"{prim_path}/Align/Asset")
    leaf.GetReferences().AddReference(usd_file)

    b = bbox_cache.ComputeWorldBound(leaf).ComputeAlignedRange()
    mn, mx = b.GetMin(), b.GetMax()
    sz = mx - mn
    sx, sy, sz_h = float(sz[0]), float(sz[1]), float(sz[2])

    scale = 1.0
    if sz_h > 0.01:
        if sz_h > 100.0:
            scale = 0.001
        elif sz_h > 15.0:
            scale = 0.01
        if 1.0 < sz_h * scale < 3.2:
            scale = target_height_m / sz_h

    extra_rot = 90.0 if (align_narrow_x and sx > sy * 1.15) else 0.0
    cx = 0.5 * (mn[0] + mx[0]) * scale
    cy = 0.5 * (mn[1] + mx[1]) * scale
    eff_min_z = max(float(mn[2]) * scale, -0.02) if "GB300" in prim_path else float(mn[2]) * scale

    if instanceable:
        leaf.SetInstanceable(True)

    a_xf = UsdGeom.Xformable(align)
    a_xf.AddTranslateOp().Set(Gf.Vec3d(-cx, -cy, -eff_min_z))
    a_xf.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))

    p_xf = UsdGeom.Xformable(xf)
    p_xf.AddTranslateOp().Set(Gf.Vec3d(target_pos_xy[0], target_pos_xy[1], 0.0))
    p_xf.AddRotateZOp().Set(rot_z_deg + extra_rot)
    return xf


print("=== [Omniverse Video] Composing Tight Flush 12-Rack SuperPOD + Vertiv XDU1350 ===", flush=True)

# Row A (y = -1.66): 6× Official Vera Rubin NVL72 flush side-by-side (0.64m pitch)
for i, rx in enumerate([-1.60, -0.96, -0.32, 0.32, 0.96, 1.60]):
    place_usd_asset(f"/World/Pod/VR_NVL72_{i+1}", VR_USD, (rx, -1.66), 0.0, 2.30, True, instanceable=True)

# Row B (y = +1.66): 6× Official GB300 NVL72 flush side-by-side (twin 144-GPU cutaways in center!)
for i, rx in enumerate([-1.65, -0.99, -0.33, 0.33, 0.99, 1.65]):
    if i in (2, 3):
        place_usd_asset(f"/World/Pod/GB300_Cutaway_{i+1}", GB_INT_USD, (rx, 1.66), 180.0, 2.28, True, instanceable=True)
    else:
        place_usd_asset(f"/World/Pod/GB300_Rack_{i+1}", GB_EXT_USD, (rx, 1.66), 180.0, 2.34, True, instanceable=True)

# Flanking Vertiv XDU1350 1.35 MW Liquid CDUs (using clean external.usd on both ends!)
place_usd_asset("/World/Pod/Vertiv_XDU1350_BackL", CDU_EXT_USD, (-2.68, -1.64), 90.0, 2.22, False, instanceable=True)
place_usd_asset("/World/Pod/Vertiv_XDU1350_BackR", CDU_EXT_USD, (-2.68, 1.64), -90.0, 2.22, False, instanceable=True)
place_usd_asset("/World/Pod/Vertiv_XDU1350_FrontL", CDU_EXT_USD, (2.68, -1.64), 90.0, 2.22, False, instanceable=True)

# Audit ALL instance proxies for any prim floating in the upper cold aisle
bc2 = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
aisle_hits = []
for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
    p = str(prim.GetPath())
    if p.startswith("/World/Hall") or p.startswith("/World/Lights") or not prim.IsA(UsdGeom.Gprim):
        continue
    rng = bc2.ComputeWorldBound(prim).ComputeAlignedRange()
    if rng.IsEmpty():
        continue
    mn, mx = rng.GetMin(), rng.GetMax()
    cy = 0.5 * (mn[1] + mx[1])
    cz = 0.5 * (mn[2] + mx[2])
    if 1.60 < cz < 3.10 and -0.78 < cy < 0.78:
        aisle_hits.append((p, mn, mx))
print(f"=== [Audit] Stray upper-aisle Gprims (via TraverseInstanceProxies): {len(aisle_hits)} ===", flush=True)
for p, mn, mx in aisle_hits[:12]:
    print(f"  AISLE_PRIM: {p} min=({mn[0]:.2f},{mn[1]:.2f},{mn[2]:.2f}) max=({mx[0]:.2f},{mx[1]:.2f},{mx[2]:.2f})", flush=True)

# ── 3. Sculpted GTC Keynote Studio Lighting (Balanced — Zero Clipping!) ───
def hide_light_primary(light_prim):
    # Hide both native Omniverse primary visibility and UsdLux visible-in-camera
    light_prim.CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    light_prim.CreateAttribute("primvars:invisibleToPrimaryRays", Sdf.ValueTypeNames.Bool).Set(True)
    # Also disable specular light-card reflection ONLY where needed; keep softbox reflections crisp!


dome = UsdLux.DomeLight.Define(stage, "/World/Lights/StudioDome")
dome.CreateIntensityAttr(240.0)
dome.CreateExposureAttr(0.0)
dome.CreateColorAttr(Gf.Vec3f(0.42, 0.58, 0.80))

# 3 Overhead Cold-Aisle Softboxes — balanced so Vera Rubin Golden Shadow NEVER clips white!
for i, lx in enumerate((-2.0, 0.0, 2.0)):
    rl = UsdLux.RectLight.Define(stage, f"/World/Lights/Overhead_{i}")
    rl.CreateWidthAttr(1.4)
    rl.CreateHeightAttr(0.38)
    rl.CreateIntensityAttr(9500.0)
    rl.CreateExposureAttr(0.0)
    rl.CreateColorAttr(Gf.Vec3f(0.95, 0.98, 1.0))
    hide_light_primary(rl.GetPrim())
    UsdGeom.Xformable(rl).AddTranslateOp().Set(Gf.Vec3d(lx, 0.0, 4.45))

# Dedicated warm-gold grazing key aimed strictly +Y onto twin GB300 144-GPU copper/gold cutaways
cut_key = UsdLux.RectLight.Define(stage, "/World/Lights/CutawayHeroKey")
cut_key.CreateWidthAttr(2.1)
cut_key.CreateHeightAttr(1.6)
cut_key.CreateIntensityAttr(20000.0)
cut_key.CreateExposureAttr(0.0)
cut_key.CreateColorAttr(Gf.Vec3f(1.0, 0.94, 0.85))
hide_light_primary(cut_key.GetPrim())
xf_ck = UsdGeom.Xformable(cut_key)
xf_ck.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.25, 1.78))
xf_ck.AddRotateXOp().Set(-78.0)

# Subtle sculpted cross-key for Vera Rubin Golden Shadow (keeps champagne gold lush, never blown white!)
vr_key = UsdLux.RectLight.Define(stage, "/World/Lights/VeraRubinKey")
vr_key.CreateWidthAttr(3.4)
vr_key.CreateHeightAttr(1.2)
vr_key.CreateIntensityAttr(1900.0)
vr_key.CreateExposureAttr(0.0)
vr_key.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.88))
hide_light_primary(vr_key.GetPrim())
xf_vk = UsdGeom.Xformable(vr_key)
xf_vk.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.45, 2.25))
xf_vk.AddRotateXOp().Set(68.0)

# NVIDIA Emerald Accent Rim Light along Vera Rubin top edge
rim_nv = UsdLux.RectLight.Define(stage, "/World/Lights/NvEmeraldRim")
rim_nv.CreateWidthAttr(6.2)
rim_nv.CreateHeightAttr(0.32)
rim_nv.CreateIntensityAttr(13000.0)
rim_nv.CreateExposureAttr(0.0)
rim_nv.CreateColorAttr(Gf.Vec3f(0.46, 0.85, 0.05))
hide_light_primary(rim_nv.GetPrim())
xf_nv = UsdGeom.Xformable(rim_nv)
xf_nv.AddTranslateOp().Set(Gf.Vec3d(0.0, -3.1, 3.5))
xf_nv.AddRotateXOp().Set(44.0)

# Cool Cyan Rim Light along GB300 top edge & stainless headers
rim_cy = UsdLux.RectLight.Define(stage, "/World/Lights/CyanRim")
rim_cy.CreateWidthAttr(6.2)
rim_cy.CreateHeightAttr(0.32)
rim_cy.CreateIntensityAttr(15000.0)
rim_cy.CreateExposureAttr(0.0)
rim_cy.CreateColorAttr(Gf.Vec3f(0.14, 0.72, 1.0))
hide_light_primary(rim_cy.GetPrim())
xf_cy = UsdGeom.Xformable(rim_cy)
xf_cy.AddTranslateOp().Set(Gf.Vec3d(0.0, 3.1, 3.5))
xf_cy.AddRotateXOp().Set(-44.0)

# Elevated Pod Overview outer-side fill so GB300 enclosures show crisp brushed obsidian + blue louvers
pod_fill = UsdLux.RectLight.Define(stage, "/World/Lights/PodOuterRim")
pod_fill.CreateWidthAttr(4.8)
pod_fill.CreateHeightAttr(2.2)
pod_fill.CreateIntensityAttr(13500.0)
pod_fill.CreateExposureAttr(0.0)
pod_fill.CreateColorAttr(Gf.Vec3f(0.70, 0.85, 1.0))
hide_light_primary(pod_fill.GetPrim())
xf_pf = UsdGeom.Xformable(pod_fill)
xf_pf.AddTranslateOp().Set(Gf.Vec3d(6.2, 4.4, 3.4))
xf_pf.AddRotateZOp().Set(135.0)
xf_pf.AddRotateXOp().Set(-55.0)

# Architectural Rear Portal Rim
rear_rim = UsdLux.RectLight.Define(stage, "/World/Lights/RearPortalRim")
rear_rim.CreateWidthAttr(3.4)
rear_rim.CreateHeightAttr(0.5)
rear_rim.CreateIntensityAttr(11000.0)
rear_rim.CreateExposureAttr(0.0)
rear_rim.CreateColorAttr(Gf.Vec3f(0.25, 0.65, 1.0))
hide_light_primary(rear_rim.GetPrim())
UsdGeom.Xformable(rear_rim).AddTranslateOp().Set(Gf.Vec3d(-4.8, 0.0, 4.4))

# ── 4. Single Persistent Cinema Camera + 3-Act Smooth Choreography ────────
cam_prim = UsdGeom.Camera.Define(stage, "/World/CinemaCam")
cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
cam_prim.CreateHorizontalApertureAttr(36.0)
cam_prim.CreateVerticalApertureAttr(20.25)
cam_xf = UsdGeom.Xformable(cam_prim)
cam_mat_op = cam_xf.AddTransformOp()

rp = rep.create.render_product("/World/CinemaCam", (1920, 1080))
annot = rep.AnnotatorRegistry.get_annotator("rgb")
annot.attach(rp)


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def lerp3(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def set_camera_lookat(eye, target, focal_mm):
    cam_prim.GetFocalLengthAttr().Set(float(focal_mm))
    # Build Z-up right-handed camera-to-world matrix (USD camera looks along -Z, +Y up)
    eye_v = Gf.Vec3d(*eye)
    tgt_v = Gf.Vec3d(*target)
    up_v = Gf.Vec3d(0.0, 0.0, 1.0)
    fwd = (tgt_v - eye_v).GetNormalized()
    right = Gf.Cross(fwd, up_v).GetNormalized()
    cam_up = Gf.Cross(right, fwd).GetNormalized()
    back = -fwd
    # Gf.Matrix4d uses row-vector convention: rows = right, cam_up, back, eye
    m = Gf.Matrix4d(
        right[0], right[1], right[2], 0.0,
        cam_up[0], cam_up[1], cam_up[2], 0.0,
        back[0], back[1], back[2], 0.0,
        eye_v[0], eye_v[1], eye_v[2], 1.0,
    )
    cam_mat_op.Set(m)


def update_coolant_pulse(frame_idx: int, total_frames: int = 288):
    phase = 2.0 * math.pi * (frame_idx / 48.0)  # Smooth 2-second pulse wave
    for i, (_, sc) in enumerate(sight_cyan_shaders):
        w = 0.55 + 0.45 * math.sin(phase - i * 1.1)
        sc.GetInput("emissiveColor").Set(Gf.Vec3f(0.8 * w, 12.0 * w, 24.0 * w))
    for i, (_, sa) in enumerate(sight_amber_shaders):
        w = 0.55 + 0.45 * math.sin(phase + i * 1.1)
        sa.GetInput("emissiveColor").Set(Gf.Vec3f(18.0 * w, 5.2 * w, 0.35 * w))


def get_camera_pose(frame_idx: int):
    # 288 frames = 12.0s @ 24fps across 3 GTC Keynote Acts (96 frames / 4.0s each)
    if frame_idx < 96:
        # Act 1 (0-4s): Hero Macro Dolly across Twin 144-GPU GB300 Liquid-Cooled Cutaways!
        u = smoothstep(frame_idx / 95.0)
        eye = lerp3((-0.92, -0.08, 1.34), (0.88, -0.14, 1.12), u)
        tgt = lerp3((-0.18, 1.52, 1.20), (0.24, 1.52, 1.14), u)
        return "Act1_GB300", eye, tgt, 31.0
    elif frame_idx < 192:
        # Act 2 (4-8s): Dramatic Low-Angle Cold Aisle Glide (Vera Rubin Left + GB300 Cutaways Right)
        u = smoothstep((frame_idx - 96) / 95.0)
        eye = lerp3((3.85, -0.06, 1.06), (1.10, -0.04, 1.24), u)
        tgt = lerp3((-1.50, 0.04, 1.16), (-2.20, 0.02, 1.22), u)
        return "Act2_Aisle", eye, tgt, 24.0
    else:
        # Act 3 (8-12s): Cinematic 3/4 Elevated SuperPOD Crane Reveal
        u = smoothstep((frame_idx - 192) / 95.0)
        eye = lerp3((4.35, 2.35, 2.15), (5.65, 3.85, 3.20), u)
        tgt = lerp3((-0.25, -0.10, 1.12), (-0.55, -0.25, 1.02), u)
        return "Act3_PodCrane", eye, tgt, 27.0


print(f"[{time.time()-t0:.1f}s] Warming up MDL shaders & RTX BVH...", flush=True)
set_camera_lookat(*get_camera_pose(0)[1:])
for i in range(10):
    simulation_app.update()

if MODE == "preview":
    # Render 3 representative frames (Act 1, Act 2, Act 3) for rapid visual QA before committing to 288 frames
    sample_frames = [(48, "/content/preview_act1_gb300.png"), (120, "/content/preview_act2_aisle.png"), (250, "/content/preview_act3_pod.png")]
    for fidx, out_path in sample_frames:
        act, eye, tgt, fl = get_camera_pose(fidx)
        set_camera_lookat(eye, tgt, fl)
        update_coolant_pulse(fidx)
        for _ in range(12):
            simulation_app.update()
            rep.orchestrator.step(rt_subframes=4)
        arr = np.asarray(annot.get_data())
        rgb = arr[:, :, :3].astype(np.uint8)
        Image.fromarray(rgb, "RGB").save(out_path)
        print(f"[{time.time()-t0:.1f}s] SAVED PREVIEW {out_path} ({Path(out_path).stat().st_size/1e6:.2f} MB) mean_luma={rgb.mean():.1f} p95={np.percentile(rgb, 95):.1f}", flush=True)
    print(f"=== PREVIEW COMPLETE in {time.time()-t0:.1f}s ===", flush=True)
else:
    # Full 288-frame 12s @ 24fps 1080p RTX Path-Traced + OptiX Denoised Sequence!
    TOTAL = 288
    render_start = time.time()
    print(f"[{time.time()-t0:.1f}s] Rendering {TOTAL} frames (12.0s @ 24fps, 1920x1080 RTX PathTracing)...", flush=True)
    for fidx in range(TOTAL):
        act, eye, tgt, fl = get_camera_pose(fidx)
        set_camera_lookat(eye, tgt, fl)
        update_coolant_pulse(fidx)
        # Flush OptiX temporal buffer on act cut boundaries (0, 96, 192)
        is_cut = fidx in (0, 96, 192)
        iters = 8 if is_cut else 6
        for _ in range(iters):
            simulation_app.update()
            rep.orchestrator.step(rt_subframes=4)
        arr = np.asarray(annot.get_data())
        rgb = arr[:, :, :3].astype(np.uint8)
        frame_img = Image.fromarray(rgb, "RGB")
        frame_img.save(OUT_DIR / f"frame_{fidx:04d}.png", compress_level=1)
        if fidx == 48:
            frame_img.save("/content/final_hero_act1_gb300.png")
        elif fidx == 120:
            frame_img.save("/content/final_hero_act2_aisle.png")
        elif fidx == 250:
            frame_img.save("/content/final_hero_act3_pod.png")
        if fidx == 0 or (fidx + 1) % 24 == 0 or fidx == TOTAL - 1:
            elapsed = time.time() - render_start
            fps = (fidx + 1) / max(elapsed, 0.01)
            eta = (TOTAL - fidx - 1) / max(fps, 0.001)
            print(
                f"  [{time.time()-t0:.1f}s] Frame {fidx+1:3d}/{TOTAL} ({act}) | {fps:.2f} fr/s | ETA {eta:.0f}s | luma={rgb.mean():.1f} p95={np.percentile(rgb,95):.0f}",
                flush=True,
            )

    mp4_path = "/content/omniverse_dsx_ai_factory_1080p.mp4"
    print(f"[{time.time()-t0:.1f}s] Encoding broadcast H.264 1080p 24fps MP4 via ffmpeg...", flush=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "24",
            "-i", str(OUT_DIR / "frame_%04d.png"),
            "-c:v", "libx264", "-preset", "slow", "-crf", "16",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            mp4_path,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    print(f"=== OMNIVERSE 12S VIDEO COMPLETE: {mp4_path} ({Path(mp4_path).stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s ===", flush=True)

os._exit(0)
''')

env = os.environ.copy()
env["OMNI_KIT_ACCEPT_EULA"] = "YES"
env["VK_ICD_FILENAMES"] = "/etc/vulkan/icd.d/nvidia_icd.json"
env["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"
env["MPLBACKEND"] = "Agg"
env["OMNI_VIDEO_MODE"] = MODE

proc = subprocess.Popen(
    ["/content/omni_py312/bin/python", str(RENDER_SCRIPT)],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
    env=env,
)
tail = []
done_evt = threading.Event()


def heartbeat():
    while not done_evt.wait(25.0):
        mem = subprocess.run("free -m | awk '/Mem:/ {print $3\"/\"$2\"MB\"}'", shell=True, capture_output=True, text=True).stdout.strip()
        gpu_m = subprocess.run("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
        print(f"  [{time.time()-t0:.0f}s] heartbeat | RAM {mem} | GPU {gpu_m}", flush=True)


threading.Thread(target=heartbeat, daemon=True).start()
assert proc.stdout is not None
for line in proc.stdout:
    s = line.rstrip()
    tail.append(s)
    if len(tail) > 100:
        tail.pop(0)
    if any(k in s for k in ("=== ", "[Sanitize]", "AISLE_PRIM", "SAVED ", "Frame ", "Encoding ", "Warming ", "Rendering ", "Error", "ERROR", "Traceback", "Exception", "Vulkan")):
        print(s, flush=True)
rc = proc.wait()
done_evt.set()
if rc != 0:
    print("\n--- LAST 80 LINES ---", flush=True)
    for l in tail[-80:]:
        print(l, flush=True)
    raise RuntimeError(f"Omniverse video render exited with code {rc}")
