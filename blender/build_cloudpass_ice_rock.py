"""Build photorealistic alpine wind-pass foreground ice & rock asset in Blender 5.2+ headless mode (V3).

Upgrades over V2 targeting real-time close-up (8-15m eye-level) photorealism:
  1. Zero vertical cliff UV stretching:
     - SM_WindPassCliff drops planar/tensor-product UV completely; uses normal-angle Smart UV Project +
       average_islands_scale + visibility-weighted two-band packing (~95% of 2048x2048 atlas dedicated to
       visible cliff walls & scree, <3% to hidden bottom/outer skirts -> equal 3D texel density on 90° walls!).
     - True Object-space 3D + Triplanar (X/Y/Z normal-blended) procedural metamorphic rock strata,
       cleavage fractures, micro-grit, and deep cavity AO baked cleanly into 2K PBR maps.
     - Adaptive X grid density concentrates mesh resolution on corridor cliffs + integrates angular
       basal talus/scree boulders embedded along the rock-snow seam.
  2. Zero "tombstone / soap-block" blue ice or low-poly creases:
     - SM_BlueIceSerac removes all standalone vertical rounded pillars in snow.
     - Rebuilt as high-density, jagged, razor-crested glacial ice ridges, tilted laminar ice fins,
       and clustered crystalline ice blades erupting directly out of steep East/West rock fault clefts.
     - Multi-scale 3D glacial sculpting (stepped shear ledges, concave wind-ablation flutes, serrated knife
       crests) eliminates flat polygon planes; shader removes fake white grid/web lines in favor of
       authentic compressed glacier sapphire-cyan depth, subtle internal foliation, micro-fracture normals,
       and organic snow-dusted ledges.
  3. Zero "smooth grey-white plastic" corridor snow or clipping cornices:
     - High-resolution asymmetric 3D wind-carved Sastrugi snow waves along curved canyon wind streamlines,
       strictly preserving camera clearance along src/cloudpass/route.js.
     - Cleanly draped knife-edge overhanging ridge cornices calibrated above local peak envelope (zero rock poke-through).
     - High-frequency 3D/Triplanar snow crystal grain normals, directional wind-crust roughness breakup,
       and baked inter-object contact AO + dark rock-scree seam transition.

Generates:
  - SM_WindPassCliff  (M_AlpineCliff)
  - SM_BlueIceSerac   (M_GlacierBlueIce)
  - SM_SnowCornice    (M_WindPackedSnow)
  - POI_WindPass      (Empty)
  - POI_BlueIce       (Empty)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Vector


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BLEND = ROOT / "blender" / "scenes" / "cloudpass_ice_rock.blend"
DEFAULT_TMP_GLB = ROOT / "blender" / "scenes" / "cloudpass_ice_rock.tmp.glb"
DEFAULT_OUT_GLB = ROOT / "public" / "models" / "cloudpass_ice_rock.glb"
DEFAULT_QA_DIR = ROOT / "blender" / "qa"


# ---------------------------------------------------------------------------
# Fast Vectorized 3D Geological Noise & Tectonic Functions (NumPy)
# ---------------------------------------------------------------------------

_RNG = np.random.default_rng(20261228)
_PERM = _RNG.permutation(256).astype(np.int32)
_PERM2 = np.concatenate([_PERM, _PERM])
_VAL_TABLE = _RNG.uniform(-1.0, 1.0, size=256).astype(np.float64)


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def value_noise_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Smooth 3D value noise in [-1, 1], fully vectorized."""
    xi = np.floor(x).astype(np.int32)
    yi = np.floor(y).astype(np.int32)
    zi = np.floor(z).astype(np.int32)
    u = _fade(x - xi)
    v = _fade(y - yi)
    w = _fade(z - zi)

    X = xi & 255
    Y = yi & 255
    Z = zi & 255

    def h(ix, iy, iz):
        return _VAL_TABLE[_PERM2[_PERM2[_PERM2[ix] + iy] + iz] & 255]

    c000 = h(X, Y, Z)
    c100 = h((X + 1) & 255, Y, Z)
    c010 = h(X, (Y + 1) & 255, Z)
    c110 = h((X + 1) & 255, (Y + 1) & 255, Z)
    c001 = h(X, Y, (Z + 1) & 255)
    c101 = h((X + 1) & 255, Y, (Z + 1) & 255)
    c011 = h(X, (Y + 1) & 255, (Z + 1) & 255)
    c111 = h((X + 1) & 255, (Y + 1) & 255, (Z + 1) & 255)

    x00 = c000 + u * (c100 - c000)
    x10 = c010 + u * (c110 - c010)
    x01 = c001 + u * (c101 - c001)
    x11 = c011 + u * (c111 - c011)

    return (x00 + v * (x10 - x00)) + w * ((x01 + v * (x11 - x01)) - (x00 + v * (x10 - x00)))


def fbm_3d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    octaves: int = 4,
    lacunarity: float = 2.09,
    gain: float = 0.5,
) -> np.ndarray:
    val = np.zeros_like(x, dtype=np.float64)
    amp = 1.0
    freq = 1.0
    norm = 0.0
    px, py, pz = x, y, z
    for i in range(octaves):
        val += amp * value_noise_3d(px * freq + 17.3 * i, py * freq - 11.1 * i, pz * freq + 7.9 * i)
        norm += amp
        amp *= gain
        freq *= lacunarity
        px, py = 0.866 * px - 0.5 * py, 0.5 * px + 0.866 * py
    return val / max(norm, 1e-8)


def ridged_3d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    octaves: int = 5,
    lacunarity: float = 2.13,
    gain: float = 0.49,
) -> np.ndarray:
    """Multi-octave sharp angular alpine ridge noise in [0, 1]."""
    val = np.zeros_like(x, dtype=np.float64)
    amp = 1.0
    freq = 1.0
    weight = np.ones_like(x, dtype=np.float64)
    norm = 0.0
    px, py, pz = x, y, z
    for i in range(octaves):
        n = 1.0 - np.abs(value_noise_3d(px * freq + 23.7 * i, py * freq + 5.3 * i, pz * freq - 13.1 * i))
        n = np.clip(n, 0.0, 1.0)
        n = (n ** 2.3) * weight
        weight = np.clip(n * 1.85, 0.20, 1.0)
        val += amp * n
        norm += amp
        amp *= gain
        freq *= lacunarity
        px, py = 0.8 * px + 0.6 * py, -0.6 * px + 0.8 * py
    return val / max(norm, 1e-8)


def strata_terrace(s: np.ndarray) -> np.ndarray:
    """Smooth-stepped geological bedding terrace profile: crisp metamorphic ledges without vertical grid spikes."""
    p1 = s - np.floor(s)
    # Smooth C1 ramp prevents sawtooth vertical shadow artifacts on steep 75-85 deg walls
    rise1 = smoothstep(0.0, 0.28, p1)
    fall1 = 1.0 - smoothstep(0.74, 1.0, p1)
    ledge1 = rise1 * (0.84 + 0.16 * fall1) * np.where(p1 > 0.74, fall1, 1.0)
    p2 = (s * 2.43 + 0.37) - np.floor(s * 2.43 + 0.37)
    ledge2 = smoothstep(0.0, 0.26, p2) * (1.0 - smoothstep(0.76, 1.0, p2))
    return (0.72 * ledge1 + 0.28 * ledge2) - 0.45


def smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def segment_ridge_height(
    x: np.ndarray,
    y: np.ndarray,
    pts: list[tuple[float, float, float]],
    slope_fall: float,
    sharpness: float = 1.0,
) -> np.ndarray:
    """Evaluate a sharp alpine arête / rock spur height ridge along a polyline of (x, y, z) control points."""
    h = np.full_like(x, -1e5, dtype=np.float64)
    for (x0, y0, z0), (x1, y1, z1) in zip(pts, pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        l2 = dx * dx + dy * dy + 1e-9
        t = np.clip(((x - x0) * dx + (y - y0) * dy) / l2, 0.0, 1.0)
        px = x0 + t * dx
        py = y0 + t * dy
        dist = np.hypot(x - px, y - py)
        z_line = z0 + (z1 - z0) * t
        fall = slope_fall * (dist ** sharpness)
        h = np.maximum(h, z_line - fall)
    return h


# ---------------------------------------------------------------------------
# Corridor Geometry Layout (Blender Z-up: 90m X, 70m Y, ~38m Z)
# Strictly calibrated to src/cloudpass/route.js camera clearance!
# ---------------------------------------------------------------------------

def corridor_center_x(y: np.ndarray | float) -> np.ndarray | float:
    """Gentle S-curve centerline keeping open navigable flight path near x in [-6.5, +6.5]."""
    return 2.6 * np.sin(y * 0.064) - 1.1 * np.cos(y * 0.098)


def corridor_half_width(y: np.ndarray | float) -> np.ndarray | float:
    """Corridor half-width: open entry/exit, dramatic canyon throat near y~+5m."""
    pinch = np.exp(-((y - 5.0) / 14.5) ** 2)
    return 11.2 - 2.4 * pinch + 0.65 * np.sin(y * 0.12)


def corridor_floor_z(y: np.ndarray | float) -> np.ndarray | float:
    """Corridor saddle profile: ~2.1m at entry (y=-31), ~3.2m at y=-21, ~5.5m at y=-8, ~6.8m at y=+4."""
    saddle = np.exp(-((y - 6.0) / 21.0) ** 2)
    return 1.35 + 4.85 * saddle + 0.022 * (y + 35.0)


def cliff_height_field(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Monumental alpine metamorphic rock canyon skeleton with sharp arêtes, rock spurs & diagonal fault clefts."""
    cx = corridor_center_x(y)
    dx = x - cx
    hw = corridor_half_width(y)
    floor_z = corridor_floor_z(y)

    # Organic tectonic domain warping for folded alpine geology
    wx = x + 3.4 * fbm_3d(x / 17.0, y / 17.0, np.zeros_like(x), octaves=3)
    wy = y + 3.4 * fbm_3d(x / 17.0 + 7.4, y / 17.0 - 5.1, np.zeros_like(x), octaves=3)

    # --- Monumental West Alpine Wall: Main razor crest + 4 steep buttress spurs ---
    west_main_ridge = [
        (-36.5, -34.0, 22.5),
        (-31.5, -20.0, 32.0),
        (-28.0,  -7.0, 34.8),
        (-24.8,   4.5, 37.0),   # Dominant WindPass summit shoulder
        (-29.0,  17.0, 35.6),
        (-34.5,  33.0, 25.0),
    ]
    h_west = segment_ridge_height(wx, wy, west_main_ridge, slope_fall=1.16, sharpness=1.02)

    west_spurs = [
        [(-31.5, -20.0, 31.5), (-19.8, -18.5, 24.8), (-12.5, -16.0, 12.2)],
        [(-28.0,  -7.0, 34.2), (-17.8,  -5.5, 26.2), (-11.2,  -3.2, 13.8)],
        [(-24.8,   4.5, 36.4), (-15.2,   5.5, 27.6), (-10.0,   7.2, 14.8)],
        [(-29.0,  17.0, 35.0), (-19.2,  18.5, 26.5), (-12.2,  21.0, 13.4)],
    ]
    for spur in west_spurs:
        h_west = np.maximum(h_west, segment_ridge_height(wx, wy, spur, slope_fall=1.40, sharpness=1.04))

    # --- East Craggy Rock Bastion: Strong rocky skeleton framing diagonal glacial ice-fault clefts ---
    # Unlike V2 (where East was cut too low so tombstones stood alone), V3 builds dramatic dark rock spurs
    # right behind and flanking the ice ridges so blue ice erupts organically from deep rock faults!
    east_fore_ridge = [
        (33.5, -34.0, 21.5),
        (26.2, -23.5, 29.2),
        (22.2, -16.5, 26.8),
        (16.8, -18.0, 19.5),
        (12.2, -20.5, 11.8),
    ]
    east_mid_buttress = [
        (29.5, -12.0, 30.2),
        (23.0,  -9.0, 26.0),
        (19.5,  -4.5, 22.8),
        (24.5,   2.0, 28.5),
    ]
    east_rear_ridge = [
        (24.5,   2.0, 28.5),
        (26.0,  10.0, 33.6),
        (29.0,  21.5, 32.0),
        (35.0,  34.0, 22.0),
    ]
    east_spurs = [
        [(26.2, -23.5, 28.6), (17.5, -22.5, 21.4), (11.5, -21.0, 11.2)],
        [(22.2, -16.5, 26.0), (16.5, -14.5, 18.8), (11.8, -13.0,  9.8)],
        [(23.0,  -9.0, 25.4), (17.2,  -6.8, 17.5), (12.2,  -4.8,  9.2)],
        [(26.0,  10.0, 32.8), (16.8,  10.0, 24.4), (11.2,  11.2, 13.2)],
        [(29.0,  21.5, 31.2), (19.5,  22.0, 23.0), (13.0,  24.0, 12.0)],
    ]
    h_east = np.maximum(
        segment_ridge_height(wx, wy, east_fore_ridge, slope_fall=1.18, sharpness=1.02),
        np.maximum(
            segment_ridge_height(wx, wy, east_mid_buttress, slope_fall=1.22, sharpness=1.03),
            segment_ridge_height(wx, wy, east_rear_ridge, slope_fall=1.15, sharpness=1.02),
        ),
    )
    for spur in east_spurs:
        h_east = np.maximum(h_east, segment_ridge_height(wx, wy, spur, slope_fall=1.42, sharpness=1.04))

    # Carve two dramatic shadowed diagonal fault clefts on the East cliff face where glacial ice ridges emerge!
    cleft1_d = np.abs((y + 15.5) - 0.55 * (x - 14.0))
    cleft2_d = np.abs((y + 4.5) - 0.45 * (x - 14.5))
    cleft_mask = smoothstep(8.5, 14.5, dx) * (1.0 - smoothstep(23.5, 30.0, dx))
    cleft_cut = (
        4.6 * np.exp(-((cleft1_d / 3.4) ** 2)) +
        4.2 * np.exp(-((cleft2_d / 3.8) ** 2))
    ) * cleft_mask
    h_east = h_east - cleft_cut

    # Carve clean navigable corridor inside |dx| < hw * 0.55..1.06
    corridor_carve = smoothstep(hw * 0.54, hw * 1.08, np.abs(dx))
    walls = np.maximum(h_west, h_east)
    macro_z = floor_z + np.maximum(0.0, walls - floor_z) * corridor_carve

    # Outer border gentle falloff near X = +-45, Y = +-35
    x_fade = 1.0 - 0.14 * smoothstep(37.5, 45.0, np.abs(x))
    y_fade = 1.0 - 0.22 * smoothstep(26.5, 35.0, np.abs(y))
    macro_z = floor_z + (macro_z - floor_z) * x_fade * y_fade

    # --- Multi-Scale Sharp Angular Alpine Fracturing, Couloirs & Tilted Metamorphic Strata ---
    wall_mask = smoothstep(hw * 0.60, hw * 1.16, np.abs(dx))

    crag_lg = (ridged_3d(wx / 14.0, wy / 12.5, macro_z / 17.0, octaves=4) - 0.34) * 4.5
    crag_md = (ridged_3d(wx / 5.8 + 3.7, wy / 5.4 - 2.1, macro_z / 7.0, octaves=4) - 0.36) * 2.0
    crag_sm = (ridged_3d(x / 2.3, y / 2.3, macro_z / 2.7, octaves=3) - 0.38) * 0.72

    # Incised diagonal snow/scree couloirs
    chute_u = (x * 0.48 + y * 0.88) / 6.0 + 0.36 * fbm_3d(x / 10.5, y / 10.5, macro_z / 10.5, octaves=2)
    chute_v = np.abs(np.sin(chute_u * math.pi))
    couloirs = -2.2 * (1.0 - smoothstep(0.0, 0.30, chute_v)) * wall_mask * smoothstep(7.5, 22.0, macro_z)

    floor_var = 0.28 * fbm_3d(x / 10.0, y / 10.0, np.zeros_like(x), octaves=3) * (1.0 - wall_mask)

    z = macro_z + wall_mask * (crag_lg + crag_md + crag_sm) + couloirs + floor_var

    # Crisp inclined metamorphic bedding strata ledges (dip ~24 deg)
    strata_s = (0.38 * x - 0.16 * y + 0.91 * z) / 2.15 + 0.45 * fbm_3d(x / 14.5, y / 14.5, z / 14.5, octaves=3)
    z += wall_mask * strata_terrace(strata_s) * 1.18

    return np.maximum(0.8, z)


# ---------------------------------------------------------------------------
# Clean Watertight BMesh Helpers
# ---------------------------------------------------------------------------

def _clean_and_triangulate_bmesh(bm: bmesh.types.BMesh, min_edge: float = 1e-4) -> None:
    """Enforce watertight, non-degenerate, triangulated topology (for exact MikkTSpace tangents)."""
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=min_edge)
    bmesh.ops.dissolve_degenerate(bm, dist=min_edge, edges=bm.edges[:])
    loose_v = [v for v in bm.verts if not v.link_faces]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
    bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method="BEAUTY", ngon_method="BEAUTY")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.normal_update()


def _ensure_outward_volume(bm: bmesh.types.BMesh) -> None:
    """Ensure a closed bmesh island has strictly positive signed volume (outward normals)."""
    bm.verts.ensure_lookup_table()
    if not bm.faces:
        return
    ref = bm.verts[0].co.copy()
    vol = 0.0
    for f in bm.faces:
        if len(f.verts) >= 3:
            a = f.verts[0].co - ref
            b = f.verts[1].co - ref
            c = f.verts[2].co - ref
            vol += a.dot(b.cross(c)) / 6.0
    if vol < 0.0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
        bm.normal_update()


def _adaptive_x_samples(nx: int, x_half: float = 45.0) -> np.ndarray:
    """Concentrate extra mesh resolution across the corridor cliff walls (|x| in [7, 29]) seen at 8-15m."""
    # Smooth density weight peaking along the inner canyon cliff faces
    dense = np.linspace(-x_half, x_half, 4001)
    w = (
        1.0
        + 1.25 * np.exp(-((np.abs(dense) - 14.5) / 8.5) ** 2)
        + 0.45 * np.exp(-((dense / 9.0) ** 2))
    )
    cdf = np.cumsum(w)
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
    target = np.linspace(0.0, 1.0, nx)
    xs = np.interp(target, cdf, dense)
    xs[0], xs[-1] = -x_half, x_half
    return xs


# ---------------------------------------------------------------------------
# 1. SM_WindPassCliff (High-Detail Metamorphic Cliff + Basal Scree/Talus Rocks)
# ---------------------------------------------------------------------------

def _make_angular_scree_boulder(
    pos: tuple[float, float, float],
    radii: tuple[float, float, float],
    rot_deg: tuple[float, float, float],
    seed: int,
) -> bmesh.types.BMesh:
    """Build a high-res frost-shattered angular alpine gneiss talus boulder (subdiv=4, zero low-poly facets!)."""
    rng = np.random.default_rng(seed)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=4, radius=1.0)

    rx, ry, rz = radii
    # Cut 10-13 oblique geological cleavage planes for crisp broken alpine talus geometry
    planes = []
    for _ in range(int(rng.integers(10, 14))):
        n = Vector(rng.normal(size=3)).normalized()
        d = float(rng.uniform(0.52, 0.80))
        planes.append((n, d))

    for v in bm.verts:
        p = v.co.copy()
        for pn, pd in planes:
            ex = p.dot(pn) - pd
            if ex > 0.0:
                p -= pn * (ex * 0.92)
        v.co = Vector((p.x * rx, p.y * ry, p.z * rz))

    coords = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float64)
    r_n = (
        (ridged_3d(coords[:, 0] / 0.85 + seed, coords[:, 1] / 0.85, coords[:, 2] / 0.70, octaves=3) - 0.40) * 0.22
        + (ridged_3d(coords[:, 0] / 0.35 - seed, coords[:, 1] / 0.35, coords[:, 2] / 0.35, octaves=2) - 0.42) * 0.07
    )
    for v, d in zip(bm.verts, r_n):
        if v.co.length > 1e-5:
            v.co += v.co.normalized() * float(d)

    rot_m = Euler([math.radians(a) for a in rot_deg], "XYZ").to_matrix().to_4x4()
    bp = Vector(pos)
    pts = [(rot_m @ v.co) + bp for v in bm.verts]
    min_z = min(p.z for p in pts)
    lift = max(0.0, 0.25 - min_z)
    for v, p in zip(bm.verts, pts):
        v.co = Vector((p.x, p.y, p.z + lift))

    _clean_and_triangulate_bmesh(bm, min_edge=3e-3)
    _ensure_outward_volume(bm)
    mid_z = float(np.mean([v.co.z for v in bm.verts]))
    for f in bm.faces:
        f.smooth = True
    for e in bm.edges:
        if len(e.link_faces) == 2:
            e.smooth = e.calc_face_angle(0.0) <= math.radians(36.0)
            c0 = e.link_faces[0].calc_center_median().z >= mid_z
            c1 = e.link_faces[1].calc_center_median().z >= mid_z
            if c0 != c1:
                e.seam = True
    return bm


def build_windpass_cliff() -> bpy.types.Object:
    """Build SM_WindPassCliff: 90m x 70m x ~37m metamorphic alpine canyon cliff + angular basal talus rocks."""
    nx, ny = 204, 166
    xs = _adaptive_x_samples(nx, 45.0)
    ys = np.linspace(-35.0, 35.0, ny)
    xx, yy = np.meshgrid(xs, ys)

    zz = cliff_height_field(xx, yy)

    # Gently damp single-cell aliasing spikes on ultra-steep faces (>78 deg) to eliminate vertical comb artifacts
    for _ in range(2):
        gz_x = np.abs(np.gradient(zz, axis=1)) / np.maximum(np.gradient(xs)[None, :], 0.1)
        gz_y = np.abs(np.gradient(zz, axis=0)) / (70.0 / (ny - 1))
        steep = smoothstep(3.2, 5.2, np.hypot(gz_x, gz_y))
        z_avg = 0.25 * (np.roll(zz, 1, axis=0) + np.roll(zz, -1, axis=0) + np.roll(zz, 1, axis=1) + np.roll(zz, -1, axis=1))
        z_avg[0, :] = zz[0, :]
        z_avg[-1, :] = zz[-1, :]
        z_avg[:, 0] = zz[:, 0]
        z_avg[:, -1] = zz[:, -1]
        zz = zz * (1.0 - 0.35 * steep) + z_avg * (0.35 * steep)

    # Subtle fold-free 3D strata overhang displacement strictly clamped < 14% local cell size
    cx = corridor_center_x(yy)
    dx = xx - cx
    hw = corridor_half_width(yy)
    wall_zone = smoothstep(hw * 0.70, hw * 1.40, np.abs(dx)) * (1.0 - smoothstep(32.5, 43.0, np.abs(xx)))
    y_int = 1.0 - smoothstep(29.5, 34.5, np.abs(yy))
    strata_s = (0.38 * xx - 0.16 * yy + 0.91 * zz) / 2.15 + 0.45 * fbm_3d(xx / 14.0, yy / 14.0, zz / 14.0, octaves=3)

    inward = -np.sign(dx)
    dx_local = np.minimum(
        np.pad(np.diff(xs), (1, 0), mode="edge"),
        np.pad(np.diff(xs), (0, 1), mode="edge"),
    )[None, :]
    dy_local = 70.0 / (ny - 1)
    lat_x = inward * strata_terrace(strata_s) * 0.52 * wall_zone * y_int * smoothstep(5.5, 15.0, zz)
    lat_y = fbm_3d(xx / 10.5 + 3.2, yy / 10.5, zz / 9.0, octaves=3) * 0.22 * wall_zone * y_int

    xx_3d = xx + np.clip(lat_x, -dx_local * 0.14, dx_local * 0.14)
    yy_3d = yy + np.clip(lat_y, -dy_local * 0.14, dy_local * 0.14)
    top_xyz = np.stack([xx_3d, yy_3d, zz], axis=-1)

    bm = bmesh.new()
    top_v = [[bm.verts.new(tuple(top_xyz[j, i])) for i in range(nx)] for j in range(ny)]

    for j in range(ny - 1):
        for i in range(nx - 1):
            v00, v10, v11, v01 = top_v[j][i], top_v[j][i + 1], top_v[j + 1][i + 1], top_v[j + 1][i]
            for tri_v in ((v00, v10, v11), (v00, v11, v01)):
                f = bm.faces.new(tri_v)
                f.smooth = True

    # Clean seams separating Hero Inner Corridor Cliffs (|x| <= 28.5m) from Distant Outer Back-Slopes (|x| > 28.5m)
    # so 84% of the 2048x2048 atlas goes strictly to close-up corridor walls (~4x sharper close-up rock!)
    x_cuts = [-45.0, -28.5, -18.0, -9.5, 0.0, 9.5, 18.0, 28.5, 45.0]
    x_seam_cols = sorted(set(int(np.argmin(np.abs(xs - xc))) for xc in x_cuts))
    y_seam_rows = sorted(set(int(round(frac * (ny - 1))) for frac in (0.0, 0.25, 0.50, 0.75, 1.0)))
    for ic in x_seam_cols:
        for j in range(ny - 1):
            e = bm.edges.get((top_v[j][ic], top_v[j + 1][ic]))
            if e is not None:
                e.seam = True
    for jr in y_seam_rows:
        for i in range(nx - 1):
            e = bm.edges.get((top_v[jr][i], top_v[jr][i + 1]))
            if e is not None:
                e.seam = True

    # Perimeter skirts & bottom cap (watertight solid)
    perim_top = []
    perim_bot_co = []
    for i in range(nx - 1):
        perim_top.append(top_v[0][i])
        perim_bot_co.append((float(top_xyz[0, i, 0]), float(top_xyz[0, i, 1]), 0.0))
    for j in range(ny - 1):
        perim_top.append(top_v[j][nx - 1])
        perim_bot_co.append((float(top_xyz[j, nx - 1, 0]), float(top_xyz[j, nx - 1, 1]), 0.0))
    for i in range(nx - 1, 0, -1):
        perim_top.append(top_v[ny - 1][i])
        perim_bot_co.append((float(top_xyz[ny - 1, i, 0]), float(top_xyz[ny - 1, i, 1]), 0.0))
    for j in range(ny - 1, 0, -1):
        perim_top.append(top_v[j][0])
        perim_bot_co.append((float(top_xyz[j, 0, 0]), float(top_xyz[j, 0, 1]), 0.0))

    perim_bot = [bm.verts.new(co) for co in perim_bot_co]
    avg_c = np.mean(np.array(perim_bot_co), axis=0)
    bot_center = bm.verts.new((float(avg_c[0]), float(avg_c[1]), 0.0))

    n_p = len(perim_top)
    for k in range(n_p):
        kn = (k + 1) % n_p
        for tri_v in (
            (perim_bot[k], perim_bot[kn], perim_top[kn]),
            (perim_bot[k], perim_top[kn], perim_top[k]),
        ):
            f = bm.faces.new(tri_v)
            f.smooth = True
        fb = bm.faces.new((bot_center, perim_bot[kn], perim_bot[k]))
        fb.smooth = False
        for a, b in ((perim_top[k], perim_top[kn]), (perim_bot[k], perim_bot[kn])):
            es = bm.edges.get((a, b))
            if es is not None:
                es.seam = True
        if k == 0:
            ev = bm.edges.get((perim_bot[k], perim_top[k]))
            if ev is not None:
                ev.seam = True

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.normal_update()
    for e in bm.edges:
        if len(e.link_faces) == 2:
            e.smooth = e.calc_face_angle(0.0) <= math.radians(58.0)

    # --- Add Basal Angular Alpine Scree/Talus Outcrops deeply embedded along Snow-Cliff Toe ---
    # Firmly half-buried in the corridor snowdrift base (strictly outside |dx| < 6.8m, never floating on walls!)
    scree_specs = [
        # (offset_from_center_x, y, z_bias, (rx, ry, rz), (rot_x, rot_y, rot_z), seed)
        # East foreground talus rocks (anchored cleanly into snow-cliff foot!)
        ( 7.6, -26.8, -0.75, (1.65, 1.25, 0.88), ( 8, -14,  28), 901),
        ( 8.2, -22.6, -0.85, (1.95, 1.45, 1.02), (-6, -12, -22), 902),
        ( 7.5, -18.4, -0.70, (1.45, 1.10, 0.82), (10, -16,  44), 903),
        ( 8.0, -14.2, -0.80, (1.85, 1.35, 0.96), (-8, -10,  15), 904),
        ( 7.6,  -8.8, -0.75, (1.60, 1.20, 0.88), ( 8, -14, -34), 905),
        ( 7.4,  -2.6, -0.75, (1.55, 1.15, 0.85), (-10, -14, 22), 906),
        ( 7.8,   5.0, -0.80, (1.80, 1.35, 0.96), ( 6, -12, -18), 907),
        ( 8.4,  12.2, -0.85, (1.95, 1.45, 1.05), (-8, -16,  36), 908),
        # West foreground & mid-pass talus rocks (anchored cleanly into snow-cliff foot!)
        (-7.8, -26.5, -0.75, (1.70, 1.28, 0.92), (-8,  14, -26), 911),
        (-8.2, -21.4, -0.85, (2.05, 1.48, 1.06), (10,  14,  18), 912),
        (-7.6, -16.2, -0.75, (1.55, 1.18, 0.86), (-12, 10, -42), 913),
        (-8.0, -10.8, -0.80, (1.88, 1.38, 0.98), ( 8,  16,  31), 914),
        (-7.4,  -4.8, -0.75, (1.55, 1.15, 0.84), (-6,  12, -15), 915),
        (-7.4,   2.2, -0.75, (1.65, 1.22, 0.90), (10,  14,  24), 916),
        (-7.8,   9.6, -0.80, (1.85, 1.38, 0.98), (-10, 16, -28), 917),
        (-8.4,  16.8, -0.85, (2.00, 1.45, 1.04), ( 8,  12,  40), 918),
    ]
    for dx_off, sy, zb, rads, rot_d, seed in scree_specs:
        sx = float(corridor_center_x(sy)) + dx_off
        # Anchor vertically against floor_z + modest slope rise so boulders ALWAYS sit grounded at snow toe!
        floor_z = float(corridor_floor_z(sy))
        rock_z = float(cliff_height_field(np.array([sx]), np.array([sy]))[0])
        base_z = min(rock_z, floor_z + 2.4) + zb
        bm_b = _make_angular_scree_boulder((sx, sy, max(1.0, base_z)), rads, rot_d, seed)
        tmp_me = bpy.data.meshes.new("__tmp_scree__")
        bm_b.to_mesh(tmp_me)
        bm_b.free()
        bm.from_mesh(tmp_me)
        bpy.data.meshes.remove(tmp_me)

    mesh = bpy.data.meshes.new("SM_WindPassCliff")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new("SM_WindPassCliff", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# 2. SM_BlueIceSerac (Authentic Stepped Fractured Glacier Icefall Shelves & Cleaved Ice Walls)
# ZERO standalone rounded tombstones! ZERO fantasy crystal dragon-spikes! ZERO flat low-poly planes!
# ---------------------------------------------------------------------------

def _make_glacier_icefall_shelf(
    spine_pts: list[tuple[float, float, float, float, float]],
    lean_dir_xy: tuple[float, float],
    seed: int,
    nu: int = 44,
    nv: int = 32,
) -> bmesh.types.BMesh:
    """Build a razor-crisp angular fractured glacier ice wall / cleaved hanging-glacier massif hugging a rock fault.

    Replaces circular cross-sections (which looked puffy/rounded) with an explicit ANGULAR FRACTURED GLACIER
    CLIFF cross-section:
      - Sharp overhanging sheared front glacial cliff wall with crisp dihedral fracture edges
      - Angular stepped calved roof facets & jagged notched cleavage skyline (ZERO rounded pillows, ZERO skinny spikes!)
      - High-resolution concave conchoidal ablation scoops & crisp crystalline ridges
      - Broad solid back embedded deep inside the flanking rock fault (watertight, 0 non-manifold edges).
    """
    rng = np.random.default_rng(seed)
    ctrl = np.array(spine_pts, dtype=np.float64)
    t_ctrl = np.linspace(0.0, 1.0, len(ctrl))
    t_u = np.linspace(0.0, 1.0, nu)

    sx = np.interp(t_u, t_ctrl, ctrl[:, 0])
    sy = np.interp(t_u, t_ctrl, ctrl[:, 1])
    sz = np.interp(t_u, t_ctrl, ctrl[:, 2])
    sh = np.interp(t_u, t_ctrl, ctrl[:, 3])
    sw = np.interp(t_u, t_ctrl, ctrl[:, 4])

    tx = np.gradient(sx)
    ty = np.gradient(sy)
    t_len = np.hypot(tx, ty) + 1e-8
    tx /= t_len
    ty /= t_len

    nx_vec = -ty
    ny_vec = tx
    if (nx_vec.mean() * lean_dir_xy[0] + ny_vec.mean() * lean_dir_xy[1]) < 0.0:
        nx_vec, ny_vec = -nx_vec, -ny_vec

    # Crisp jagged angular fracture skyline (stepped calved glacier blocks & sharp diagonal cleavage notches!)
    n_blocks = int(rng.integers(4, 6))
    brk_pts = np.sort(rng.uniform(0.14, 0.86, size=n_blocks))
    blk_lvls = rng.uniform(0.55, 1.05, size=n_blocks + 1)
    blk_slants = rng.uniform(-0.28, 0.28, size=n_blocks + 1)
    skyline = np.zeros_like(t_u)
    edges = np.concatenate([[0.0], brk_pts, [1.0]])
    for b_idx in range(len(blk_lvls)):
        e0, e1 = edges[b_idx], edges[b_idx + 1]
        mid = 0.5 * (e0 + e1)
        mask = (t_u >= e0) & (t_u <= e1)
        # Linearly slanted angular glacier roof slab per block (crisp stepped drop at cleavage fractures!)
        skyline[mask] = blk_lvls[b_idx] + blk_slants[b_idx] * ((t_u[mask] - mid) / max(e1 - e0, 0.05))
    # Subtle notch incisions right at block fracture joints (safe non-folding depth)
    for brk in brk_pts:
        skyline -= 0.11 * np.exp(-((t_u - brk) / 0.032) ** 2)
    end_env = np.clip(np.sin(t_u * math.pi) ** 0.35, 0.14, 1.0)
    sh_angular = sh * np.clip(skyline, 0.32, 1.12) * end_env

    # Explicit ANGULAR FRACTURED GLACIER CLIFF cross-section (resampled densely to nv=32 points!)
    # Coordinates: (outward_w, height_z_frac) — crisp sheared cliff face + sharp beveled eave + slanted roof!
    poly_ctrl = np.array([
        (-0.35,  1.00),  # 0: Sharp back-upper fractured ice crest (tucked near cliff wall)
        ( 0.25,  0.94),  # 1: Slanted angular glacier roof terrace
        ( 0.88,  0.80),  # 2: Razor-crisp cantilevered overhanging front ice eave!
        ( 0.68,  0.54),  # 3: Recessed concave front fracture shelf
        ( 1.04,  0.34),  # 4: Stepped lower projecting shear ledge
        ( 0.94,  0.02),  # 5: Steep fractured basal cliff wall
        ( 0.62, -0.26),  # 6: Buried front root
        (-0.55, -0.28),  # 7: Buried back root
        (-1.12,  0.18),  # 8: Deep cliff-embedded back wall
        (-0.98,  0.74),  # 9: Upper rock-anchored back shoulder
    ], dtype=np.float64)
    # Resample closed polygonal loop cleanly to exactly nv stations (keeps sharp corners crisp!)
    closed_p = np.vstack([poly_ctrl, poly_ctrl[0:1]])
    seg_lens = np.hypot(np.diff(closed_p[:, 0]), np.diff(closed_p[:, 1]))
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    s_u = np.linspace(0.0, cum_s[-1], nv, endpoint=False)
    prof_w = np.interp(s_u, cum_s, closed_p[:, 0])
    prof_h = np.interp(s_u, cum_s, closed_p[:, 1])

    # Outward 2D polygon normal per profile vertex (for safe non-folding concave conchoidal scooping)
    dw = np.roll(prof_w, -1) - np.roll(prof_w, 1)
    dh = np.roll(prof_h, -1) - np.roll(prof_h, 1)
    # Clockwise loop -> outward normal is (dh, -dw)
    pn_w = dh
    pn_h = -dw
    pn_l = np.hypot(pn_w, pn_h) + 1e-8
    pn_w /= pn_l
    pn_h /= pn_l
    # Ensure outward normal points away from centroid
    cw, ch = prof_w.mean(), prof_h.mean()
    if np.mean(pn_w * (prof_w - cw) + pn_h * (prof_h - ch)) < 0.0:
        pn_w, pn_h = -pn_w, -pn_h

    grid = np.zeros((nu, nv, 3), dtype=np.float64)
    out_dirs = np.zeros((nu, nv, 3), dtype=np.float64)
    local_scale = np.zeros((nu, nv), dtype=np.float64)

    lean_out_amt = float(rng.uniform(0.08, 0.22))
    shear_tilt = float(rng.uniform(-0.24, 0.24))

    for i in range(nu):
        h_i = sh_angular[i]
        w_i = sw[i] * (0.38 + 0.62 * end_env[i])
        # Subtle block-to-block lateral stagger along cleavage joints so front wall isn't one straight plane!
        stagger = 0.22 * w_i * math.sin(t_u[i] * math.pi * (n_blocks + 1) + seed)
        for j in range(nv):
            pw = prof_w[j]
            ph = prof_h[j]
            lz = ph * h_i + shear_tilt * pw * w_i * 0.22
            out_off = pw * w_i + lean_out_amt * h_i * max(0.0, ph) ** 1.3 + (stagger if pw > 0.1 else 0.0)
            grid[i, j, 0] = sx[i] + nx_vec[i] * out_off
            grid[i, j, 1] = sy[i] + ny_vec[i] * out_off
            grid[i, j, 2] = sz[i] + lz

            odx = nx_vec[i] * pn_w[j]
            ody = ny_vec[i] * pn_w[j]
            odz = pn_h[j]
            od_l = math.sqrt(odx * odx + ody * ody + odz * odz) + 1e-8
            out_dirs[i, j] = (odx / od_l, ody / od_l, odz / od_l)
            local_scale[i, j] = min(w_i, h_i * 0.35)

    # --- High-Res Concave Conchoidal Glacial Fracture Scoops & Crisp Facet Ridges ---
    gx, gy, gz = grid[:, :, 0], grid[:, :, 1], grid[:, :, 2]
    # Bold concave curved glacier fracture hollows meeting at sharp crystalline ridges
    r_scoop = -(ridged_3d(gx / 2.0 + seed * 0.3, gy / 2.0 - seed * 0.2, gz / 2.2, octaves=3) - 0.42) * 0.46
    # Secondary sharp vertical/diagonal cleavage flutes
    r_flute = -(ridged_3d(gx / 0.92 + 5.1, gy / 0.92 - 3.3, gz / 1.45, octaves=3) - 0.40) * 0.22
    # Fine angular crystalline edge notches
    r_edge = (ridged_3d(gx / 0.48 - 2.4, gy / 0.48 + 4.7, gz / 0.42, octaves=2) - 0.44) * 0.12

    disp = np.clip(r_scoop + r_flute + r_edge, -0.24, 0.24) * local_scale
    cap_taper = np.clip(np.sin(t_u * math.pi) * 2.5, 0.0, 1.0)[:, None]
    disp *= cap_taper
    grid += out_dirs * disp[:, :, None]

    # Keep lowest buried root >= 0.38m (strictly clear of cliff's Z=0 bottom -> 0 z-fighting!)
    min_z = float(grid[:, :, 2].min())
    if min_z < 0.38:
        grid[:, :, 2] += (0.38 - min_z)

    bm = bmesh.new()
    rings = [[bm.verts.new(tuple(grid[i, j])) for j in range(nv)] for i in range(nu)]

    for i in range(nu - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(nv):
            jn = (j + 1) % nv
            bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))

    for cap_ring, flip in ((rings[0], True), (rings[-1], False)):
        center = sum((v.co for v in cap_ring), Vector()) / nv
        cv = bm.verts.new(center)
        for j in range(nv):
            jn = (j + 1) % nv
            if flip:
                bm.faces.new((cv, cap_ring[jn], cap_ring[j]))
            else:
                bm.faces.new((cv, cap_ring[j], cap_ring[jn]))

    # Clean 2-flank seams along upper crest (j=0), buried root (j=nv//2), and end caps
    for i in range(nu - 1):
        for js in (0, nv // 2):
            e = bm.edges.get((rings[i][js], rings[i + 1][js]))
            if e is not None:
                e.seam = True
    for cap_ring in (rings[0], rings[-1]):
        for j in range(nv):
            e = bm.edges.get((cap_ring[j], cap_ring[(j + 1) % nv]))
            if e is not None:
                e.seam = True

    _clean_and_triangulate_bmesh(bm, min_edge=3e-3)
    _ensure_outward_volume(bm)

    for f in bm.faces:
        f.smooth = True
    # Crisp 38-degree dihedral creases keep smooth concave conchoidal scoops silky while sharp fracture eaves pop!
    for e in bm.edges:
        if len(e.link_faces) == 2:
            e.smooth = e.calc_face_angle(0.0) <= math.radians(38.0)

    return bm


def _make_fractured_ice_block(
    base_pos: tuple[float, float, float],
    radii: tuple[float, float, float],
    tilt_deg: tuple[float, float, float],
    seed: int,
) -> bmesh.types.BMesh:
    """Build a high-res (subdiv=4) angular calved glacier ice block with sharp cleaved facets & concave scoops."""
    rng = np.random.default_rng(seed)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=4, radius=1.0)

    rx, ry, rz = radii
    # 9-12 sharp oblique glacial cleavage planes -> crisp crystalline fracture blocks (ZERO low-poly look!)
    planes = []
    for _ in range(int(rng.integers(9, 13))):
        n = Vector(rng.normal(size=3)).normalized()
        d = float(rng.uniform(0.52, 0.80))
        planes.append((n, d))

    for v in bm.verts:
        p = v.co.copy()
        for pn, pd in planes:
            ex = p.dot(pn) - pd
            if ex > 0.0:
                p -= pn * (ex * 0.90)
        v.co = Vector((p.x * rx, p.y * ry, p.z * rz))

    coords = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float64)
    scoop = (
        -(ridged_3d(coords[:, 0] / 1.05 + seed, coords[:, 1] / 1.05, coords[:, 2] / 1.20, octaves=3) - 0.40) * 0.24
        + (ridged_3d(coords[:, 0] / 0.42 - seed, coords[:, 1] / 0.42, coords[:, 2] / 0.42, octaves=2) - 0.42) * 0.07
    )
    for v, d in zip(bm.verts, scoop):
        if v.co.length > 1e-5:
            v.co += v.co.normalized() * float(d)

    rot_m = Euler([math.radians(a) for a in tilt_deg], "XYZ").to_matrix().to_4x4()
    bp = Vector(base_pos)
    pts = [(rot_m @ v.co) + bp for v in bm.verts]
    min_z = min(p.z for p in pts)
    lift = max(0.0, 0.38 - min_z)
    for v, p in zip(bm.verts, pts):
        v.co = Vector((p.x, p.y, p.z + lift))

    _clean_and_triangulate_bmesh(bm, min_edge=3e-3)
    _ensure_outward_volume(bm)
    mid_z = float(np.mean([v.co.z for v in bm.verts]))
    for f in bm.faces:
        f.smooth = True
    for e in bm.edges:
        if len(e.link_faces) == 2:
            e.smooth = e.calc_face_angle(0.0) <= math.radians(38.0)
            c0 = e.link_faces[0].calc_center_median().z >= mid_z
            c1 = e.link_faces[1].calc_center_median().z >= mid_z
            if c0 != c1:
                e.seam = True
    return bm


def build_blue_ice_seracs() -> bpy.types.Object:
    """Build SM_BlueIceSerac: stepped, fractured, scalloped glacial icefall ledges wedged into rock faults.

    Rock peaks dominate the skyline; dense glacier ice cascades & cleaved shelves emerge organically from
    deep East/West fault clefts and shaded overhangs (ZERO tombstones, ZERO skinny crystal dragon-teeth!).
    """
    bm_all = bmesh.new()

    def _merge(sub_bm: bmesh.types.BMesh):
        tmp_me = bpy.data.meshes.new("__tmp_ice__")
        sub_bm.to_mesh(tmp_me)
        sub_bm.free()
        bm_all.from_mesh(tmp_me)
        bpy.data.meshes.remove(tmp_me)

    def _z_rock(x: float, y: float, z_off: float) -> float:
        return max(1.2, float(cliff_height_field(np.array([x]), np.array([y]))[0]) + z_off)

    # --- 1. East Foreground Stepped Hanging Glacier Wall (Hero Mark 50 & Mark 53 showcase!) ---
    # Deeply tucked into the diagonal East rock fault cleft — dark rock buttresses rise high above & frame it!
    east_shelf_1 = [
        (12.2, -20.6, _z_rock(12.2, -20.6, -3.6), 4.4, 1.75),
        (13.0, -16.4, _z_rock(13.0, -16.4, -3.8), 6.2, 2.20),
        (14.8, -12.2, _z_rock(14.8, -12.2, -4.0), 7.0, 2.45),
        (17.0,  -8.4, _z_rock(17.0,  -8.4, -4.0), 7.4, 2.35),
        (19.2,  -5.4, _z_rock(19.2,  -5.4, -3.8), 5.4, 1.95),
    ]
    _merge(_make_glacier_icefall_shelf(east_shelf_1, lean_dir_xy=(-1.0, -0.22), seed=651, nu=44, nv=32))

    # --- 2. East Lower-Tier Stepped Basal Glacier Shelf (Cascading beneath Shelf 1 toward corridor foot) ---
    east_shelf_2 = [
        (10.3, -17.6, _z_rock(10.3, -17.6, -2.8), 3.2, 1.42),
        (11.1, -13.6, _z_rock(11.1, -13.6, -3.0), 4.6, 1.75),
        (12.3,  -9.8, _z_rock(12.3,  -9.8, -3.2), 5.0, 1.82),
        (13.5,  -6.2, _z_rock(13.5,  -6.2, -3.0), 4.2, 1.58),
        (14.1,  -3.0, _z_rock(14.1,  -3.0, -2.8), 3.0, 1.28),
    ]
    _merge(_make_glacier_icefall_shelf(east_shelf_2, lean_dir_xy=(-1.0, -0.15), seed=652, nu=38, nv=30))

    # --- 3. East Mid-Pass Fractured Icefall Terrace (Wedged into second diagonal rock fault y in [-6, +10]) ---
    east_shelf_3 = [
        (13.2,  -5.2, _z_rock(13.2,  -5.2, -3.6), 5.2, 1.95),
        (14.6,  -1.2, _z_rock(14.6,  -1.2, -3.8), 7.2, 2.40),
        (16.4,   2.8, _z_rock(16.4,   2.8, -4.0), 7.5, 2.45),
        (17.6,   7.0, _z_rock(17.6,   7.0, -3.8), 6.2, 2.10),
        (16.4,  11.0, _z_rock(16.4,  11.0, -3.4), 4.2, 1.65),
    ]
    _merge(_make_glacier_icefall_shelf(east_shelf_3, lean_dir_xy=(-1.0, -0.10), seed=653, nu=40, nv=30))

    # --- 4. West Deeply-Recessed Shaded Cliff Ice Seams (Compact layered glacier ice tucked into rock ledges!) ---
    west_shelf_1 = [
        (-15.0, -15.2, _z_rock(-15.0, -15.2, -3.4), 4.0, 1.55),
        (-16.2, -10.8, _z_rock(-16.2, -10.8, -3.6), 5.2, 1.85),
        (-15.4,  -6.6, _z_rock(-15.4,  -6.6, -3.4), 4.4, 1.65),
    ]
    _merge(_make_glacier_icefall_shelf(west_shelf_1, lean_dir_xy=(1.0, -0.12), seed=654, nu=26, nv=22))

    west_shelf_2 = [
        (-14.6,   5.4, _z_rock(-14.6,   5.4, -3.4), 4.2, 1.55),
        (-15.8,   9.8, _z_rock(-15.8,   9.8, -3.6), 5.4, 1.85),
        (-14.8,  14.0, _z_rock(-14.8,  14.0, -3.2), 3.8, 1.45),
    ]
    _merge(_make_glacier_icefall_shelf(west_shelf_2, lean_dir_xy=(1.0, -0.10), seed=655, nu=24, nv=22))

    # --- 5. Calved Angular Glacial Ice Blocks & Fractured Basal Ledges at Rock-Ice-Snow Transition ---
    # Thick angular scalloped ice chunks resting naturally at the toe of the icefall (ZERO skinny cones!)
    block_specs = [
        # (x, y, z_off, (rx, ry, rz), tilt_deg(rx,ry,rz), seed)
        ( 9.8, -19.8, -0.6, (1.55, 1.25, 1.45), ( 12, -22,  24), 671),
        (10.5, -15.1, -0.8, (1.90, 1.50, 1.80), (-10, -24, -16), 672),
        ( 9.9, -11.8, -0.7, (1.65, 1.35, 1.60), ( 16, -20,  32), 673),
        (11.4,  -8.2, -0.9, (2.10, 1.65, 2.05), (-14, -22, -26), 674),
        (10.6,  -4.4, -0.7, (1.60, 1.30, 1.55), ( 12, -26,  18), 675),
        (11.8,  -0.4, -0.9, (2.05, 1.60, 1.95), (-12, -24, -14), 676),
        (12.4,   4.8, -0.9, (2.15, 1.70, 2.10), ( 10, -20,  22), 677),
        (11.6,   9.0, -0.7, (1.70, 1.40, 1.65), (-16, -22, -20), 678),
    ]
    for sx, sy, zb, rads, tilt, seed in block_specs:
        bz = _z_rock(sx, sy, zb)
        _merge(_make_fractured_ice_block((sx, sy, bz), rads, tilt, seed))

    mesh = bpy.data.meshes.new("SM_BlueIceSerac")
    bm_all.to_mesh(mesh)
    bm_all.free()
    mesh.update()

    obj = bpy.data.objects.new("SM_BlueIceSerac", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# 3. SM_SnowCornice (High-Res Asymmetric 3D Sastrugi Snow Floor + Clean Sculpted Cornices)
# ---------------------------------------------------------------------------

def _smooth_series(vals: np.ndarray, radius: int = 4, passes: int = 3) -> np.ndarray:
    arr = vals.astype(np.float64).copy()
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / max(1.0, radius * 0.55)) ** 2)
    kernel /= kernel.sum()
    for _ in range(passes):
        padded = np.pad(arr, radius, mode="edge")
        arr = np.convolve(padded, kernel, mode="valid")
    return arr


def _make_ridge_cornice_blade(
    ridge_pts: list[tuple[float, float, float]],
    overhang_dir_x: float,
    windward_width: float,
    overhang_reach: float,
    thickness: float,
    seed: int,
) -> bmesh.types.BMesh:
    """Create a sleek, knife-edge overhanging wind-sculpted snow cornice sitting cleanly ABOVE rock ridge peaks."""
    bm = bmesh.new()
    n_seg = len(ridge_pts)
    # Tapered wind-carved snow wave profile: smooth windward mantle -> sharp thin curling overhang lip -> deep root
    profile_raw = [
        (-1.25, -1.10),  # Windward skirt smoothly buried into rock slope
        (-0.68, -0.15),  # Windward snow ramp
        (-0.14,  0.48),  # Windward shoulder
        ( 0.36,  0.76),  # Elevated snow crest (strictly clears rock peak!)
        ( 0.86,  0.66),  # Curling leeward lip top
        ( 1.22,  0.34),  # Razor-sharp wind-carved overhang lip
        ( 0.90,  0.16),  # Tight concave underside
        ( 0.42, -0.02),  # Shadowed under-cornice arch
        ( 0.04, -0.45),  # Cliff lip contact
        (-0.34, -1.15),  # Deep anchor into rock ridge
        (-0.86, -1.22),  # Windward deep root
    ]
    n_prof = len(profile_raw)

    rings = []
    for i, (px, py, pz) in enumerate(ridge_pts):
        t = i / max(1, n_seg - 1)
        end_taper = max(0.10, math.sin(t * math.pi) ** 0.72)
        wave = 1.0 + 0.16 * math.sin(py * 0.19 + seed) + 0.09 * math.cos(py * 0.41 - seed * 0.7)
        ring = []
        for ux, uz in profile_raw:
            lx = (ux * overhang_reach if ux > 0 else ux * windward_width) * end_taper * wave * overhang_dir_x
            lz = uz * thickness * end_taper * (0.86 + 0.16 * wave)
            wx = px + lx
            wy = py
            # Add subtle wind-scoured sastrugi micro-undulation along cornice top
            ripple = 0.12 * math.sin(wy * 0.55 + ux * 2.1 + seed) * end_taper if uz > 0.0 else 0.0
            wz = pz + lz + ripple
            ring.append(bm.verts.new((wx, wy, max(0.3, wz))))
        rings.append(ring)

    for i in range(n_seg - 1):
        r0, r1 = rings[i], rings[i + 1]
        for k in range(n_prof):
            kn = (k + 1) % n_prof
            bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))

    for cap_ring, flip in ((rings[0], True), (rings[-1], False)):
        center = sum((v.co for v in cap_ring), Vector()) / n_prof
        cv = bm.verts.new(center)
        for k in range(n_prof):
            kn = (k + 1) % n_prof
            if flip:
                bm.faces.new((cv, cap_ring[kn], cap_ring[k]))
            else:
                bm.faces.new((cv, cap_ring[k], cap_ring[kn]))

    # Mark clean seams along razor cornice lip (k=5), buried windward root (k=n_prof-1),
    # mid-length cuts (for compact square UV packing!), and end caps
    for i in range(n_seg - 1):
        for ks in (5, n_prof - 1):
            e = bm.edges.get((rings[i][ks], rings[i + 1][ks]))
            if e is not None:
                e.seam = True
    cut_rings = [rings[0], rings[-1]]
    if n_seg >= 24:
        cut_rings.append(rings[n_seg // 2])
    for cap_ring in cut_rings:
        for k in range(n_prof):
            e = bm.edges.get((cap_ring[k], cap_ring[(k + 1) % n_prof]))
            if e is not None:
                e.seam = True

    _clean_and_triangulate_bmesh(bm, min_edge=2e-3)
    _ensure_outward_volume(bm)
    for f in bm.faces:
        f.smooth = True
    return bm


def _make_corridor_sastrugi_bmesh() -> bmesh.types.BMesh:
    """High-resolution asymmetric wind-carved Sastrugi snow floor (eliminates smooth plastic look!).

    Features:
      - 136 x 176 mesh resolution -> crisp 3D wind-carved sastrugi ridges & scour troughs right under Mark 50 camera
      - Asymmetric windward-steep / leeward-tapered sastrugi waves warped organically along canyon wind streamlines
      - Strictly calibrated floor elevation preserving 2.4-4.5m clearance below src/cloudpass/route.js camera path
    """
    nx, ny = 136, 176
    ys = np.linspace(-34.2, 34.2, ny)
    u_vals = np.linspace(-1.0, 1.0, nx)

    top_xyz = np.zeros((ny, nx, 3), dtype=np.float64)
    bot_z_grid = np.zeros((ny, nx), dtype=np.float64)

    for j, y in enumerate(ys):
        cx = float(corridor_center_x(y))
        hw = float(corridor_half_width(y)) * 0.90
        xs_row = cx + u_vals * hw
        ys_row = np.full_like(xs_row, y)

        floor_z = float(corridor_floor_z(y))
        rock_z = cliff_height_field(xs_row, ys_row)
        # Smooth concave snow-bank rise up into rock flanks, then dive cleanly into cliff base (0 coplanar z-fighting!)
        bank_lift = 1.15 * (u_vals ** 2)
        base_surf = np.minimum(rock_z, floor_z + bank_lift + 1.45)

        # Curved canyon wind streamline coordinates with strong organic domain warping (ZERO regular stripes!)
        warp_x = 1.65 * fbm_3d(xs_row / 7.5, ys_row / 9.0, np.full_like(xs_row, 0.4), octaves=3)
        warp_y = 1.85 * fbm_3d(xs_row / 8.0 + 4.3, ys_row / 9.5 - 2.7, np.full_like(xs_row, 1.1), octaves=3)
        wx = xs_row + warp_x
        wy = ys_row + warp_y

        # Cross-wind / along-wind oriented high-altitude storm Sastrugi coordinates
        wind_along = wx * 0.34 + wy * 0.94
        wind_cross = -wx * 0.94 + wy * 0.34

        # Macro asymmetric wind-blown snowdrift dunes (6-11m scale)
        drift_macro = fbm_3d(wind_along / 9.5, wind_cross / 3.8, np.full_like(xs_row, 1.7), octaves=3)

        # Meso sharp asymmetric Sastrugi waves (steep windward undercut brow + long swept leeward tail!)
        # Modulated by an irregular patch envelope so sastrugi occur in natural clustered wind-scoured tongues
        patch_env = 0.45 + 0.55 * smoothstep(-0.35, 0.45, fbm_3d(wx / 6.2, wy / 7.2, np.full_like(xs_row, 3.1), octaves=2))
        sast_phase = (wind_cross / 1.95) + 0.55 * fbm_3d(wind_along / 4.2, wind_cross / 2.2, np.full_like(xs_row, 0.9), octaves=2)
        sast_frac = sast_phase - np.floor(sast_phase)
        # Asymmetric sharp ridge: rises steeply in [0..0.24], decays gently in [0.24..1.0]
        sast_asym = np.where(sast_frac < 0.24, (sast_frac / 0.24) ** 0.72, (1.0 - (sast_frac - 0.24) / 0.76) ** 1.45) - 0.42

        # Fine wind-scoured snow crust ripples (1.0-2.0m ridged tongues)
        sast_fine = (ridged_3d(wind_along / 3.8 + 2.1, wind_cross / 1.15, np.full_like(xs_row, 2.3), octaves=3) - 0.38)

        center_dom = 1.0 - smoothstep(0.70, 1.0, np.abs(u_vals))
        y_feather = 1.0 - smoothstep(29.8, 34.2, abs(y))

        # Keep central flight corridor thickness realistic (~0.65-1.15m above rock base -> Mark 50 stays ~2.7m above snow!)
        snow_relief = (
            0.55
            + 0.32 * center_dom
            + 0.34 * drift_macro
            + 0.32 * sast_asym * patch_env
            + 0.24 * sast_fine * patch_env
        ) * (0.30 + 0.70 * y_feather)

        # Dive snow edge cleanly into rock flanks (>45 deg intersection angle -> ZERO coplanar z-fighting!)
        edge_tuck = -2.35 * smoothstep(0.84, 1.0, np.abs(u_vals))
        top_z = np.maximum(0.88, base_surf + 0.18 + snow_relief * (0.32 + 0.68 * center_dom) + edge_tuck)
        # Guarantee >= 0.55m thickness everywhere (ZERO back-to-back faces) and >= 0.28m above cliff Z=0 bottom!
        bot_z = np.maximum(0.28, np.minimum(top_z - 0.55, base_surf - 1.55))

        top_xyz[j, :, 0] = xs_row
        top_xyz[j, :, 1] = ys_row
        top_xyz[j, :, 2] = top_z
        bot_z_grid[j, :] = bot_z

    bm = bmesh.new()
    top_v = [[bm.verts.new(tuple(top_xyz[j, i])) for i in range(nx)] for j in range(ny)]
    for j in range(ny - 1):
        for i in range(nx - 1):
            bm.faces.new((top_v[j][i], top_v[j][i + 1], top_v[j + 1][i + 1], top_v[j + 1][i]))

    perim_top = []
    perim_bot_co = []
    for i in range(nx - 1):
        perim_top.append(top_v[0][i])
        perim_bot_co.append((float(top_xyz[0, i, 0]), float(top_xyz[0, i, 1]), float(bot_z_grid[0, i])))
    for j in range(ny - 1):
        perim_top.append(top_v[j][nx - 1])
        perim_bot_co.append((float(top_xyz[j, nx - 1, 0]), float(top_xyz[j, nx - 1, 1]), float(bot_z_grid[j, nx - 1])))
    for i in range(nx - 1, 0, -1):
        perim_top.append(top_v[ny - 1][i])
        perim_bot_co.append((float(top_xyz[ny - 1, i, 0]), float(top_xyz[ny - 1, i, 1]), float(bot_z_grid[ny - 1, i])))
    for j in range(ny - 1, 0, -1):
        perim_top.append(top_v[j][0])
        perim_bot_co.append((float(top_xyz[j, 0, 0]), float(top_xyz[j, 0, 1]), float(bot_z_grid[j, 0])))

    perim_bot = [bm.verts.new(co) for co in perim_bot_co]
    avg_c = np.mean(np.array(perim_bot_co), axis=0)
    bot_center = bm.verts.new((float(avg_c[0]), float(avg_c[1]), max(0.30, min(0.45, float(avg_c[2])))))

    n_p = len(perim_top)
    for k in range(n_p):
        kn = (k + 1) % n_p
        bm.faces.new((perim_bot[k], perim_bot[kn], perim_top[kn], perim_top[k]))
        bm.faces.new((bot_center, perim_bot[kn], perim_bot[k]))

    # Mark clean seams splitting corridor snow floor into 2x3 balanced continuous sheets + perimeter skirt
    for ic in (nx // 2,):
        for j in range(ny - 1):
            e = bm.edges.get((top_v[j][ic], top_v[j + 1][ic]))
            if e is not None:
                e.seam = True
    for jr in (ny // 3, (2 * ny) // 3):
        for i in range(nx - 1):
            e = bm.edges.get((top_v[jr][i], top_v[jr][i + 1]))
            if e is not None:
                e.seam = True
    for k in range(n_p):
        kn = (k + 1) % n_p
        for a, b in ((perim_top[k], perim_top[kn]), (perim_bot[k], perim_bot[kn])):
            e = bm.edges.get((a, b))
            if e is not None:
                e.seam = True
        if k == 0:
            ev = bm.edges.get((perim_bot[k], perim_top[k]))
            if ev is not None:
                ev.seam = True

    _clean_and_triangulate_bmesh(bm, min_edge=2e-3)
    _ensure_outward_volume(bm)
    for f in bm.faces:
        f.smooth = True
    return bm


def build_snow_cornice() -> bpy.types.Object:
    """Build SM_SnowCornice: clean overhanging ridge cornices (zero rock clipping!) + high-res sastrugi floor."""
    bm_all = bmesh.new()

    def _merge(sub_bm: bmesh.types.BMesh):
        tmp_me = bpy.data.meshes.new("__tmp_snow__")
        sub_bm.to_mesh(tmp_me)
        sub_bm.free()
        bm_all.from_mesh(tmp_me)
        bpy.data.meshes.remove(tmp_me)

    def _sample_clean_ridge(ys: np.ndarray, x_min: float, x_max: float) -> list[tuple[float, float, float]]:
        raw_x = []
        for y in ys:
            cand_x = np.linspace(x_min, x_max, 42)
            cand_z = cliff_height_field(cand_x, np.full_like(cand_x, y))
            raw_x.append(float(cand_x[int(np.argmax(cand_z))]))
        sm_x = _smooth_series(np.array(raw_x), radius=5, passes=4)
        # Sample local peak envelope across +-1.8m around the ridge so rock peaks NEVER poke through the snow cap!
        peak_z = np.zeros_like(ys)
        for idx, (rx, ry) in enumerate(zip(sm_x, ys)):
            ox = np.linspace(rx - 1.8, rx + 1.8, 9)
            peak_z[idx] = float(np.max(cliff_height_field(ox, np.full_like(ox, ry))))
        sm_z = _smooth_series(peak_z, radius=2, passes=2) + 0.32
        return [(float(x), float(y), float(z)) for x, y, z in zip(sm_x, ys, sm_z)]

    # 1. West main summit sleek sweeping overhanging snow cornice (dramatic POI_WindPass crest!)
    # East jagged rocky spires stay authentic raw fractured rock + icefall (no plump white pillow blobs!)
    west_ys = np.linspace(-24.0, 24.0, 56)
    west_pts = _sample_clean_ridge(west_ys, -33.5, -22.0)
    _merge(_make_ridge_cornice_blade(west_pts, overhang_dir_x=1.0, windward_width=4.6, overhang_reach=3.1, thickness=1.18, seed=701))

    # 2. High-resolution asymmetric sastrugi wind-packed corridor snow floor
    _merge(_make_corridor_sastrugi_bmesh())

    mesh = bpy.data.meshes.new("SM_SnowCornice")
    bm_all.to_mesh(mesh)
    bm_all.free()
    mesh.update()

    obj = bpy.data.objects.new("SM_SnowCornice", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# Grounding, Normalization & POI Anchors
# ---------------------------------------------------------------------------

def ground_and_normalize_assembly(objs: list[bpy.types.Object], target_height: float = 38.0) -> dict:
    """Shift assembly to bottom-center Z=0, gently calibrate Z height near 38m, and ensure identity (1,1,1) transforms."""
    bpy.context.view_layer.update()
    all_pts = [ob.matrix_world @ v.co for ob in objs for v in ob.data.vertices]
    xs = [p.x for p in all_pts]
    ys = [p.y for p in all_pts]
    zs = [p.z for p in all_pts]

    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    min_z = min(zs)
    cur_h = max(zs) - min_z
    z_scale = target_height / cur_h if abs(cur_h - target_height) > 1.2 else 1.0

    for ob in objs:
        for v in ob.data.vertices:
            v.co.x -= cx
            v.co.y -= cy
            v.co.z = (v.co.z - min_z) * z_scale
        ob.data.update()
        ob.location = (0.0, 0.0, 0.0)
        ob.rotation_euler = (0.0, 0.0, 0.0)
        ob.scale = (1.0, 1.0, 1.0)

    bpy.context.view_layer.update()
    pts2 = [ob.matrix_world @ v.co for ob in objs for v in ob.data.vertices]
    xs2, ys2, zs2 = [p.x for p in pts2], [p.y for p in pts2], [p.z for p in pts2]
    return {
        "shift_applied": [round(-cx, 4), round(-cy, 4), round(-min_z, 4)],
        "z_scale_applied": round(z_scale, 4),
        "min": [round(min(xs2), 3), round(min(ys2), 3), round(min(zs2), 3)],
        "max": [round(max(xs2), 3), round(max(ys2), 3), round(max(zs2), 3)],
        "dimensions": [
            round(max(xs2) - min(xs2), 3),
            round(max(ys2) - min(ys2), 3),
            round(max(zs2) - min(zs2), 3),
        ],
    }


def create_poi_anchors(bounds_info: dict) -> list[bpy.types.Object]:
    """Create POI_WindPass and POI_BlueIce Empty landmark anchors."""
    sx, sy, sz = bounds_info["shift_applied"]
    zs = bounds_info["z_scale_applied"]

    # POI_WindPass: Dramatic vantage point right by the West stratified metamorphic cliff & overhanging cornice
    poi_pass = bpy.data.objects.new("POI_WindPass", None)
    poi_pass.empty_display_type = "PLAIN_AXES"
    poi_pass.empty_display_size = 3.0
    poi_pass.location = (-13.0 + sx, 5.2 + sy, (21.0 + sz) * zs)
    bpy.context.scene.collection.objects.link(poi_pass)

    # POI_BlueIce: Close-up vantage point facing the hero East fault-hugging jagged glacier blue-ice ridge
    poi_ice = bpy.data.objects.new("POI_BlueIce", None)
    poi_ice.empty_display_type = "PLAIN_AXES"
    poi_ice.empty_display_size = 3.0
    poi_ice.location = (12.0 + sx, -13.5 + sy, (10.5 + sz) * zs)
    bpy.context.scene.collection.objects.link(poi_ice)

    return [poi_pass, poi_ice]


# ---------------------------------------------------------------------------
# Equal-Texel-Density Non-Overlapping UV Unwrap + Stretch/Density Verification
# ---------------------------------------------------------------------------

def verify_uv_stats(ob: bpy.types.Object) -> dict:
    """Measure UV coverage, overlap, OOB, and 3D-to-UV stretch ratio on steep vertical vs flat faces."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    uv_layer = bm.loops.layers.uv.active
    n = 128
    owner = np.full((n, n), -1, dtype=np.int64)
    over = np.zeros((n, n), dtype=bool)
    zero_area = 0
    oob = 0
    total_loops = 0

    steep_densities = []
    flat_densities = []
    steep_aniso = []

    for f in bm.faces:
        pts = [l[uv_layer].uv.copy() for l in f.loops]
        for p in pts:
            total_loops += 1
            if p.x < -1e-4 or p.y < -1e-4 or p.x > 1.0001 or p.y > 1.0001:
                oob += 1
        a2 = sum(pts[i].x * pts[(i + 1) % len(pts)].y - pts[(i + 1) % len(pts)].x * pts[i].y for i in range(len(pts)))
        uv_area = 0.5 * abs(a2)
        if uv_area < 1e-12:
            zero_area += 1
            continue

        # Measure real-world texel density & aspect stretch on visible triangles (v > 0.04)
        c_v = sum(p.y for p in pts) / len(pts)
        area_3d = f.calc_area()
        if c_v > 0.04 and area_3d > 1e-5 and len(f.verts) == 3:
            density = math.sqrt(uv_area / area_3d)  # UV units per meter
            nz = abs(f.normal.z)
            # Compute triangle Jacobian singular value ratio (anisotropy: 1.0 = zero stretch!)
            p0, p1, p2 = (v.co for v in f.verts)
            e1 = p1 - p0
            e2 = p2 - p0
            e1_len = e1.length
            if e1_len > 1e-6:
                u_axis = e1 / e1_len
                v_axis = f.normal.cross(u_axis).normalized()
                x1, y1 = e1_len, 0.0
                x2, y2 = e2.dot(u_axis), e2.dot(v_axis)
                det3 = x1 * y2 - x2 * y1
                if abs(det3) > 1e-8:
                    du1, dv1 = pts[1].x - pts[0].x, pts[1].y - pts[0].y
                    du2, dv2 = pts[2].x - pts[0].x, pts[2].y - pts[0].y
                    # Map 2D tangent-plane coords -> UV via J = dUV * inv(dXY)
                    inv00, inv01 = y2 / det3, -y1 / det3
                    inv10, inv11 = -x2 / det3, x1 / det3
                    j00 = du1 * inv00 + du2 * inv10
                    j01 = du1 * inv01 + du2 * inv11
                    j10 = dv1 * inv00 + dv2 * inv10
                    j11 = dv1 * inv01 + dv2 * inv11
                    # Singular values of 2x2 J
                    tr = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
                    det_j = abs(j00 * j11 - j01 * j10)
                    disc = max(0.0, tr * tr - 4.0 * det_j * det_j)
                    smax = math.sqrt(0.5 * (tr + math.sqrt(disc)))
                    smin = math.sqrt(max(1e-12, 0.5 * (tr - math.sqrt(disc))))
                    aniso = min(20.0, smax / smin)
                    if nz < 0.40:
                        steep_densities.append(density)
                        steep_aniso.append(aniso)
                    elif nz > 0.70:
                        flat_densities.append(density)

        xs = [p.x for p in pts]
        ys = [p.y for p in pts]
        x0, x1 = max(0, int(min(xs) * n)), min(n, int(max(xs) * n) + 1)
        y0, y1 = max(0, int(min(ys) * n)), min(n, int(max(ys) * n) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        cx_g, cy_g = np.meshgrid((np.arange(x0, x1) + 0.5) / n, (np.arange(y0, y1) + 0.5) / n, indexing="ij")
        inside = np.zeros(cx_g.shape, dtype=bool)
        for i in range(1, len(pts) - 1):
            t = (pts[0], pts[i], pts[i + 1])
            d = [(t[(k + 1) % 3].x - t[k].x) * (cy_g - t[k].y) - (t[(k + 1) % 3].y - t[k].y) * (cx_g - t[k].x) for k in range(3)]
            inside |= ((d[0] >= 0) & (d[1] >= 0) & (d[2] >= 0)) | ((d[0] <= 0) & (d[1] <= 0) & (d[2] <= 0))
        win, ov = owner[x0:x1, y0:y1], over[x0:x1, y0:y1]
        ov |= inside & (win >= 0) & (win != f.index)
        win[inside & (win < 0)] = f.index

    bm.free()
    used = int((owner >= 0).sum())
    overlap = int(over.sum())
    steep_med = float(np.median(steep_densities)) if steep_densities else 0.0
    flat_med = float(np.median(flat_densities)) if flat_densities else 0.0
    aniso_med = float(np.median(steep_aniso)) if steep_aniso else 1.0
    return {
        "uv_zero_area_faces": zero_area,
        "uv_oob_pct": round(100.0 * oob / max(total_loops, 1), 3),
        "uv_overlap_pct": round(100.0 * overlap / max(used, 1), 3),
        "uv_coverage_pct": round(100.0 * used / (n * n), 2),
        "steep_texel_density_uv_per_m": round(steep_med, 5),
        "flat_texel_density_uv_per_m": round(flat_med, 5),
        "steep_vs_flat_density_ratio": round(steep_med / max(flat_med, 1e-6), 3) if flat_med > 0 else 1.0,
        "steep_median_stretch_aniso": round(aniso_med, 3),
    }


def _select_faces_mask(ob: bpy.types.Object, mask_fn) -> tuple[int, int]:
    """Select faces where mask_fn(face) is True in Object mode (ready for Edit-mode UV ops)."""
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    n_true = 0
    n_false = 0
    for f in bm.faces:
        flag = bool(mask_fn(f))
        f.select = flag
        if flag:
            n_true += 1
        else:
            n_false += 1
    bm.to_mesh(me)
    bm.free()
    me.update()
    return n_true, n_false


def _remap_uv_region(ob: bpy.types.Object, mask_fn, u_min: float, u_max: float, v_min: float, v_max: float) -> None:
    """Linearly remap UVs of faces matching mask_fn from their bounding box into [u_min, u_max] x [v_min, v_max]."""
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    uv_layer = bm.loops.layers.uv.active
    us, vs = [], []
    target_faces = [f for f in bm.faces if mask_fn(f)]
    for f in target_faces:
        for l in f.loops:
            us.append(l[uv_layer].uv.x)
            vs.append(l[uv_layer].uv.y)
    if not us:
        bm.free()
        return
    lo_u, hi_u = min(us), max(us)
    lo_v, hi_v = min(vs), max(vs)
    span_u = max(hi_u - lo_u, 1e-6)
    span_v = max(hi_v - lo_v, 1e-6)
    for f in target_faces:
        for l in f.loops:
            uv = l[uv_layer].uv
            nu = u_min + ((uv.x - lo_u) / span_u) * (u_max - u_min)
            nv = v_min + ((uv.y - lo_v) / span_v) * (v_max - v_min)
            l[uv_layer].uv = (nu, nv)
    bm.to_mesh(me)
    bm.free()
    me.update()


def unwrap_equal_density_visibility_weighted(
    ob: bpy.types.Object,
    hidden_fn,
    far_fn=None,
    angle_limit_deg: float = 46.0,
    island_margin: float = 0.0022,
) -> dict:
    """Zero-stretch equal-texel-density conformal UV unwrap with optional 3-tier visibility budget!

    - Hero close-up faces: ABF conformal unwrap + average_islands_scale + tight CONCAVE pack into upper 84% (or 95%)
      of the 2048x2048 atlas -> ~4x sharper close-up texel density on 90 deg corridor cliffs!
    - Distant outer back-slopes (far_fn): packed cleanly into V in [0.036, 0.145] (11% of atlas).
    - Hidden bottom caps & outer perimeter skirts (hidden_fn): packed into V in [0.004, 0.026] (2.2% of atlas).
    """
    me = ob.data
    while me.uv_layers:
        me.uv_layers.remove(me.uv_layers[0])
    me.uv_layers.new(name="UVMap")

    for o in bpy.context.scene.objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob

    def _is_far(f):
        return (far_fn is not None) and (not hidden_fn(f)) and bool(far_fn(f))

    def _is_hero(f):
        return (not hidden_fn(f)) and (not _is_far(f))

    def _unwrap_band(mask_fn, v_lo: float, v_hi: float, use_smart: bool = False):
        n_sel, _ = _select_faces_mask(ob, mask_fn)
        if n_sel == 0:
            return
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type="FACE")
        if use_smart:
            bpy.ops.uv.smart_project(
                angle_limit=math.radians(65.0),
                island_margin=0.005,
                area_weight=0.0,
                correct_aspect=True,
                scale_to_bounds=False,
            )
            bpy.ops.uv.pack_islands(
                rotate=True,
                scale=True,
                merge_overlap=False,
                margin_method="SCALED",
                margin=0.004,
                shape_method="AABB",
            )
        else:
            try:
                bpy.ops.uv.unwrap(method="MINIMUM_STRETCH", margin=island_margin)
            except TypeError:
                bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=island_margin)
            bpy.ops.uv.average_islands_scale()
            bpy.ops.uv.pack_islands(
                rotate=True,
                scale=True,
                merge_overlap=False,
                margin_method="SCALED",
                margin=island_margin,
                shape_method="CONCAVE",
            )
        bpy.ops.object.mode_set(mode="OBJECT")
        _remap_uv_region(ob, mask_fn, 0.006, 0.994, v_lo, v_hi)

    n_hid = _select_faces_mask(ob, hidden_fn)[0]
    n_far = _select_faces_mask(ob, _is_far)[0] if far_fn is not None else 0

    if n_far > 0 and n_hid > 0:
        _unwrap_band(_is_hero, 0.156, 0.994, use_smart=False)
        _unwrap_band(_is_far, 0.036, 0.144, use_smart=False)
        _unwrap_band(hidden_fn, 0.004, 0.026, use_smart=True)
    elif n_hid > 0:
        _unwrap_band(_is_hero, 0.040, 0.994, use_smart=False)
        _unwrap_band(hidden_fn, 0.004, 0.030, use_smart=True)
    else:
        _unwrap_band(lambda f: True, 0.006, 0.994, use_smart=False)

    return verify_uv_stats(ob)


# ---------------------------------------------------------------------------
# True 3D + Triplanar (Object-Space X/Y/Z Normal-Blended) Cycles Source Shaders
# ---------------------------------------------------------------------------

def _new_material(name: str) -> bpy.types.Material:
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    return mat


def _build_triplanar_weights_and_coords(nt, tex_coord, geo, sharpness: float = 6.0):
    """Build true Object-space Triplanar projection coordinates (XY, XZ, YZ) and normalized abs(Normal)^p weights."""
    L = nt.links.new

    sep_p = nt.nodes.new("ShaderNodeSeparateXYZ")
    L(tex_coord.outputs["Object"], sep_p.inputs["Vector"])

    # X-facing plane (vertical E/W walls): uses (Y, Z, 0)
    proj_x = nt.nodes.new("ShaderNodeCombineXYZ")
    L(sep_p.outputs["Y"], proj_x.inputs["X"])
    L(sep_p.outputs["Z"], proj_x.inputs["Y"])

    # Y-facing plane (vertical N/S walls): uses (X, Z, 0)
    proj_y = nt.nodes.new("ShaderNodeCombineXYZ")
    L(sep_p.outputs["X"], proj_y.inputs["X"])
    L(sep_p.outputs["Z"], proj_y.inputs["Y"])

    # Z-facing plane (horizontal shelves/floor): uses (X, Y, 0)
    proj_z = nt.nodes.new("ShaderNodeCombineXYZ")
    L(sep_p.outputs["X"], proj_z.inputs["X"])
    L(sep_p.outputs["Y"], proj_z.inputs["Y"])

    # Blend weights: pow(|N|, sharpness) normalized
    v_abs = nt.nodes.new("ShaderNodeVectorMath")
    v_abs.operation = "ABSOLUTE"
    L(geo.outputs["Normal"], v_abs.inputs[0])

    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    L(v_abs.outputs["Vector"], sep_n.inputs["Vector"])

    pows = []
    for axis in ("X", "Y", "Z"):
        mp = nt.nodes.new("ShaderNodeMath")
        mp.operation = "POWER"
        mp.inputs[1].default_value = sharpness
        L(sep_n.outputs[axis], mp.inputs[0])
        pows.append(mp)

    add_xy = nt.nodes.new("ShaderNodeMath")
    add_xy.operation = "ADD"
    L(pows[0].outputs["Value"], add_xy.inputs[0])
    L(pows[1].outputs["Value"], add_xy.inputs[1])

    add_xyz = nt.nodes.new("ShaderNodeMath")
    add_xyz.operation = "ADD"
    L(add_xy.outputs["Value"], add_xyz.inputs[0])
    L(pows[2].outputs["Value"], add_xyz.inputs[1])

    add_eps = nt.nodes.new("ShaderNodeMath")
    add_eps.operation = "ADD"
    add_eps.inputs[1].default_value = 1e-5
    L(add_xyz.outputs["Value"], add_eps.inputs[0])

    weights = []
    for mp in pows:
        dv = nt.nodes.new("ShaderNodeMath")
        dv.operation = "DIVIDE"
        L(mp.outputs["Value"], dv.inputs[0])
        L(add_eps.outputs["Value"], dv.inputs[1])
        weights.append(dv.outputs["Value"])

    return (proj_x.outputs["Vector"], proj_y.outputs["Vector"], proj_z.outputs["Vector"]), tuple(weights)


def _triplanar_blend_scalar(nt, sx, sy, sz, wx, wy, wz):
    """Return wx*sx + wy*sy + wz*sz scalar socket."""
    L = nt.links.new
    mx = nt.nodes.new("ShaderNodeMath")
    mx.operation = "MULTIPLY"
    L(sx, mx.inputs[0])
    L(wx, mx.inputs[1])

    my = nt.nodes.new("ShaderNodeMath")
    my.operation = "MULTIPLY"
    L(sy, my.inputs[0])
    L(wy, my.inputs[1])

    mz = nt.nodes.new("ShaderNodeMath")
    mz.operation = "MULTIPLY"
    L(sz, mz.inputs[0])
    L(wz, mz.inputs[1])

    a1 = nt.nodes.new("ShaderNodeMath")
    a1.operation = "ADD"
    L(mx.outputs["Value"], a1.inputs[0])
    L(my.outputs["Value"], a1.inputs[1])

    a2 = nt.nodes.new("ShaderNodeMath")
    a2.operation = "ADD"
    L(a1.outputs["Value"], a2.inputs[0])
    L(mz.outputs["Value"], a2.inputs[1])
    return a2.outputs["Value"]


def _build_cliff_source_material() -> bpy.types.Material:
    """V3 True 3D + Triplanar Himalayan Dark Metamorphic Rock Shader:
    - Object-space Triplanar (X/Y/Z normal-blended) sharp fractured rock cleavage & micro-striations ->
      90° vertical walls and horizontal ledges have identical razor-sharp detail, ZERO stretching!
    - True 3D tilted metamorphic foliation & bedding bands (dip ~24°) matching the 3D cliff geometry
    - Deep dark Himalayan slate-charcoal & weathered gneiss tone (Linear 0.014..0.095) + Cycles cavity AO darkening
    - Crisp wind-blown alpine snow ribbons lodging strictly on upward benches & incised ledges
    """
    mat = _new_material("M_AlpineCliff_Src")
    nt = mat.node_tree
    L = nt.links.new

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    L(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 12
    ao.inputs["Distance"].default_value = 4.2

    (px, py, pz), (wx, wy, wz) = _build_triplanar_weights_and_coords(nt, tex_coord, geo, sharpness=6.0)

    # --- Triplanar Layer A: Crisp Anisotropic Metamorphic Slate & Granite Fractures ---
    tri_rock_detail = []
    tri_sheared_crack = []
    for idx, p_sock in enumerate((px, py, pz)):
        # Balanced 1.9:1 foliation anisotropy (crisp layered granite/gneiss, ZERO stretched horizontal dashes!)
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(-18.0 if idx < 2 else 16.0))
        mp.inputs["Scale"].default_value = (0.48, 0.92 if idx < 2 else 0.50, 1.0)
        L(p_sock, mp.inputs["Vector"])

        n_warp = nt.nodes.new("ShaderNodeTexNoise")
        n_warp.noise_dimensions = "2D"
        n_warp.inputs["Scale"].default_value = 0.65
        n_warp.inputs["Detail"].default_value = 9.0
        n_warp.inputs["Roughness"].default_value = 0.68
        L(mp.outputs["Vector"], n_warp.inputs["Vector"])

        mix_w = nt.nodes.new("ShaderNodeMix")
        mix_w.data_type = "VECTOR"
        mix_w.inputs["Factor"].default_value = 0.30
        L(mp.outputs["Vector"], mix_w.inputs["A"])
        L(n_warp.outputs["Color"], mix_w.inputs["B"])

        # Crisp bounded FBM granite/gneiss block grain (ZERO black pinholes!)
        n_detail = nt.nodes.new("ShaderNodeTexNoise")
        n_detail.noise_dimensions = "2D"
        n_detail.noise_type = "FBM"
        n_detail.inputs["Scale"].default_value = 2.8
        n_detail.inputs["Detail"].default_value = 15.0
        n_detail.inputs["Roughness"].default_value = 0.74
        n_detail.inputs["Distortion"].default_value = 0.30
        L(mix_w.outputs["Result"], n_detail.inputs["Vector"])
        tri_rock_detail.append(n_detail.outputs["Fac"])

        # Cross-angled elongated tectonic fracture bands (organic dark slate cleavage, NEVER dots or cells!)
        mp_cr = nt.nodes.new("ShaderNodeMapping")
        mp_cr.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(32.0 if idx < 2 else -26.0))
        mp_cr.inputs["Scale"].default_value = (0.20, 0.85, 1.0)
        L(p_sock, mp_cr.inputs["Vector"])

        w_cr = nt.nodes.new("ShaderNodeTexWave")
        w_cr.wave_type = "BANDS"
        w_cr.bands_direction = "Y"
        w_cr.wave_profile = "SIN"
        w_cr.inputs["Scale"].default_value = 1.65
        w_cr.inputs["Distortion"].default_value = 12.0
        w_cr.inputs["Detail"].default_value = 12.0
        w_cr.inputs["Detail Scale"].default_value = 2.6
        w_cr.inputs["Detail Roughness"].default_value = 0.68
        L(mp_cr.outputs["Vector"], w_cr.inputs["Vector"])
        tri_sheared_crack.append(w_cr.outputs["Fac"])

    tri_detail = _triplanar_blend_scalar(nt, tri_rock_detail[0], tri_rock_detail[1], tri_rock_detail[2], wx, wy, wz)
    tri_crack = _triplanar_blend_scalar(nt, tri_sheared_crack[0], tri_sheared_crack[1], tri_sheared_crack[2], wx, wy, wz)

    ramp_fissure = nt.nodes.new("ShaderNodeValToRGB")
    ramp_fissure.color_ramp.elements[0].position = 0.08
    ramp_fissure.color_ramp.elements[0].color = (0.18, 0.18, 0.18, 1.0)
    ramp_fissure.color_ramp.elements[1].position = 0.32
    ramp_fissure.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    L(tri_crack, ramp_fissure.inputs["Fac"])

    # --- 3D Object-Space Layer B: Tilted Metamorphic Bedding Strata (matches 3D cliff geology!) ---
    noise_warp_lg = nt.nodes.new("ShaderNodeTexNoise")
    noise_warp_lg.inputs["Scale"].default_value = 0.08
    noise_warp_lg.inputs["Detail"].default_value = 8.0
    noise_warp_lg.inputs["Roughness"].default_value = 0.62
    L(tex_coord.outputs["Object"], noise_warp_lg.inputs["Vector"])

    vec_warp = nt.nodes.new("ShaderNodeMix")
    vec_warp.data_type = "VECTOR"
    vec_warp.inputs["Factor"].default_value = 0.16
    L(tex_coord.outputs["Object"], vec_warp.inputs["A"])
    L(noise_warp_lg.outputs["Color"], vec_warp.inputs["B"])

    map_strata = nt.nodes.new("ShaderNodeMapping")
    map_strata.inputs["Rotation"].default_value = (math.radians(-10.0), math.radians(-22.0), math.radians(12.0))
    map_strata.inputs["Scale"].default_value = (0.07, 0.07, 0.44)
    L(vec_warp.outputs["Result"], map_strata.inputs["Vector"])

    wave_bed = nt.nodes.new("ShaderNodeTexWave")
    wave_bed.wave_type = "BANDS"
    wave_bed.bands_direction = "Z"
    wave_bed.wave_profile = "SAW"
    wave_bed.inputs["Scale"].default_value = 1.55
    wave_bed.inputs["Distortion"].default_value = 9.0
    wave_bed.inputs["Detail"].default_value = 10.0
    wave_bed.inputs["Detail Scale"].default_value = 2.5
    wave_bed.inputs["Detail Roughness"].default_value = 0.66
    L(map_strata.outputs["Vector"], wave_bed.inputs["Vector"])

    noise_mineral = nt.nodes.new("ShaderNodeTexNoise")
    noise_mineral.inputs["Scale"].default_value = 0.12
    noise_mineral.inputs["Detail"].default_value = 9.0
    noise_mineral.inputs["Roughness"].default_value = 0.66
    L(tex_coord.outputs["Object"], noise_mineral.inputs["Vector"])

    noise_micro = nt.nodes.new("ShaderNodeTexNoise")
    noise_micro.inputs["Scale"].default_value = 4.2
    noise_micro.inputs["Detail"].default_value = 12.0
    noise_micro.inputs["Roughness"].default_value = 0.74
    L(tex_coord.outputs["Object"], noise_micro.inputs["Vector"])

    # Combine 3D strata + Triplanar fractured rock detail
    m_s1 = nt.nodes.new("ShaderNodeMath")
    m_s1.operation = "MULTIPLY"
    m_s1.inputs[1].default_value = 0.52
    L(wave_bed.outputs["Fac"], m_s1.inputs[0])

    m_s2 = nt.nodes.new("ShaderNodeMath")
    m_s2.operation = "MULTIPLY_ADD"
    m_s2.inputs[1].default_value = 0.48
    L(tri_detail, m_s2.inputs[0])
    L(m_s1.outputs["Value"], m_s2.inputs[2])

    # Deep Himalayan Dark Granite / Cold Slate Gneiss Albedo (dramatic dark rock vs bright snow & glacier ice!)
    ramp_rock = nt.nodes.new("ShaderNodeValToRGB")
    el = ramp_rock.color_ramp.elements
    el[0].position = 0.16
    el[0].color = (0.010, 0.012, 0.017, 1.0)   # Deep cold basaltic slate shadow
    el[1].position = 0.48
    el[1].color = (0.024, 0.027, 0.033, 1.0)   # Cold weathered alpine granite-slate
    e2 = ramp_rock.color_ramp.elements.new(0.76)
    e2.color = (0.042, 0.042, 0.045, 1.0)      # Weathered cool metamorphic gneiss
    e3 = ramp_rock.color_ramp.elements.new(0.94)
    e3.color = (0.074, 0.078, 0.086, 1.0)      # Pale cold quartz-feldspar foliation streak
    L(m_s2.outputs["Value"], ramp_rock.inputs["Fac"])

    ramp_mineral = nt.nodes.new("ShaderNodeValToRGB")
    ramp_mineral.color_ramp.elements[0].position = 0.25
    ramp_mineral.color_ramp.elements[0].color = (0.014, 0.019, 0.028, 1.0)
    ramp_mineral.color_ramp.elements[1].position = 0.80
    ramp_mineral.color_ramp.elements[1].color = (0.048, 0.039, 0.034, 1.0)
    L(noise_mineral.outputs["Fac"], ramp_mineral.inputs["Fac"])

    mix_rock_tone = nt.nodes.new("ShaderNodeMix")
    mix_rock_tone.data_type = "RGBA"
    mix_rock_tone.inputs["Factor"].default_value = 0.28
    L(ramp_rock.outputs["Color"], mix_rock_tone.inputs["A"])
    L(ramp_mineral.outputs["Color"], mix_rock_tone.inputs["B"])

    # Darken sharp Triplanar fracture crevices
    mix_fissure = nt.nodes.new("ShaderNodeMix")
    mix_fissure.data_type = "RGBA"
    mix_fissure.inputs["A"].default_value = (0.006, 0.007, 0.010, 1.0)
    L(ramp_fissure.outputs["Color"], mix_fissure.inputs["Factor"])
    L(mix_rock_tone.outputs["Result"], mix_fissure.inputs["B"])

    # Subtle Cycles cavity AO darkening in rock overhangs & basal scree seams
    ramp_ao_cav = nt.nodes.new("ShaderNodeValToRGB")
    ramp_ao_cav.color_ramp.elements[0].position = 0.18
    ramp_ao_cav.color_ramp.elements[0].color = (0.42, 0.45, 0.50, 1.0)
    ramp_ao_cav.color_ramp.elements[1].position = 0.85
    ramp_ao_cav.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    L(ao.outputs["AO"], ramp_ao_cav.inputs["Fac"])

    mix_rock_ao = nt.nodes.new("ShaderNodeMix")
    mix_rock_ao.data_type = "RGBA"
    mix_rock_ao.blend_type = "MULTIPLY"
    mix_rock_ao.inputs["Factor"].default_value = 1.0
    L(mix_fissure.outputs["Result"], mix_rock_ao.inputs["A"])
    L(ramp_ao_cav.outputs["Color"], mix_rock_ao.inputs["B"])

    # --- Crisp Wind-Blown Snow Ribbons on Ledges & Gentle Slopes (Steep walls stay raw dark fractured rock!) ---
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    L(geo.outputs["Normal"], sep_n.inputs["Vector"])

    noise_snow_break = nt.nodes.new("ShaderNodeTexNoise")
    noise_snow_break.inputs["Scale"].default_value = 0.42
    noise_snow_break.inputs["Detail"].default_value = 10.0
    noise_snow_break.inputs["Roughness"].default_value = 0.70
    L(tex_coord.outputs["Object"], noise_snow_break.inputs["Vector"])

    m_sn1 = nt.nodes.new("ShaderNodeMath")
    m_sn1.operation = "MULTIPLY_ADD"
    m_sn1.inputs[1].default_value = 0.30
    m_sn1.inputs[2].default_value = -0.15
    L(noise_snow_break.outputs["Fac"], m_sn1.inputs[0])

    m_sn2 = nt.nodes.new("ShaderNodeMath")
    m_sn2.operation = "ADD"
    L(sep_n.outputs["Z"], m_sn2.inputs[0])
    L(m_sn1.outputs["Value"], m_sn2.inputs[1])

    m_ledge_snow = nt.nodes.new("ShaderNodeMath")
    m_ledge_snow.operation = "MULTIPLY"
    m_ledge_snow.inputs[1].default_value = 0.13
    L(wave_bed.outputs["Fac"], m_ledge_snow.inputs[0])

    m_sn3 = nt.nodes.new("ShaderNodeMath")
    m_sn3.operation = "ADD"
    L(m_sn2.outputs["Value"], m_sn3.inputs[0])
    L(m_ledge_snow.outputs["Value"], m_sn3.inputs[1])

    ramp_snow_mask = nt.nodes.new("ShaderNodeValToRGB")
    ramp_snow_mask.color_ramp.elements[0].position = 0.70
    ramp_snow_mask.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp_snow_mask.color_ramp.elements[1].position = 0.82
    ramp_snow_mask.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    L(m_sn3.outputs["Value"], ramp_snow_mask.inputs["Fac"])

    ramp_snow_col = nt.nodes.new("ShaderNodeValToRGB")
    ramp_snow_col.color_ramp.elements[0].position = 0.2
    ramp_snow_col.color_ramp.elements[0].color = (0.54, 0.66, 0.78, 1.0)
    ramp_snow_col.color_ramp.elements[1].position = 0.8
    ramp_snow_col.color_ramp.elements[1].color = (0.78, 0.83, 0.88, 1.0)
    L(noise_micro.outputs["Fac"], ramp_snow_col.inputs["Fac"])

    mix_col_final = nt.nodes.new("ShaderNodeMix")
    mix_col_final.data_type = "RGBA"
    L(ramp_snow_mask.outputs["Color"], mix_col_final.inputs["Factor"])
    L(mix_rock_ao.outputs["Result"], mix_col_final.inputs["A"])
    L(ramp_snow_col.outputs["Color"], mix_col_final.inputs["B"])
    L(mix_col_final.outputs["Result"], bsdf.inputs["Base Color"])

    # --- Roughness: matte fractured rock (0.74-0.96), icy damp crevices (0.34), wind-packed snow (0.48-0.80) ---
    ramp_r_rock = nt.nodes.new("ShaderNodeValToRGB")
    ramp_r_rock.color_ramp.elements[0].position = 0.15
    ramp_r_rock.color_ramp.elements[0].color = (0.74, 0.74, 0.74, 1.0)
    ramp_r_rock.color_ramp.elements[1].position = 0.85
    ramp_r_rock.color_ramp.elements[1].color = (0.96, 0.96, 0.96, 1.0)
    L(tri_detail, ramp_r_rock.inputs["Fac"])

    mix_r_crack = nt.nodes.new("ShaderNodeMix")
    mix_r_crack.data_type = "FLOAT"
    mix_r_crack.inputs["A"].default_value = 0.34
    L(ramp_fissure.outputs["Color"], mix_r_crack.inputs["Factor"])
    L(ramp_r_rock.outputs["Color"], mix_r_crack.inputs["B"])

    ramp_r_snow = nt.nodes.new("ShaderNodeValToRGB")
    ramp_r_snow.color_ramp.elements[0].position = 0.2
    ramp_r_snow.color_ramp.elements[0].color = (0.48, 0.48, 0.48, 1.0)
    ramp_r_snow.color_ramp.elements[1].position = 0.8
    ramp_r_snow.color_ramp.elements[1].color = (0.80, 0.80, 0.80, 1.0)
    L(noise_micro.outputs["Fac"], ramp_r_snow.inputs["Fac"])

    mix_r_final = nt.nodes.new("ShaderNodeMix")
    mix_r_final.data_type = "FLOAT"
    L(ramp_snow_mask.outputs["Color"], mix_r_final.inputs["Factor"])
    L(mix_r_crack.outputs["Result"], mix_r_final.inputs["A"])
    L(ramp_r_snow.outputs["Color"], mix_r_final.inputs["B"])
    L(mix_r_final.outputs["Result"], bsdf.inputs["Roughness"])

    bsdf.inputs["Metallic"].default_value = 0.0

    # --- Crisp Multi-Scale Triplanar + 3D Rock Bump -> Baked into 2048 Tangent Normal ---
    bump_strata = nt.nodes.new("ShaderNodeBump")
    bump_strata.inputs["Strength"].default_value = 0.88
    bump_strata.inputs["Distance"].default_value = 0.28
    L(m_s2.outputs["Value"], bump_strata.inputs["Height"])

    bump_fissure = nt.nodes.new("ShaderNodeBump")
    bump_fissure.inputs["Strength"].default_value = 0.92
    bump_fissure.inputs["Distance"].default_value = 0.20
    L(ramp_fissure.outputs["Color"], bump_fissure.inputs["Height"])
    L(bump_strata.outputs["Normal"], bump_fissure.inputs["Normal"])

    inv_snow = nt.nodes.new("ShaderNodeMath")
    inv_snow.operation = "SUBTRACT"
    inv_snow.inputs[0].default_value = 1.0
    L(ramp_snow_mask.outputs["Color"], inv_snow.inputs[1])

    grain_str = nt.nodes.new("ShaderNodeMath")
    grain_str.operation = "MULTIPLY_ADD"
    grain_str.inputs[1].default_value = 0.78
    grain_str.inputs[2].default_value = 0.14
    L(inv_snow.outputs["Value"], grain_str.inputs[0])

    bump_grain = nt.nodes.new("ShaderNodeBump")
    bump_grain.inputs["Distance"].default_value = 0.08
    L(grain_str.outputs["Value"], bump_grain.inputs["Strength"])
    L(noise_micro.outputs["Fac"], bump_grain.inputs["Height"])
    L(bump_fissure.outputs["Normal"], bump_grain.inputs["Normal"])

    L(bump_grain.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_blue_ice_source_material() -> bpy.types.Material:
    """V3.2 Authentic Compressed Glacier Blue-Ice Shader (ZERO Voronoi cells, ZERO horizontal zebra stripes!):
    - Pure organic 3D multi-scale FBM compressed glacial density & Cycles AO sapphire absorption gradient
    - Smooth conchoidal ablation scoops + crisp wind-fluted micro-relief in Tangent Normal
    - Natural snow/rime dusting accumulating on flatter upward-facing ice ledges & shelves
    """
    mat = _new_material("M_GlacierBlueIce_Src")
    nt = mat.node_tree
    L = nt.links.new

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    L(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    geo = nt.nodes.new("ShaderNodeNewGeometry")

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 14
    ao.inputs["Distance"].default_value = 4.6

    # Gently stretched organic glacial compression cloudiness (FBM ONLY — zero periodic zebra Wave stripes!)
    map_band = nt.nodes.new("ShaderNodeMapping")
    map_band.inputs["Rotation"].default_value = (math.radians(14.0), math.radians(-20.0), math.radians(12.0))
    map_band.inputs["Scale"].default_value = (0.22, 0.22, 0.52)
    L(tex_coord.outputs["Object"], map_band.inputs["Vector"])

    noise_bands = nt.nodes.new("ShaderNodeTexNoise")
    noise_bands.noise_type = "FBM"
    noise_bands.inputs["Scale"].default_value = 1.45
    noise_bands.inputs["Detail"].default_value = 10.0
    noise_bands.inputs["Roughness"].default_value = 0.58
    noise_bands.inputs["Distortion"].default_value = 1.25
    L(map_band.outputs["Vector"], noise_bands.inputs["Vector"])

    # Secondary organic internal cloud/bubble density variation
    noise_depth = nt.nodes.new("ShaderNodeTexNoise")
    noise_depth.noise_type = "FBM"
    noise_depth.inputs["Scale"].default_value = 0.52
    noise_depth.inputs["Detail"].default_value = 8.0
    noise_depth.inputs["Roughness"].default_value = 0.62
    L(tex_coord.outputs["Object"], noise_depth.inputs["Vector"])

    # Soft vertical/oblique glacial wind-melt ablation flutes (anisotropic FBM)
    map_flute = nt.nodes.new("ShaderNodeMapping")
    map_flute.inputs["Rotation"].default_value = (math.radians(8.0), math.radians(-10.0), 0.0)
    map_flute.inputs["Scale"].default_value = (0.95, 0.95, 0.28)
    L(tex_coord.outputs["Object"], map_flute.inputs["Vector"])

    noise_flute = nt.nodes.new("ShaderNodeTexNoise")
    noise_flute.noise_type = "FBM"
    noise_flute.inputs["Scale"].default_value = 2.1
    noise_flute.inputs["Detail"].default_value = 8.0
    noise_flute.inputs["Roughness"].default_value = 0.56
    noise_flute.inputs["Distortion"].default_value = 0.55
    L(map_flute.outputs["Vector"], noise_flute.inputs["Vector"])

    # Smooth conchoidal melt-scallop undulations (normal-only subtle sculpting)
    noise_scallop = nt.nodes.new("ShaderNodeTexVoronoi")
    noise_scallop.feature = "SMOOTH_F1"
    noise_scallop.inputs["Scale"].default_value = 1.25
    noise_scallop.inputs["Smoothness"].default_value = 0.58
    L(tex_coord.outputs["Object"], noise_scallop.inputs["Vector"])

    # Fine frosty crystal surface micro-etching
    noise_micro = nt.nodes.new("ShaderNodeTexNoise")
    noise_micro.noise_type = "FBM"
    noise_micro.inputs["Scale"].default_value = 7.5
    noise_micro.inputs["Detail"].default_value = 10.0
    noise_micro.inputs["Roughness"].default_value = 0.66
    L(tex_coord.outputs["Object"], noise_micro.inputs["Vector"])

    # Combine organic 3D glacial cloudiness + AO for natural compressed glacial absorption gradient
    m_layer_mix = nt.nodes.new("ShaderNodeMath")
    m_layer_mix.operation = "MULTIPLY_ADD"
    m_layer_mix.inputs[1].default_value = 0.58
    L(noise_bands.outputs["Fac"], m_layer_mix.inputs[0])
    m_w2 = nt.nodes.new("ShaderNodeMath")
    m_w2.operation = "MULTIPLY"
    m_w2.inputs[1].default_value = 0.42
    L(noise_depth.outputs["Fac"], m_w2.inputs[0])
    L(m_w2.outputs["Value"], m_layer_mix.inputs[2])

    m_ice_fac = nt.nodes.new("ShaderNodeMath")
    m_ice_fac.operation = "MULTIPLY_ADD"
    m_ice_fac.inputs[1].default_value = 0.64
    L(ao.outputs["AO"], m_ice_fac.inputs[0])
    m_b2 = nt.nodes.new("ShaderNodeMath")
    m_b2.operation = "MULTIPLY"
    m_b2.inputs[1].default_value = 0.36
    L(m_layer_mix.outputs["Value"], m_b2.inputs[0])
    L(m_b2.outputs["Value"], m_ice_fac.inputs[2])

    # Authentic Himalayan/Patagonian deep glacier blue palette (rich jewel sapphire-teal, never washed pastel!)
    ramp_ice = nt.nodes.new("ShaderNodeValToRGB")
    el = ramp_ice.color_ramp.elements
    el[0].position = 0.16
    el[0].color = (0.005, 0.038, 0.108, 1.0)   # Deep crevasse abyssal sapphire
    el[1].position = 0.48
    el[1].color = (0.022, 0.135, 0.285, 1.0)   # Dense compressed glacier cobalt-teal
    e2 = ramp_ice.color_ramp.elements.new(0.78)
    e2.color = (0.068, 0.265, 0.445, 1.0)      # Translucent alpine turquoise-blue core
    e3 = ramp_ice.color_ramp.elements.new(0.96)
    e3.color = (0.260, 0.480, 0.625, 1.0)      # Frosted thin ice ridge edge
    L(m_ice_fac.outputs["Value"], ramp_ice.inputs["Fac"])

    # Natural wind-blown snow & rime dusting on flatter upward-facing ice ledges & shelves
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    L(geo.outputs["Normal"], sep_n.inputs["Vector"])

    noise_snow_edge = nt.nodes.new("ShaderNodeTexNoise")
    noise_snow_edge.inputs["Scale"].default_value = 0.68
    noise_snow_edge.inputs["Detail"].default_value = 10.0
    noise_snow_edge.inputs["Roughness"].default_value = 0.68
    L(tex_coord.outputs["Object"], noise_snow_edge.inputs["Vector"])

    m_top = nt.nodes.new("ShaderNodeMath")
    m_top.operation = "MULTIPLY_ADD"
    m_top.inputs[1].default_value = 0.40
    m_top.inputs[2].default_value = -0.18
    L(noise_snow_edge.outputs["Fac"], m_top.inputs[0])

    m_top2 = nt.nodes.new("ShaderNodeMath")
    m_top2.operation = "ADD"
    L(sep_n.outputs["Z"], m_top2.inputs[0])
    L(m_top.outputs["Value"], m_top2.inputs[1])

    ramp_rime = nt.nodes.new("ShaderNodeValToRGB")
    ramp_rime.color_ramp.elements[0].position = 0.60
    ramp_rime.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp_rime.color_ramp.elements[1].position = 0.82
    ramp_rime.color_ramp.elements[1].color = (0.92, 0.92, 0.92, 1.0)
    L(m_top2.outputs["Value"], ramp_rime.inputs["Fac"])

    mix_final_col = nt.nodes.new("ShaderNodeMix")
    mix_final_col.data_type = "RGBA"
    mix_final_col.inputs["B"].default_value = (0.74, 0.82, 0.89, 1.0)
    L(ramp_rime.outputs["Color"], mix_final_col.inputs["Factor"])
    L(ramp_ice.outputs["Color"], mix_final_col.inputs["A"])
    L(mix_final_col.outputs["Result"], bsdf.inputs["Base Color"])

    # --- Roughness: glassy cleaved ice facets (0.06-0.22) -> wind-etched satin ice (0.28) -> snowy shelves (0.78) ---
    ramp_r_ice = nt.nodes.new("ShaderNodeValToRGB")
    ramp_r_ice.color_ramp.elements[0].position = 0.14
    ramp_r_ice.color_ramp.elements[0].color = (0.060, 0.060, 0.060, 1.0)
    ramp_r_ice.color_ramp.elements[1].position = 0.86
    ramp_r_ice.color_ramp.elements[1].color = (0.265, 0.265, 0.265, 1.0)
    L(noise_micro.outputs["Fac"], ramp_r_ice.inputs["Fac"])

    mix_r_final = nt.nodes.new("ShaderNodeMix")
    mix_r_final.data_type = "FLOAT"
    mix_r_final.inputs["B"].default_value = 0.78
    L(ramp_rime.outputs["Color"], mix_r_final.inputs["Factor"])
    L(ramp_r_ice.outputs["Color"], mix_r_final.inputs["A"])
    L(mix_r_final.outputs["Result"], bsdf.inputs["Roughness"])

    bsdf.inputs["Metallic"].default_value = 0.0

    # --- Tangent Normal Bump: smooth ablation scoops + organic flow flutes + fine micro-etching ---
    bump_scallop = nt.nodes.new("ShaderNodeBump")
    bump_scallop.inputs["Strength"].default_value = 0.28
    bump_scallop.inputs["Distance"].default_value = 0.08
    L(noise_scallop.outputs["Distance"], bump_scallop.inputs["Height"])

    bump_band = nt.nodes.new("ShaderNodeBump")
    bump_band.inputs["Strength"].default_value = 0.26
    bump_band.inputs["Distance"].default_value = 0.045
    L(m_layer_mix.outputs["Value"], bump_band.inputs["Height"])
    L(bump_scallop.outputs["Normal"], bump_band.inputs["Normal"])

    bump_flute = nt.nodes.new("ShaderNodeBump")
    bump_flute.inputs["Strength"].default_value = 0.26
    bump_flute.inputs["Distance"].default_value = 0.035
    L(noise_flute.outputs["Fac"], bump_flute.inputs["Height"])
    L(bump_band.outputs["Normal"], bump_flute.inputs["Normal"])

    bump_micro = nt.nodes.new("ShaderNodeBump")
    bump_micro.inputs["Strength"].default_value = 0.14
    bump_micro.inputs["Distance"].default_value = 0.012
    L(noise_micro.outputs["Fac"], bump_micro.inputs["Height"])
    L(bump_flute.outputs["Normal"], bump_micro.inputs["Normal"])

    L(bump_micro.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_snow_cornice_source_material() -> bpy.types.Material:
    """V3 Photorealistic Wind-Packed Alpine Snow & Sastrugi Shader (Zero Grey-White Plastic Feel!):
    - Multi-scale 3D/Triplanar asymmetric sastrugi wind-crust ribs + crisp high-frequency snow crystal grain normal
    - Deep glacial-blue sastrugi shadow hollows & heavy contact AO + subtle wind-blown rock-scree grit at rock seams
    - Strong roughness breakup: glazed wind-hardened sastrugi crusts (0.32-0.46) vs granular powder troughs (0.76-0.92)
    """
    mat = _new_material("M_WindPackedSnow_Src")
    nt = mat.node_tree
    L = nt.links.new

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    L(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    geo = nt.nodes.new("ShaderNodeNewGeometry")

    # Strong inter-object contact AO at cliff/scree/ice seams!
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 14
    ao.inputs["Distance"].default_value = 3.6

    # Organic wind-streamline coordinates for asymmetric sastrugi micro-ribs
    map_wind = nt.nodes.new("ShaderNodeMapping")
    map_wind.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(-20.0))
    map_wind.inputs["Scale"].default_value = (0.68, 0.16, 0.38)
    L(tex_coord.outputs["Object"], map_wind.inputs["Vector"])

    wave_sast = nt.nodes.new("ShaderNodeTexWave")
    wave_sast.wave_type = "BANDS"
    wave_sast.bands_direction = "X"
    wave_sast.wave_profile = "SAW"
    wave_sast.inputs["Scale"].default_value = 2.15
    wave_sast.inputs["Distortion"].default_value = 8.5
    wave_sast.inputs["Detail"].default_value = 9.0
    wave_sast.inputs["Detail Scale"].default_value = 2.4
    wave_sast.inputs["Detail Roughness"].default_value = 0.62
    L(map_wind.outputs["Vector"], wave_sast.inputs["Vector"])

    # Medium wind-scoured snow crust patches
    noise_drift = nt.nodes.new("ShaderNodeTexNoise")
    noise_drift.noise_type = "FBM"
    noise_drift.inputs["Scale"].default_value = 0.58
    noise_drift.inputs["Detail"].default_value = 9.0
    noise_drift.inputs["Roughness"].default_value = 0.62
    L(map_wind.outputs["Vector"], noise_drift.inputs["Vector"])

    # High-frequency wind-blown firn / snow crystal granular micro-texture (kills plastic smoothness up close!)
    noise_crystal_md = nt.nodes.new("ShaderNodeTexNoise")
    noise_crystal_md.inputs["Scale"].default_value = 11.5
    noise_crystal_md.inputs["Detail"].default_value = 10.0
    noise_crystal_md.inputs["Roughness"].default_value = 0.74
    L(tex_coord.outputs["Object"], noise_crystal_md.inputs["Vector"])

    vor_sparkle = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_sparkle.feature = "F1"
    vor_sparkle.inputs["Scale"].default_value = 28.0
    L(tex_coord.outputs["Object"], vor_sparkle.inputs["Vector"])

    # Combine AO + sastrugi rib highlights for cool-shadow / bright-crest alpine snow depth
    m_col = nt.nodes.new("ShaderNodeMath")
    m_col.operation = "MULTIPLY_ADD"
    m_col.inputs[1].default_value = 0.68
    L(ao.outputs["AO"], m_col.inputs[0])
    m_w = nt.nodes.new("ShaderNodeMath")
    m_w.operation = "MULTIPLY"
    m_w.inputs[1].default_value = 0.32
    L(wave_sast.outputs["Fac"], m_w.inputs[0])
    L(m_w.outputs["Value"], m_col.inputs[2])

    ramp_snow = nt.nodes.new("ShaderNodeValToRGB")
    el = ramp_snow.color_ramp.elements
    el[0].position = 0.16
    el[0].color = (0.36, 0.53, 0.72, 1.0)   # Deep alpine glacial-blue shadow hollow & under-cornice cavity
    el[1].position = 0.54
    el[1].color = (0.71, 0.79, 0.87, 1.0)   # Crisp cold alpine snow midtone
    e2 = ramp_snow.color_ramp.elements.new(0.90)
    e2.color = (0.85, 0.88, 0.91, 1.0)      # Bright wind-packed snow ridge crest (safe dielectric <= 0.91)
    L(m_col.outputs["Value"], ramp_snow.inputs["Fac"])

    # Natural scree/rock-dust weathered blend right inside deep rock-snow seam cavities (AO < 0.42)
    noise_grit = nt.nodes.new("ShaderNodeTexNoise")
    noise_grit.inputs["Scale"].default_value = 2.8
    noise_grit.inputs["Detail"].default_value = 10.0
    noise_grit.inputs["Roughness"].default_value = 0.75
    L(tex_coord.outputs["Object"], noise_grit.inputs["Vector"])

    m_seam = nt.nodes.new("ShaderNodeMath")
    m_seam.operation = "MULTIPLY_ADD"
    m_seam.inputs[1].default_value = 0.25
    m_seam.inputs[2].default_value = -0.10
    L(noise_grit.outputs["Fac"], m_seam.inputs[0])

    m_seam2 = nt.nodes.new("ShaderNodeMath")
    m_seam2.operation = "ADD"
    L(ao.outputs["AO"], m_seam2.inputs[0])
    L(m_seam.outputs["Value"], m_seam2.inputs[1])

    ramp_seam_grit = nt.nodes.new("ShaderNodeValToRGB")
    ramp_seam_grit.color_ramp.elements[0].position = 0.18
    ramp_seam_grit.color_ramp.elements[0].color = (0.48, 0.48, 0.48, 1.0)
    ramp_seam_grit.color_ramp.elements[1].position = 0.48
    ramp_seam_grit.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    L(m_seam2.outputs["Value"], ramp_seam_grit.inputs["Fac"])

    mix_seam_col = nt.nodes.new("ShaderNodeMix")
    mix_seam_col.data_type = "RGBA"
    mix_seam_col.inputs["B"].default_value = (0.14, 0.17, 0.22, 1.0)  # Weathered dark slate grit in snow-rock crevices
    L(ramp_seam_grit.outputs["Color"], mix_seam_col.inputs["Factor"])
    L(ramp_snow.outputs["Color"], mix_seam_col.inputs["A"])
    L(mix_seam_col.outputs["Result"], bsdf.inputs["Base Color"])

    # --- Roughness breakup: wind-glazed icy sastrugi crusts (0.32) vs soft powdery troughs (0.88) ---
    m_r_mix = nt.nodes.new("ShaderNodeMath")
    m_r_mix.operation = "MULTIPLY_ADD"
    m_r_mix.inputs[1].default_value = 0.65
    L(wave_sast.outputs["Fac"], m_r_mix.inputs[0])
    m_r2 = nt.nodes.new("ShaderNodeMath")
    m_r2.operation = "MULTIPLY"
    m_r2.inputs[1].default_value = 0.35
    L(noise_crystal_md.outputs["Fac"], m_r2.inputs[0])
    L(m_r2.outputs["Value"], m_r_mix.inputs[2])

    ramp_r = nt.nodes.new("ShaderNodeValToRGB")
    ramp_r.color_ramp.elements[0].position = 0.16
    ramp_r.color_ramp.elements[0].color = (0.88, 0.88, 0.88, 1.0)
    ramp_r.color_ramp.elements[1].position = 0.84
    ramp_r.color_ramp.elements[1].color = (0.32, 0.32, 0.32, 1.0)
    L(m_r_mix.outputs["Value"], ramp_r.inputs["Fac"])
    L(ramp_r.outputs["Color"], bsdf.inputs["Roughness"])

    bsdf.inputs["Metallic"].default_value = 0.0

    # --- Multi-Scale Snow & Crystal Grain Bump -> Baked into 2048 Tangent Normal ---
    bump_sast = nt.nodes.new("ShaderNodeBump")
    bump_sast.inputs["Strength"].default_value = 0.68
    bump_sast.inputs["Distance"].default_value = 0.16
    L(wave_sast.outputs["Fac"], bump_sast.inputs["Height"])

    bump_drift = nt.nodes.new("ShaderNodeBump")
    bump_drift.inputs["Strength"].default_value = 0.42
    bump_drift.inputs["Distance"].default_value = 0.08
    L(noise_drift.outputs["Fac"], bump_drift.inputs["Height"])
    L(bump_sast.outputs["Normal"], bump_drift.inputs["Normal"])

    bump_grain = nt.nodes.new("ShaderNodeBump")
    bump_grain.inputs["Strength"].default_value = 0.36
    bump_grain.inputs["Distance"].default_value = 0.025
    L(noise_crystal_md.outputs["Fac"], bump_grain.inputs["Height"])
    L(bump_drift.outputs["Normal"], bump_grain.inputs["Normal"])

    bump_sparkle = nt.nodes.new("ShaderNodeBump")
    bump_sparkle.inputs["Strength"].default_value = 0.20
    bump_sparkle.inputs["Distance"].default_value = 0.010
    L(vor_sparkle.outputs["Distance"], bump_sparkle.inputs["Height"])
    L(bump_grain.outputs["Normal"], bump_sparkle.inputs["Normal"])

    L(bump_sparkle.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


# ---------------------------------------------------------------------------
# Cycles Metal/GPU 2048x2048 Texture Baking + ORM Packing + Clean glTF PBR
# ---------------------------------------------------------------------------

def configure_cycles_gpu(scene: bpy.types.Scene) -> str:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
            try:
                prefs.compute_device_type = backend
            except TypeError:
                continue
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type != "CPU"]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type != "CPU"
                scene.cycles.device = "GPU"
                return backend
    except Exception:
        pass
    return "CPU"


def _emit_override(mat: bpy.types.Material, input_name: str):
    nt = mat.node_tree
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    prev_link = out.inputs["Surface"].links[0].from_socket if out.inputs["Surface"].is_linked else None

    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    sock = bsdf.inputs[input_name]
    if sock.is_linked:
        nt.links.new(sock.links[0].from_socket, em.inputs["Color"])
    else:
        val = sock.default_value
        em.inputs["Color"].default_value = tuple(val) if hasattr(val, "__len__") else (val, val, val, 1.0)
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    def restore():
        nt.nodes.remove(em)
        if prev_link is not None:
            nt.links.new(prev_link, out.inputs["Surface"])

    return restore


def _attach_bake_target(mat: bpy.types.Material, img: bpy.types.Image):
    nt = mat.node_tree
    node = nt.nodes.new("ShaderNodeTexImage")
    node.image = img
    node.label = "__BAKE_TARGET__"
    for n in nt.nodes:
        n.select = False
    node.select = True
    nt.nodes.active = node
    return node


def _gltf_output_group() -> bpy.types.NodeTree:
    name = "glTF Material Output"
    g = bpy.data.node_groups.get(name)
    if g is None:
        g = bpy.data.node_groups.new(name, "ShaderNodeTree")
        g.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
        g.nodes.new("NodeGroupOutput")
        g.nodes.new("NodeGroupInput").location = (-200, 0)
    return g


def bake_object_pbr_maps(
    ob: bpy.types.Object,
    src_mat: bpy.types.Material,
    final_mat_name: str,
    tex_prefix: str,
    tex_dir: Path,
    res: int = 2048,
    ao_samples: int = 48,
    normal_samples: int = 16,
    ice_extras: bool = False,
    ao_gamma: float = 1.35,
) -> dict:
    scene = bpy.context.scene
    bake = scene.render.bake
    bake.target = "IMAGE_TEXTURES"
    bake.use_selected_to_active = False
    bake.use_clear = True
    bake.margin = 12
    bake.margin_type = "EXTEND"
    bake.normal_space = "TANGENT"
    bake.normal_r, bake.normal_g, bake.normal_b = "POS_X", "POS_Y", "POS_Z"
    scene.cycles.use_denoising = False

    ob.data.materials.clear()
    ob.data.materials.append(src_mat)

    for o in scene.objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob

    tex_dir.mkdir(parents=True, exist_ok=True)
    baked_imgs = {}

    def _run_pass(suffix: str, bake_type: str, samples: int, is_data: bool, emit_input: str | None = None):
        t0 = time.time()
        img_name = f"T_{tex_prefix}_{suffix}"
        img = bpy.data.images.new(img_name, res, res, alpha=False, is_data=is_data)
        img.colorspace_settings.name = "Non-Color" if is_data else "sRGB"
        if suffix == "N":
            img.generated_color = (0.5, 0.5, 1.0, 1.0)

        target_node = _attach_bake_target(src_mat, img)
        restore = _emit_override(src_mat, emit_input) if emit_input else None
        scene.cycles.samples = samples
        try:
            r = bpy.ops.object.bake(type=bake_type)
            if r != {"FINISHED"}:
                raise RuntimeError(f"Cycles bake failed for {ob.name}:{suffix}")
        finally:
            if restore:
                restore()
            src_mat.node_tree.nodes.remove(target_node)

        path = tex_dir / f"{img_name}.png"
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        img.save()
        baked_imgs[suffix] = (img, path)
        print(f"[bake] {ob.name} {suffix} ({res}x{res}, {samples} spp) -> {path.name} in {time.time() - t0:.1f}s")

    # Note: BaseColor uses ShaderNodeAmbientOcclusion inside the procedural graph, so 8 samples gives smooth cavity shading!
    _run_pass("BC", "EMIT", samples=8, is_data=False, emit_input="Base Color")
    _run_pass("R", "EMIT", samples=8, is_data=True, emit_input="Roughness")
    _run_pass("N", "NORMAL", samples=normal_samples, is_data=True)
    _run_pass("AO", "AO", samples=ao_samples, is_data=True)

    # Pack ORM (R=AO with enhanced cavity depth curve, G=Roughness, B=Metallic=0.0)
    ao_px = np.empty(res * res * 4, dtype=np.float32)
    r_px = np.empty(res * res * 4, dtype=np.float32)
    baked_imgs["AO"][0].pixels.foreach_get(ao_px)
    baked_imgs["R"][0].pixels.foreach_get(r_px)
    ao_c = np.clip(np.power(np.clip(ao_px.reshape(-1, 4)[:, 0], 0.0, 1.0), ao_gamma), 0.04, 1.0)
    r_c = np.clip(r_px.reshape(-1, 4)[:, 0], 0.05, 1.0)
    m_c = np.zeros(res * res, dtype=np.float32)
    a_c = np.ones(res * res, dtype=np.float32)
    orm_px = np.stack([ao_c, r_c, m_c, a_c], axis=-1).ravel()

    orm_name = f"T_{tex_prefix}_ORM"
    img_orm = bpy.data.images.new(orm_name, res, res, alpha=False, is_data=True)
    img_orm.colorspace_settings.name = "Non-Color"
    img_orm.pixels.foreach_set(orm_px)
    orm_path = tex_dir / f"{orm_name}.png"
    img_orm.filepath_raw = str(orm_path)
    img_orm.file_format = "PNG"
    img_orm.save()

    bpy.data.images.remove(baked_imgs["AO"][0])
    bpy.data.images.remove(baked_imgs["R"][0])

    img_bc = baked_imgs["BC"][0]
    img_n = baked_imgs["N"][0]

    for im, cs in ((img_bc, "sRGB"), (img_orm, "Non-Color"), (img_n, "Non-Color")):
        im.colorspace_settings.name = cs
        im.pack()

    # Wire clean glTF-ready PBR material
    final_mat = _new_material(final_mat_name)
    nt = final_mat.node_tree
    L = nt.links.new

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (450, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    L(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if ice_extras:
        bsdf.inputs["IOR"].default_value = 1.31
        bsdf.inputs["Specular IOR Level"].default_value = 0.58
        bsdf.inputs["Coat Weight"].default_value = 0.35
        bsdf.inputs["Coat Roughness"].default_value = 0.05
        bsdf.inputs["Coat IOR"].default_value = 1.31
    else:
        bsdf.inputs["IOR"].default_value = 1.5
        bsdf.inputs["Specular IOR Level"].default_value = 0.45

    uv_node = nt.nodes.new("ShaderNodeTexCoord")
    uv_node.location = (-900, 0)

    n_bc = nt.nodes.new("ShaderNodeTexImage")
    n_bc.image = img_bc
    n_bc.label = "BaseColor"
    n_bc.location = (-550, 320)
    L(uv_node.outputs["UV"], n_bc.inputs["Vector"])
    L(n_bc.outputs["Color"], bsdf.inputs["Base Color"])

    n_orm = nt.nodes.new("ShaderNodeTexImage")
    n_orm.image = img_orm
    n_orm.label = "ORM"
    n_orm.location = (-550, 20)
    L(uv_node.outputs["UV"], n_orm.inputs["Vector"])

    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-220, 20)
    L(n_orm.outputs["Color"], sep.inputs["Color"])
    L(sep.outputs["Green"], bsdf.inputs["Roughness"])
    L(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    gltf_out = nt.nodes.new("ShaderNodeGroup")
    gltf_out.node_tree = _gltf_output_group()
    gltf_out.location = (450, -240)
    L(sep.outputs["Red"], gltf_out.inputs["Occlusion"])

    n_norm = nt.nodes.new("ShaderNodeTexImage")
    n_norm.image = img_n
    n_norm.label = "Normal"
    n_norm.location = (-550, -280)
    L(uv_node.outputs["UV"], n_norm.inputs["Vector"])

    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.space = "TANGENT"
    nm.inputs["Strength"].default_value = 1.0
    nm.location = (-220, -280)
    L(n_norm.outputs["Color"], nm.inputs["Color"])
    L(nm.outputs["Normal"], bsdf.inputs["Normal"])

    ob.data.materials.clear()
    ob.data.materials.append(final_mat)
    bpy.data.materials.remove(src_mat)

    return {
        "material": final_mat_name,
        "basecolor": img_bc.name,
        "orm": img_orm.name,
        "normal": img_n.name,
        "resolution": res,
        "ao_mean": round(float(ao_c.mean()), 4),
        "ao_p10": round(float(np.percentile(ao_c, 10)), 4),
        "roughness_mean": round(float(r_c.mean()), 4),
        "roughness_min": round(float(r_c.min()), 4),
        "roughness_max": round(float(r_c.max()), 4),
    }


# ---------------------------------------------------------------------------
# Simulated Web Opening Close-Up (8-15m Eye-Level) + Panoramic Cycles QA Renders
# ---------------------------------------------------------------------------

def render_qa_shots(qa_dir: Path, poi_pass: bpy.types.Object, poi_ice: bpy.types.Object) -> list[str]:
    """Render 5 Cycles QA shots including EXACT Mark 50/53 web opening close-up eye-level cameras (8-15m!)."""
    scene = bpy.context.scene
    qa_dir.mkdir(parents=True, exist_ok=True)

    world = bpy.data.worlds.new("__QA_AlpineWorld__")
    scene.world = world
    wnt = world.node_tree
    wnt.nodes.clear()
    w_out = wnt.nodes.new("ShaderNodeOutputWorld")
    bg = wnt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.16
    sky = wnt.nodes.new("ShaderNodeTexSky")
    try:
        sky.sky_type = "MULTIPLE_SCATTERING"
    except TypeError:
        sky.sky_type = "NISHITA"
    sky.sun_disc = True
    sky.sun_elevation = math.radians(19.0)
    sky.sun_rotation = math.radians(-152.0)  # SSW grazing sun sculpting BOTH East ice-rock & West cliff & sastrugi!
    sky.altitude = 4500.0
    sky.air_density = 0.75
    if hasattr(sky, "aerosol_density"):
        sky.aerosol_density = 0.45
    elif hasattr(sky, "dust_density"):
        sky.dust_density = 0.45
    sky.ozone_density = 1.7
    if hasattr(sky, "ground_albedo"):
        sky.ground_albedo = 0.25
    wnt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    wnt.links.new(bg.outputs["Background"], w_out.inputs["Surface"])

    cam_data = bpy.data.cameras.new("__QA_Cam__")
    cam_data.clip_start = 0.2
    cam_data.clip_end = 500.0
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0
    cam_obj = bpy.data.objects.new("__QA_Cam__", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        pass
    scene.view_settings.exposure = -0.65

    scene.render.engine = "CYCLES"
    scene.cycles.samples = 64
    scene.cycles.use_denoising = True
    scene.render.image_settings.file_format = "PNG"

    def _aim_fov(cam: bpy.types.Object, loc: tuple[float, float, float], target: tuple[float, float, float], vfov_deg: float):
        cam.location = Vector(loc)
        direction = Vector(target) - Vector(loc)
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        cam.data.lens_unit = "FOV"
        cam.data.angle = math.radians(vfov_deg)

    wp = poi_pass.location
    bi = poi_ice.location

    # Convert Three.js route.js coordinates (X, Y_up, Z) -> Blender Z-up (X, -Z, Y_up):
    # Mark 50: Three (-1.4, 5.4, 31) -> Blender (-1.4, -31.0, 5.4), aim Three (8.5, 8.5, 19) -> Blender (8.5, -19.0, 8.5), vfov=52
    # Mark 53: Three (0.2, 6.6, 21) -> Blender (0.2, -21.0, 6.6), aim Three (6.5, 9.5, 7) -> Blender (6.5, -7.0, 9.5), vfov=50
    shots = [
        # 1. EXACT Web Mark 50 Opening Eye-Level Shot (~12-15m from East rock-ice wall + foreground sastrugi snow)
        (
            "cloudpass_qa_01_web_opening_eyelevel.png",
            (-1.4, -31.0, 5.4),
            (8.5, -19.0, 8.5),
            52.0,
            1440,
            810,
        ),
        # 2. EXACT Web Mark 53 Mid-Pass Eye-Level Shot (~10-14m brushing past fractured cliff & blue-ice ridges)
        (
            "cloudpass_qa_02_web_pass_closeup.png",
            (0.2, -21.0, 6.6),
            (6.5, -7.0, 9.5),
            50.0,
            1440,
            810,
        ),
        # 3. 10m Close-up directly facing 90° vertical West cliff wall & scree-snow seam (checks ZERO UV stretching!)
        (
            "cloudpass_qa_03_cliff_vertical_closeup.png",
            (-1.2, -9.5, 9.2),
            (wp.x - 1.5, -5.5, 14.2),
            44.0,
            1280,
            720,
        ),
        # 4. 10m Close-up directly facing jagged fault-hugging blue-ice glacier wall & rock seam
        (
            "cloudpass_qa_04_blueice_closeup.png",
            (1.6, -18.2, 11.4),
            (bi.x + 1.2, bi.y + 0.8, bi.z + 1.6),
            44.0,
            1280,
            720,
        ),
        # 5. Elevated 3/4 panoramic overview checking 90x70x38m envelope, clean cornices & mountain realism
        (
            "cloudpass_qa_05_overview.png",
            (24.0, -58.0, 48.0),
            (-1.0, 2.0, 14.0),
            42.0,
            1280,
            720,
        ),
    ]

    rendered = []
    for fname, loc, tgt, vfov, rx, ry in shots:
        t0 = time.time()
        _aim_fov(cam_obj, loc, tgt, vfov)
        scene.render.resolution_x = rx
        scene.render.resolution_y = ry
        out_path = qa_dir / fname
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        rendered.append(str(out_path))
        print(f"[qa-render] {fname} ({rx}x{ry}) in {time.time() - t0:.1f}s")

    scene.camera = None
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data)
    scene.world = None
    bpy.data.worlds.remove(world)

    return rendered


# ---------------------------------------------------------------------------
# Topology Inspection, GLB Round-Trip Validation & Atomic Publish
# ---------------------------------------------------------------------------

def inspect_mesh_topology(ob: bpy.types.Object) -> dict:
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.verts.ensure_lookup_table()
    ecount = Counter(len(e.link_faces) for e in bm.edges)
    nonmanifold = sum(c for k, c in ecount.items() if k > 2)
    boundary = ecount.get(1, 0)
    wire = ecount.get(0, 0)
    degen = sum(1 for f in bm.faces if f.calc_area() < 1e-10)
    ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
    tris = sum(len(f.verts) - 2 for f in bm.faces)
    directed = Counter((l.vert.index, l.link_loop_next.vert.index) for f in bm.faces for l in f.loops)
    inconsistent_normals = sum(1 for c in directed.values() if c > 1)
    bm.free()
    return {
        "verts": len(ob.data.vertices),
        "faces": len(ob.data.polygons),
        "tris": tris,
        "nonmanifold_edges": nonmanifold,
        "boundary_edges": boundary,
        "wire_edges": wire,
        "degenerate_faces": degen,
        "ngons": ngons,
        "inconsistent_normals": inconsistent_normals,
        "uv_layers": len(ob.data.uv_layers),
        "scale": [round(s, 5) for s in ob.scale],
        "dimensions": [round(d, 3) for d in ob.dimensions],
    }


def export_and_verify_roundtrip(
    tmp_glb: Path,
    final_glb: Path,
    image_format: str = "WEBP",
    image_quality: int = 92,
    publish: bool = False,
) -> dict:
    tmp_glb.parent.mkdir(parents=True, exist_ok=True)
    final_glb.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.export_scene.gltf(
        filepath=str(tmp_glb),
        export_format="GLB",
        export_yup=True,
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_tangents=True,
        export_materials="EXPORT",
        export_image_format=image_format,
        export_image_quality=image_quality,
        export_extras=True,
        export_animations=False,
        export_cameras=False,
        export_lights=False,
    )
    assert tmp_glb.exists() and tmp_glb.stat().st_size > 100_000, f"Exported GLB missing or too small: {tmp_glb}"
    size_bytes = tmp_glb.stat().st_size

    # Round-trip verification in a completely clean factory scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(tmp_glb))
    bpy.context.view_layer.update()

    expected_meshes = {"SM_WindPassCliff", "SM_BlueIceSerac", "SM_SnowCornice"}
    expected_pois = {"POI_WindPass", "POI_BlueIce"}
    expected_mats = {"M_AlpineCliff", "M_GlacierBlueIce", "M_WindPackedSnow"}

    found_meshes = {o.name: o for o in bpy.context.scene.objects if o.type == "MESH"}
    found_empties = {o.name: o for o in bpy.context.scene.objects if o.type == "EMPTY"}
    found_mats = {m.name for m in bpy.data.materials}

    assert not (expected_meshes - set(found_meshes.keys())), f"Missing meshes: {expected_meshes - set(found_meshes.keys())}"
    assert not (expected_pois - set(found_empties.keys())), f"Missing POIs: {expected_pois - set(found_empties.keys())}"
    assert not (expected_mats - found_mats), f"Missing materials: {expected_mats - found_mats}"

    mesh_reports = {}
    all_pts = []
    for name, ob in sorted(found_meshes.items()):
        topo = inspect_mesh_topology(ob)
        mesh_reports[name] = topo
        assert topo["nonmanifold_edges"] == 0, f"{name} has {topo['nonmanifold_edges']} non-manifold edges!"
        assert topo["inconsistent_normals"] == 0, f"{name} has inconsistent normals!"
        assert topo["uv_layers"] >= 1, f"{name} lost UVs on round-trip!"
        assert all(abs(s - 1.0) < 1e-4 for s in ob.scale), f"{name} scale not (1,1,1): {tuple(ob.scale)}"
        for v in ob.data.vertices:
            all_pts.append(ob.matrix_world @ v.co)

    embedded_images = []
    for im in bpy.data.images:
        if im.name == "Render Result":
            continue
        w, h = im.size[0], im.size[1]
        assert w >= 2048 and h >= 2048, f"Embedded image {im.name} unexpected size {w}x{h}"
        embedded_images.append({
            "name": im.name,
            "size": [w, h],
            "packed": bool(im.packed_file),
            "colorspace": im.colorspace_settings.name,
        })
    assert len(embedded_images) >= 9, f"Expected >= 9 embedded 2K textures, got {len(embedded_images)}"

    xs = [p.x for p in all_pts]
    ys = [p.y for p in all_pts]
    zs = [p.z for p in all_pts]
    rt_min_z = min(zs)
    assert abs(rt_min_z) < 0.05, f"Roundtrip bottom not grounded at Z=0 (got {rt_min_z})"

    poi_positions_blender = {
        name: [round(c, 3) for c in ob.matrix_world.translation]
        for name, ob in sorted(found_empties.items())
    }
    poi_positions_yup = {
        name: [round(p[0], 3), round(p[2], 3), round(-p[1], 3)]
        for name, p in poi_positions_blender.items()
    }

    published = False
    if publish:
        os.replace(str(tmp_glb), str(final_glb))
        published = True

    return {
        "tmp_glb": str(tmp_glb),
        "published_glb": str(final_glb) if published else None,
        "published": published,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "image_format": image_format,
        "meshes": mesh_reports,
        "embedded_images_count": len(embedded_images),
        "embedded_images": embedded_images,
        "roundtrip_dimensions_blender_xyz": [
            round(max(xs) - min(xs), 3),
            round(max(ys) - min(ys), 3),
            round(max(zs) - min(zs), 3),
        ],
        "roundtrip_min_z": round(rt_min_z, 4),
        "poi_blender_xyz": poi_positions_blender,
        "poi_gltf_yup_xyz": poi_positions_yup,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Build & bake Cloudpass alpine ice-rock GLB (V3)")
    parser.add_argument("--out-blend", default=str(DEFAULT_BLEND))
    parser.add_argument("--tmp-glb", default=str(DEFAULT_TMP_GLB))
    parser.add_argument("--out-glb", default=str(DEFAULT_OUT_GLB))
    parser.add_argument("--qa-dir", default=str(DEFAULT_QA_DIR))
    parser.add_argument("--res", type=int, default=2048)
    parser.add_argument("--ao-samples", type=int, default=48)
    parser.add_argument("--image-format", default="WEBP", choices=["WEBP", "AUTO"])
    parser.add_argument("--skip-qa-render", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args(argv)

    t_start = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    bpy.context.preferences.filepaths.save_version = 0

    backend = configure_cycles_gpu(scene)
    print(f"[init] Blender {bpy.app.version_string.strip()} | Cycles backend: {backend}")

    # 1. Build 3 core geological meshes (watertight, triangulated, 0 non-manifold)
    t0 = time.time()
    cliff_obj = build_windpass_cliff()
    ice_obj = build_blue_ice_seracs()
    snow_obj = build_snow_cornice()
    mesh_objs = [cliff_obj, ice_obj, snow_obj]
    print(f"[model] Built 3 meshes in {time.time() - t0:.1f}s")

    # 2. Ground at Z=0, center XY, calibrate height ~38m, identity transforms (1,1,1)
    bounds_info = ground_and_normalize_assembly(mesh_objs, target_height=38.0)
    poi_pass, poi_ice = create_poi_anchors(bounds_info)
    print(f"[bounds] {bounds_info}")

    # 3. Distortion-free equal-texel-density visibility-weighted UV unwrap (ZERO vertical wall stretching!)
    uv_report = {}

    def _cliff_hidden(f):
        c = f.calc_center_median()
        return (f.normal.z < -0.75 and c.z < 0.8) or abs(c.x) > 44.85 or abs(c.y) > 34.85

    def _cliff_far(f):
        c = f.calc_center_median()
        # Allocate 84% hero 2K atlas strictly to exposed inner canyon cliff walls (push outer backs & snow-buried floor to far band!)
        if abs(c.x) > 28.5:
            return True
        # Buried central corridor floor underneath SM_SnowCornice never needs hero pixels
        cx_loc = float(corridor_center_x(c.y))
        fz_loc = float(corridor_floor_z(c.y))
        return abs(c.x - cx_loc) < 6.4 and c.z < fz_loc + 1.2

    def _ice_hidden(f):
        c = f.calc_center_median()
        return f.normal.z < -0.82 and c.z < 1.2

    def _snow_hidden(f):
        c = f.calc_center_median()
        return (f.normal.z < -0.55 and c.z < 12.0) or abs(c.y) > 34.12

    for ob, hid_fn, far_fn, ang, marg in (
        (cliff_obj, _cliff_hidden, _cliff_far, 46.0, 0.0022),
        (ice_obj, _ice_hidden, None, 48.0, 0.0022),
        (snow_obj, _snow_hidden, None, 48.0, 0.0022),
    ):
        t_uv = time.time()
        uv_report[ob.name] = unwrap_equal_density_visibility_weighted(
            ob, hidden_fn=hid_fn, far_fn=far_fn, angle_limit_deg=ang, island_margin=marg
        )
        print(f"[uv] {ob.name}: {uv_report[ob.name]} ({time.time() - t_uv:.1f}s)")
        assert uv_report[ob.name]["uv_zero_area_faces"] == 0, f"{ob.name} has zero-area UV faces!"
        assert uv_report[ob.name]["uv_overlap_pct"] < 0.8, f"{ob.name} has UV overlap {uv_report[ob.name]['uv_overlap_pct']}%!"

    # 4. Cycles 2048x2048 PBR baking (Triplanar/3D BC + Tangent Normal + Inter-Object AO + Roughness -> ORM)
    tex_dir = Path(args.qa_dir) / "cloudpass_textures"
    src_cliff = _build_cliff_source_material()
    src_ice = _build_blue_ice_source_material()
    src_snow = _build_snow_cornice_source_material()

    bake_report = {
        "SM_WindPassCliff": bake_object_pbr_maps(
            cliff_obj, src_cliff, "M_AlpineCliff", "AlpineCliff", tex_dir,
            res=args.res, ao_samples=args.ao_samples, normal_samples=16, ice_extras=False, ao_gamma=1.35,
        ),
        "SM_BlueIceSerac": bake_object_pbr_maps(
            ice_obj, src_ice, "M_GlacierBlueIce", "GlacierBlueIce", tex_dir,
            res=args.res, ao_samples=args.ao_samples, normal_samples=16, ice_extras=True, ao_gamma=1.30,
        ),
        "SM_SnowCornice": bake_object_pbr_maps(
            snow_obj, src_snow, "M_WindPackedSnow", "WindPackedSnow", tex_dir,
            res=args.res, ao_samples=args.ao_samples, normal_samples=16, ice_extras=False, ao_gamma=1.40,
        ),
    }

    # 5. Save Blender source scene with all baked textures packed
    blend_path = Path(args.out_blend)
    blend_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), compress=True)
    print(f"[save] Saved {blend_path} ({blend_path.stat().st_size / (1024*1024):.2f} MB)")

    # 6. Render 5 simulated web opening close-up + panoramic Cycles QA shots
    qa_shots = []
    if not args.skip_qa_render:
        qa_shots = render_qa_shots(Path(args.qa_dir), poi_pass, poi_ice)

    # 7. Export to temp GLB, run strict round-trip validation, optionally publish atomically
    rt_report = export_and_verify_roundtrip(
        Path(args.tmp_glb),
        Path(args.out_glb),
        image_format=args.image_format,
        image_quality=92,
        publish=args.publish,
    )

    report = {
        "ok": True,
        "version": "V3",
        "elapsed_sec": round(time.time() - t_start, 1),
        "cycles_backend": backend,
        "blend_file": str(blend_path),
        "bounds_blender_zup": bounds_info,
        "uv": uv_report,
        "bake": bake_report,
        "qa_shots": qa_shots,
        "roundtrip_and_publish": rt_report,
    }
    print("@@JSON@@" + json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
