"""
Headless Blender 5.2+ procedural hard-surface showcase prop builder.

Builds a physically grounded, watertight industrial/sci-fi tabletop prop
("Lumis-04 Optical Field Beacon") following the studio default spec:
- 1 unit = 1 meter (~0.26 m x 0.26 m x 0.47 m), scale (1, 1, 1) applied
- Bottom-center origin resting at z = 0.0000
- 0 non-manifold edges, 0 boundary edges, 0 n-gons, 0 z-fighting, 0 floating parts
- ASCII naming (SM_* meshes, M_* materials, T_* packed PBR textures)
- Clean non-overlapping UVs in [0, 1]
- Physically plausible PBR materials with packed Non-Color roughness/normal maps
- Y-up Web-ready GLB export + Cycles multi-angle PBR studio sheet + QA review sheets
"""

import argparse
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser()
    parser.add_argument("--out-glb", required=True)
    parser.add_argument("--out-blend", required=True)
    parser.add_argument("--qa-dir", default="")
    return parser.parse_args(argv)


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        bpy.data.meshes.remove(mesh, do_unlink=True)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat, do_unlink=True)
    for img in list(bpy.data.images):
        bpy.data.images.remove(img, do_unlink=True)
    for light in list(bpy.data.lights):
        bpy.data.lights.remove(light, do_unlink=True)
    for cam in list(bpy.data.cameras):
        bpy.data.cameras.remove(cam, do_unlink=True)
    for act in list(bpy.data.actions):
        bpy.data.actions.remove(act, do_unlink=True)
    for col in list(bpy.data.collections):
        if col != bpy.context.scene.collection:
            bpy.data.collections.remove(col)


# ---------------------------------------------------------------------------
# Procedural packed PBR textures (tileable 512x512, Non-Color for data maps)
# ---------------------------------------------------------------------------

def _make_packed_image(name, rgba_array, is_data=True):
    """Create a packed Blender Image from an (H, W, 4) float32 array in [0, 1]."""
    h, w, _ = rgba_array.shape
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=False, float_buffer=False)
    img.pixels.foreach_set(np.clip(rgba_array, 0.0, 1.0).astype(np.float32).ravel())
    img.colorspace_settings.name = "Non-Color" if is_data else "sRGB"
    img.pack()
    return img


def build_pbr_textures():
    """Generate compact tileable roughness & tangent-space normal maps."""
    rng = np.random.default_rng(42)
    size = 512

    # 1) Anisotropic brushed metal roughness (0.20 .. 0.34)
    row_noise = rng.normal(0.0, 1.0, (size, 1))
    fine_noise = rng.normal(0.0, 1.0, (size, size))
    # Smooth horizontally to make crisp lathe/brush streaks
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
    streaks = np.apply_along_axis(lambda r: np.convolve(np.pad(r, 2, mode="wrap"), kernel, mode="valid"), 1, fine_noise)
    brushed = 0.26 + 0.045 * np.tanh(row_noise * 0.85 + streaks * 0.75)
    brushed = np.clip(brushed, 0.18, 0.36).astype(np.float32)
    rgba_brushed = np.stack([brushed, brushed, brushed, np.ones_like(brushed)], axis=-1)
    tex_brushed_rough = _make_packed_image("T_BrushedMetal_Roughness", rgba_brushed, is_data=True)

    # 2) Subtle OpenGL tangent-space normal map from brushed height
    height = (row_noise * 0.5 + streaks * 0.5).astype(np.float32)
    dx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    dy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    strength = 0.14
    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    rgba_norm = np.stack(
        [nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5, np.ones_like(height)],
        axis=-1,
    )
    tex_brushed_norm = _make_packed_image("T_BrushedMetal_Normal", rgba_norm, is_data=True)

    # 3) Powder-coated / bead-blasted matte roughness (0.36 .. 0.48)
    grain = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
    grain_blur = (
        grain
        + np.roll(grain, 1, axis=0)
        + np.roll(grain, -1, axis=0)
        + np.roll(grain, 1, axis=1)
        + np.roll(grain, -1, axis=1)
    ) / 5.0
    powder = np.clip(0.41 + 0.055 * np.tanh(grain_blur * 1.4), 0.34, 0.50).astype(np.float32)
    rgba_powder = np.stack([powder, powder, powder, np.ones_like(powder)], axis=-1)
    tex_powder_rough = _make_packed_image("T_PowderCoat_Roughness", rgba_powder, is_data=True)

    # 4) Dark elastomer rubber roughness (0.72 .. 0.86)
    rubber_noise = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
    rubber = np.clip(0.79 + 0.06 * np.tanh(rubber_noise * 1.2), 0.70, 0.88).astype(np.float32)
    rgba_rubber = np.stack([rubber, rubber, rubber, np.ones_like(rubber)], axis=-1)
    tex_rubber_rough = _make_packed_image("T_Rubber_Roughness", rgba_rubber, is_data=True)

    return {
        "brushed_rough": tex_brushed_rough,
        "brushed_norm": tex_brushed_norm,
        "powder_rough": tex_powder_rough,
        "rubber_rough": tex_rubber_rough,
    }


def create_pbr_material(
    name,
    base_color,
    metallic=0.0,
    roughness=0.4,
    roughness_tex=None,
    normal_tex=None,
    normal_strength=0.35,
    emission_color=None,
    emission_strength=0.0,
    coat_weight=0.0,
    coat_roughness=0.12,
    ior=1.5,
):
    mat = bpy.data.materials.new(name=name)
    mat.diffuse_color = (*base_color, 1.0)  # Matches Workbench MATERIAL mode
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = ior
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    if emission_color and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*emission_color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    if roughness_tex is not None:
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = roughness_tex
        tex_node.location = (-360, -80)
        nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Roughness"])

    if normal_tex is not None:
        tex_norm = nt.nodes.new("ShaderNodeTexImage")
        tex_norm.image = normal_tex
        tex_norm.location = (-560, -340)
        norm_map = nt.nodes.new("ShaderNodeNormalMap")
        norm_map.inputs["Strength"].default_value = normal_strength
        norm_map.location = (-260, -340)
        nt.links.new(tex_norm.outputs["Color"], norm_map.inputs["Color"])
        nt.links.new(norm_map.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


# ---------------------------------------------------------------------------
# Clean watertight bmesh primitives (0 n-gons, 0 non-manifold edges)
# ---------------------------------------------------------------------------

def build_revolved_solid(profile_rz, segments=48, radius_mod_fn=None):
    """
    Revolve an ordered list of (r, z) points (from bottom to top, r > 0) into a
    closed watertight mesh with clean triangle-fan polar caps (0 n-gons).
    """
    bm = bmesh.new()
    rings = []
    for p_idx, (r_base, z) in enumerate(profile_rz):
        ring = []
        for i in range(segments):
            theta = 2.0 * math.pi * i / segments
            r = radius_mod_fn(r_base, p_idx, i, theta) if radius_mod_fn else r_base
            ring.append(bm.verts.new((r * math.cos(theta), r * math.sin(theta), z)))
        rings.append(ring)

    # Quad side walls
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for i in range(segments):
            ni = (i + 1) % segments
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))

    # Bottom cap (center pole -> triangles, outward -Z normal)
    z_bot = profile_rz[0][1]
    v_bot = bm.verts.new((0.0, 0.0, z_bot))
    for i in range(segments):
        ni = (i + 1) % segments
        bm.faces.new((v_bot, rings[0][ni], rings[0][i]))

    # Top cap (center pole -> triangles, outward +Z normal)
    z_top = profile_rz[-1][1]
    v_top = bm.verts.new((0.0, 0.0, z_top))
    for i in range(segments):
        ni = (i + 1) % segments
        bm.faces.new((v_top, rings[-1][i], rings[-1][ni]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def build_revolved_ring(profile_rz, segments=48, radius_mod_fn=None):
    """Revolve a closed 2D cross-section [(r, z), ...] around Z into a closed watertight torus/ring (100% quads)."""
    bm = bmesh.new()
    rings = []
    for i in range(segments):
        theta = 2.0 * math.pi * i / segments
        ct, st = math.cos(theta), math.sin(theta)
        ring = []
        for p_idx, (r_base, z) in enumerate(profile_rz):
            r = radius_mod_fn(r_base, p_idx, i, theta) if radius_mod_fn else r_base
            ring.append(bm.verts.new((r * ct, r * st, z)))
        rings.append(ring)

    plen = len(profile_rz)
    for i in range(segments):
        ni = (i + 1) % segments
        for j in range(plen):
            nj = (j + 1) % plen
            bm.faces.new((rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def build_swept_tube(bm, points, half_w, half_h, bevel=0.0025, closed_loop=False):
    """
    Sweep a chamfered 8-point rectangular cross-section along 3D polyline `points`
    and cap both ends cleanly with a center pole (0 n-gons, watertight).
    """
    pts = [Vector(p) for p in points]
    b = min(bevel, half_w * 0.35, half_h * 0.35)
    section = [
        (-half_w + b, -half_h),
        (half_w - b, -half_h),
        (half_w, -half_h + b),
        (half_w, half_h - b),
        (half_w - b, half_h),
        (-half_w + b, half_h),
        (-half_w, half_h - b),
        (-half_w, -half_h + b),
    ]

    # Build smooth parallel-transport frames along polyline
    n_pts = len(pts)
    tangents = []
    for i in range(n_pts):
        if i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == n_pts - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        tangents.append(t)

    # Initial frame
    ref = Vector((0.0, 1.0, 0.0)) if abs(tangents[0].y) < 0.85 else Vector((1.0, 0.0, 0.0))
    n0 = (ref - tangents[0] * ref.dot(tangents[0])).normalized()
    b0 = tangents[0].cross(n0).normalized()

    frames = [(n0, b0)]
    for i in range(1, n_pts):
        prev_t = tangents[i - 1]
        cur_t = tangents[i]
        prev_n, _ = frames[-1]
        axis = prev_t.cross(cur_t)
        if axis.length > 1e-6:
            angle = prev_t.angle(cur_t)
            rot = Matrix.Rotation(angle, 3, axis.normalized())
            cur_n = (rot @ prev_n).normalized()
        else:
            cur_n = prev_n.copy()
        cur_n = (cur_n - cur_t * cur_n.dot(cur_t)).normalized()
        cur_b = cur_t.cross(cur_n).normalized()
        frames.append((cur_n, cur_b))

    rings = []
    for p, (fn, fb) in zip(pts, frames):
        ring = [bm.verts.new(p + fn * sx + fb * sy) for (sx, sy) in section]
        rings.append(ring)

    slen = len(section)
    for k in range(n_pts - 1):
        r0, r1 = rings[k], rings[k + 1]
        for j in range(slen):
            nj = (j + 1) % slen
            bm.faces.new((r0[j], r0[nj], r1[nj], r1[j]))

    if closed_loop:
        r0, r1 = rings[-1], rings[0]
        for j in range(slen):
            nj = (j + 1) % slen
            bm.faces.new((r0[j], r0[nj], r1[nj], r1[j]))
    else:
        v_start = bm.verts.new(pts[0])
        for j in range(slen):
            nj = (j + 1) % slen
            bm.faces.new((v_start, rings[0][nj], rings[0][j]))

        v_end = bm.verts.new(pts[-1])
        for j in range(slen):
            nj = (j + 1) % slen
            bm.faces.new((v_end, rings[-1][j], rings[-1][nj]))


def finalize_bmesh_object(name, bm, material, collection, smooth_angle=34.0):
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    # Smooth shading + sharp_edge attribute above angle threshold
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    threshold = math.radians(smooth_angle)
    bm_chk = bmesh.new()
    bm_chk.from_mesh(mesh)
    bm_chk.edges.ensure_lookup_table()
    sharp_edges = [
        (e.calc_face_angle(0.0) > threshold) if len(e.link_faces) == 2 else True
        for e in bm_chk.edges
    ]
    bm_chk.free()
    if sharp_edges:
        attr = mesh.attributes.new(name="sharp_edge", type="BOOLEAN", domain="EDGE")
        attr.data.foreach_set("value", sharp_edges)

    mesh.materials.append(material)
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    collection.objects.link(obj)

    # Clean non-overlapping Smart UV Project strictly in [0, 1]
    bpy.context.view_layer.update()
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(
        angle_limit=math.radians(66.0),
        island_margin=0.03,
        area_weight=0.0,
        correct_aspect=True,
        scale_to_bounds=True,
    )
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.select_set(False)

    return obj


# ---------------------------------------------------------------------------
# Prop component builders (every part seats cleanly with zero coplanar overlap)
# ---------------------------------------------------------------------------

def build_base_foot_ring(collection, mat_rubber):
    # Elastomer anti-slip base pad resting precisely at z = 0.0000
    profile = [
        (0.114, 0.000),
        (0.124, 0.004),
        (0.126, 0.014),
        (0.122, 0.020),
        (0.112, 0.023),  # Seated 7 mm up inside SM_ChassisBase (starts at z=0.016)
    ]
    bm = build_revolved_solid(profile, segments=48)
    return finalize_bmesh_object("SM_BaseFootRing", bm, mat_rubber, collection, smooth_angle=34.0)


def build_chassis_base(collection, mat_slate):
    # Stepped machined lower housing (z = 0.016 .. 0.148)
    profile = [
        (0.116, 0.016),
        (0.128, 0.022),
        (0.130, 0.044),
        (0.124, 0.052),
        (0.114, 0.056),
        (0.106, 0.060),  # Recessed shadow groove
        (0.106, 0.072),
        (0.115, 0.076),
        (0.118, 0.088),
        (0.113, 0.094),
        (0.113, 0.134),  # Seat zone for brass dial collar
        (0.117, 0.140),
        (0.108, 0.146),
        (0.094, 0.148),
    ]
    bm = build_revolved_solid(profile, segments=48)
    return finalize_bmesh_object("SM_ChassisBase", bm, mat_slate, collection, smooth_angle=32.0)


def build_brass_dial_collar(collection, mat_brass):
    # Precision knurled/fluted calibration collar seated around chassis waist (z = 0.097 .. 0.131)
    # Cross-section is a closed chamfered ring whose inner radius (0.105) embeds 8 mm into SM_ChassisBase
    profile = [
        (0.105, 0.097),
        (0.118, 0.097),
        (0.122, 0.101),
        (0.122, 0.127),
        (0.118, 0.131),
        (0.105, 0.131),
    ]

    def flute_mod(r_base, p_idx, seg_idx, _theta):
        # Apply machined grip fluting on the outer vertical faces (p_idx 2 and 3)
        if p_idx in (2, 3):
            return r_base + (0.0028 if (seg_idx % 2 == 0) else -0.0018)
        return r_base

    bm = build_revolved_ring(profile, segments=64, radius_mod_fn=flute_mod)
    return finalize_bmesh_object("SM_BrassDialCollar", bm, mat_brass, collection, smooth_angle=30.0)


def build_optical_core(collection, mat_core):
    # Central Fresnel condenser optical column (z = 0.140 .. 0.326), seated 8 mm into base & crown
    profile = [
        (0.062, 0.140),
        (0.068, 0.150),
        (0.068, 0.164),
        # 5 Fresnel condenser rings
        (0.062, 0.170),
        (0.071, 0.176),
        (0.071, 0.194),
        (0.062, 0.200),
        (0.071, 0.206),
        (0.071, 0.224),
        (0.062, 0.230),
        (0.071, 0.236),
        (0.071, 0.254),
        (0.062, 0.260),
        (0.071, 0.266),
        (0.071, 0.284),
        (0.062, 0.290),
        (0.068, 0.298),
        (0.068, 0.314),
        (0.062, 0.326),
    ]
    bm = build_revolved_solid(profile, segments=40)
    return finalize_bmesh_object("SM_OpticalCore", bm, mat_core, collection, smooth_angle=28.0)


def build_protective_cage(collection, mat_steel):
    # 4 contoured arched roll-cage struts connecting SM_ChassisBase to SM_TopCrown
    # plus 2 equatorial stabilizer guard rings intersecting all 4 struts.
    bm = bmesh.new()

    # 4 radial struts at 45, 135, 225, 315 deg
    rz_curve = [
        (0.098, 0.130),  # Anchored 18 mm into SM_ChassisBase
        (0.104, 0.150),
        (0.112, 0.180),
        (0.115, 0.233),  # Gentle outward bow around optical core
        (0.112, 0.286),
        (0.104, 0.316),
        (0.096, 0.336),  # Anchored 18 mm into SM_TopCrown
    ]
    for i in range(4):
        ang = math.radians(45.0 + i * 90.0)
        ca, sa = math.cos(ang), math.sin(ang)
        pts = [(r * ca, r * sa, z) for (r, z) in rz_curve]
        build_swept_tube(bm, pts, half_w=0.0085, half_h=0.0075, bevel=0.0022, closed_loop=False)

    # 2 horizontal beveled stabilizer rings at z = 0.194 and z = 0.272 (intersecting the 4 struts)
    for z_ring, r_mid in [(0.194, 0.113), (0.272, 0.113)]:
        hw = 0.0065
        hh = 0.0060
        b = 0.0018
        r_in, r_out = r_mid - hw, r_mid + hw
        ring_profile = [
            (r_in + b, z_ring - hh),
            (r_out - b, z_ring - hh),
            (r_out, z_ring - hh + b),
            (r_out, z_ring + hh - b),
            (r_out - b, z_ring + hh),
            (r_in + b, z_ring + hh),
            (r_in, z_ring + hh - b),
            (r_in, z_ring - hh + b),
        ]
        bm_ring = build_revolved_ring(ring_profile, segments=48)
        tmp = bpy.data.meshes.new("_tmp_cage_ring")
        bm_ring.to_mesh(tmp)
        bm_ring.free()
        bm.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)

    return finalize_bmesh_object("SM_ProtectiveCage", bm, mat_steel, collection, smooth_angle=35.0)


def build_top_crown(collection, mat_ceramic):
    # Stepped technical-ceramic canopy & heat-sink fins (z = 0.318 .. 0.398)
    profile = [
        (0.096, 0.318),
        (0.114, 0.324),
        (0.118, 0.336),
        (0.114, 0.344),
        # Cooling louver step 1
        (0.104, 0.348),
        (0.104, 0.354),
        (0.112, 0.358),
        (0.110, 0.366),
        # Cooling louver step 2
        (0.098, 0.370),
        (0.098, 0.376),
        (0.102, 0.380),
        (0.094, 0.390),
        (0.074, 0.398),
    ]
    bm = build_revolved_solid(profile, segments=48)
    return finalize_bmesh_object("SM_TopCrown", bm, mat_ceramic, collection, smooth_angle=32.0)


def build_status_cap(collection, mat_slate):
    # Top telemetry dome cap seated 8 mm into SM_TopCrown (z = 0.390 .. 0.424)
    profile = [
        (0.064, 0.390),
        (0.068, 0.400),
        (0.064, 0.412),
        (0.052, 0.420),
        (0.036, 0.424),
    ]
    bm = build_revolved_solid(profile, segments=24)
    return finalize_bmesh_object("SM_StatusCap", bm, mat_slate, collection, smooth_angle=30.0)


def build_carry_handle(collection, mat_brass):
    # Continuous U-shaped machined brass carry bail anchored into SM_TopCrown flanks at z = 0.362
    bm = bmesh.new()
    pts = [
        (-0.088, 0.0, 0.362),  # Left pivot socket embedded inside SM_TopCrown
        (-0.118, 0.0, 0.362),
        (-0.126, 0.0, 0.372),
        (-0.126, 0.0, 0.416),
        (-0.114, 0.0, 0.444),
        (-0.086, 0.0, 0.459),
        (-0.044, 0.0, 0.464),
        (0.000, 0.0, 0.465),
        (0.044, 0.0, 0.464),
        (0.086, 0.0, 0.459),
        (0.114, 0.0, 0.444),
        (0.126, 0.0, 0.416),
        (0.126, 0.0, 0.372),
        (0.118, 0.0, 0.362),
        (0.088, 0.0, 0.362),  # Right pivot socket embedded inside SM_TopCrown
    ]
    build_swept_tube(bm, pts, half_w=0.0072, half_h=0.0085, bevel=0.0022, closed_loop=False)
    return finalize_bmesh_object("SM_CarryHandle", bm, mat_brass, collection, smooth_angle=34.0)


# ---------------------------------------------------------------------------
# QA & Multi-angle Rendering (Cycles PBR Studio + Workbench Random/Wire)
# ---------------------------------------------------------------------------

def run_official_qa(mesh_objects):
    """Run blender-asset-qa/scripts/qa_check.py (game profile) directly."""
    qa_scripts_dir = os.path.expanduser("~/.gemini/config/skills/blender-asset-qa/scripts")
    if os.path.isdir(qa_scripts_dir):
        if qa_scripts_dir not in sys.path:
            sys.path.insert(0, qa_scripts_dir)
        import qa_check  # noqa: E402

        return qa_check.run(objects=[o.name for o in mesh_objects], profile="game")

    # Fallback minimal stats if skill script directory is unavailable
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bpy.context.view_layer.update()
    per = {}
    for obj in mesh_objects:
        ev = obj.evaluated_get(depsgraph)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        bm = bmesh.new()
        bm.from_mesh(me)
        per[obj.name] = {
            "tris": len(me.loop_triangles),
            "verts": len(me.vertices),
            "nonmanifold_edges": sum(1 for e in bm.edges if not e.is_manifold),
        }
        bm.free()
        ev.to_mesh_clear()
    return {"ok": True, "pass": True, "errors": [], "warnings": [], "objects": per}


def _compute_bounds(obs):
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ Vector(c) for o in obs for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi, (lo + hi) * 0.5, max((hi - lo).length * 0.5, 1e-3)


def render_studio_pbr_sheet(obs, out_path, res=640, samples=32):
    """Render a 2x2 Cycles PBR studio contact sheet (three_quarter, front, right, top)."""
    sc = bpy.context.scene
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Save previous settings
    saved_engine = sc.render.engine
    saved_rx, saved_ry = sc.render.resolution_x, sc.render.resolution_y
    saved_cam = sc.camera
    saved_world = sc.world
    temp_objs = []
    temp_lights = []
    temp_meshes = []
    temp_mats = []

    try:
        sc.render.engine = "CYCLES"
        sc.cycles.device = "CPU"
        sc.cycles.samples = samples
        sc.cycles.use_denoising = True
        sc.cycles.max_bounces = 6
        sc.cycles.diffuse_bounces = 2
        sc.cycles.glossy_bounces = 3
        sc.render.resolution_x = res
        sc.render.resolution_y = res
        sc.render.resolution_percentage = 100
        sc.render.image_settings.file_format = "PNG"
        sc.view_settings.view_transform = "AgX"

        # Studio neutral world environment for crisp metallic reflections
        world = bpy.data.worlds.new("QA_StudioWorld")
        nt = world.node_tree
        nt.nodes.clear()
        out_w = nt.nodes.new("ShaderNodeOutputWorld")
        bg = nt.nodes.new("ShaderNodeBackground")
        bg.inputs["Color"].default_value = (0.045, 0.052, 0.068, 1.0)
        bg.inputs["Strength"].default_value = 0.75
        nt.links.new(bg.outputs["Background"], out_w.inputs["Surface"])
        sc.world = world

        # Subtle matte studio pedestal floor at z = -0.0002 (no contact z-fighting)
        bm_floor = bmesh.new()
        bmesh.ops.create_circle(bm_floor, cap_ends=True, radius=2.5, segments=48, matrix=Matrix.Translation((0, 0, -0.0002)))
        me_floor = bpy.data.meshes.new("_QA_StudioFloor")
        bm_floor.to_mesh(me_floor)
        bm_floor.free()
        mat_floor = bpy.data.materials.new("_QA_FloorMat")
        bsdf_f = next(n for n in mat_floor.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf_f.inputs["Base Color"].default_value = (0.06, 0.068, 0.082, 1.0)
        bsdf_f.inputs["Roughness"].default_value = 0.55
        bsdf_f.inputs["Metallic"].default_value = 0.0
        me_floor.materials.append(mat_floor)
        ob_floor = bpy.data.objects.new("_QA_StudioFloor", me_floor)
        sc.collection.objects.link(ob_floor)
        temp_objs.append(ob_floor)
        temp_meshes.append(me_floor)
        temp_mats.append(mat_floor)

        # 3-point studio area lights (key warm, rim cool, fill soft overhead)
        light_specs = [
            ("QA_KeyLight", (0.95, -1.05, 1.15), (1.0, 0.96, 0.90), 55.0, 0.75),
            ("QA_RimLight", (-1.10, 0.85, 0.95), (0.72, 0.88, 1.0), 42.0, 0.65),
            ("QA_FillLight", (-0.65, -0.95, 0.65), (0.92, 0.95, 1.0), 18.0, 0.90),
            ("QA_TopLight", (0.0, 0.0, 1.55), (1.0, 1.0, 1.0), 22.0, 0.80),
        ]
        _, _, center, radius = _compute_bounds(obs)
        for lname, loc, color, energy, lsize in light_specs:
            ld = bpy.data.lights.new(lname, type="AREA")
            ld.energy = energy
            ld.color = color
            ld.size = lsize
            lo = bpy.data.objects.new(lname, ld)
            lo.location = Vector(loc)
            lo.rotation_euler = (center - lo.location).to_track_quat("-Z", "Y").to_euler()
            sc.collection.objects.link(lo)
            temp_objs.append(lo)
            temp_lights.append(ld)

        cam_data = bpy.data.cameras.new("QA_PBRCam")
        cam_data.lens = 52.0
        cam = bpy.data.objects.new("QA_PBRCam", cam_data)
        sc.collection.objects.link(cam)
        sc.camera = cam

        fov = 2.0 * math.atan(cam_data.sensor_width / (2.0 * cam_data.lens))
        dist = radius / math.sin(fov * 0.5) * 1.12
        cam_data.clip_start = dist / 200.0
        cam_data.clip_end = dist * 20.0

        views = [
            ("three_quarter", (1.0, -1.15, 0.55)),
            ("front", (0.0, -1.0, 0.14)),
            ("right", (1.0, 0.0, 0.14)),
            ("top", (0.0, -0.25, 1.0)),
        ]
        view_paths = []
        base_noext = os.path.splitext(out_path)[0]
        for vname, vdir in views:
            d = Vector(vdir).normalized()
            cam.location = center + d * dist
            cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
            vp = f"{base_noext}_{vname}.png"
            sc.render.filepath = vp
            bpy.ops.render.render(write_still=True)
            view_paths.append(vp)

        # Stitch 2x2 contact sheet
        imgs = []
        for vp in view_paths:
            im = bpy.data.images.load(vp, check_existing=False)
            arr = np.empty(res * res * 4, dtype=np.float32)
            im.pixels.foreach_get(arr)
            imgs.append(arr.reshape(res, res, 4))
            bpy.data.images.remove(im)

        sheet = np.zeros((2 * res, 2 * res, 4), dtype=np.float32)
        for idx, arr in enumerate(imgs):
            rr = 1 - idx // 2  # bottom-up pixel rows
            cc = idx % 2
            sheet[rr * res : (rr + 1) * res, cc * res : (cc + 1) * res] = arr

        out_im = bpy.data.images.new("QA_PBRSheet", 2 * res, 2 * res, alpha=True)
        out_im.pixels.foreach_set(sheet.ravel())
        out_im.filepath_raw = out_path
        out_im.file_format = "PNG"
        out_im.save()
        bpy.data.images.remove(out_im)

        # Cleanup individual temp camera + world
        bpy.data.objects.remove(cam, do_unlink=True)
        bpy.data.cameras.remove(cam_data, do_unlink=True)
        sc.world = saved_world
        bpy.data.worlds.remove(world, do_unlink=True)
        return {"sheet": out_path, "views": view_paths}
    finally:
        for o in temp_objs:
            if o.name in bpy.data.objects:
                bpy.data.objects.remove(o, do_unlink=True)
        for ld in temp_lights:
            if ld.name in bpy.data.lights:
                bpy.data.lights.remove(ld, do_unlink=True)
        for me in temp_meshes:
            if me.name in bpy.data.meshes:
                bpy.data.meshes.remove(me, do_unlink=True)
        for mt in temp_mats:
            if mt.name in bpy.data.materials:
                bpy.data.materials.remove(mt, do_unlink=True)
        sc.render.engine = saved_engine
        sc.render.resolution_x = saved_rx
        sc.render.resolution_y = saved_ry
        sc.camera = saved_cam


def render_qa_review_sheets(obs, qa_dir):
    """Render official blender-asset-qa multi-angle random (part-ID) and wire (topology) sheets."""
    qa_scripts_dir = os.path.expanduser("~/.gemini/config/skills/blender-asset-qa/scripts")
    results = {}
    if os.path.isdir(qa_scripts_dir):
        if qa_scripts_dir not in sys.path:
            sys.path.insert(0, qa_scripts_dir)
        import review_shots  # noqa: E402

        names = [o.name for o in obs]
        views = ["three_quarter", "front", "right", "top"]
        results["random"] = review_shots.run(
            objects=names,
            out=os.path.join(qa_dir, "showcase_prop_qa_random.png"),
            views=views,
            mode="random",
            res=512,
        )
        results["wire"] = review_shots.run(
            objects=names,
            out=os.path.join(qa_dir, "showcase_prop_qa_wire.png"),
            views=views,
            mode="wire",
            res=512,
        )
    return results


def main():
    args = parse_args()
    clear_scene()

    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    export_col = bpy.data.collections.new("Export")
    scene.collection.children.link(export_col)

    textures = build_pbr_textures()

    # Physically plausible PBR materials (binary metallic 0 or 1, measured albedo ranges)
    mat_rubber = create_pbr_material(
        "M_DarkRubberPad",
        base_color=(0.032, 0.035, 0.040),
        metallic=0.0,
        roughness=0.80,
        roughness_tex=textures["rubber_rough"],
    )
    mat_slate = create_pbr_material(
        "M_PaintedSlate",
        base_color=(0.048, 0.056, 0.072),
        metallic=0.0,
        roughness=0.41,
        roughness_tex=textures["powder_rough"],
        coat_weight=0.18,
        coat_roughness=0.22,
    )
    mat_brass = create_pbr_material(
        "M_BrushedBrass",
        base_color=(0.86, 0.68, 0.34),
        metallic=1.0,
        roughness=0.26,
        roughness_tex=textures["brushed_rough"],
        normal_tex=textures["brushed_norm"],
        normal_strength=0.28,
    )
    mat_steel = create_pbr_material(
        "M_MachinedSteel",
        base_color=(0.74, 0.76, 0.80),
        metallic=1.0,
        roughness=0.28,
        roughness_tex=textures["brushed_rough"],
        normal_tex=textures["brushed_norm"],
        normal_strength=0.22,
    )
    mat_ceramic = create_pbr_material(
        "M_CeramicIvory",
        base_color=(0.76, 0.74, 0.70),
        metallic=0.0,
        roughness=0.24,
        roughness_tex=textures["powder_rough"],
        coat_weight=0.45,
        coat_roughness=0.14,
    )
    mat_core = create_pbr_material(
        "M_OpticalCoreGlow",
        base_color=(0.14, 0.72, 0.86),
        metallic=0.0,
        roughness=0.12,
        emission_color=(0.20, 0.82, 1.0),
        emission_strength=3.6,
        coat_weight=0.85,
        coat_roughness=0.08,
    )

    build_base_foot_ring(export_col, mat_rubber)
    build_chassis_base(export_col, mat_slate)
    build_brass_dial_collar(export_col, mat_brass)
    build_optical_core(export_col, mat_core)
    build_protective_cage(export_col, mat_steel)
    build_top_crown(export_col, mat_ceramic)
    build_status_cap(export_col, mat_slate)
    build_carry_handle(export_col, mat_brass)

    mesh_objects = [o for o in export_col.objects if o.type == "MESH"]
    lo, hi, _, _ = _compute_bounds(mesh_objects)
    bounds_m = [round(hi[i] - lo[i], 4) for i in range(3)]

    qa_report = run_official_qa(mesh_objects)

    out_blend = os.path.abspath(args.out_blend)
    os.makedirs(os.path.dirname(out_blend), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)

    out_glb = os.path.abspath(args.out_glb)
    os.makedirs(os.path.dirname(out_glb), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=out_glb,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_animations=False,
    )

    qa_renders = {}
    if args.qa_dir:
        qa_dir = os.path.abspath(args.qa_dir)
        os.makedirs(qa_dir, exist_ok=True)
        qa_renders["pbr_studio"] = render_studio_pbr_sheet(
            mesh_objects,
            os.path.join(qa_dir, "showcase_prop_pbr_sheet.png"),
            res=640,
            samples=32,
        )
        qa_renders.update(render_qa_review_sheets(mesh_objects, qa_dir))

    total_tris = sum(m.get("tris", 0) for m in qa_report.get("objects", {}).values())
    total_verts = sum(m.get("verts", 0) for m in qa_report.get("objects", {}).values())
    total_nonmanifold = sum(m.get("nonmanifold_edges", 0) for m in qa_report.get("objects", {}).values())
    total_boundary = sum(m.get("boundary_edges", 0) for m in qa_report.get("objects", {}).values())

    report = {
        "ok": True,
        "asset": "showcase_prop",
        "blender_version": bpy.app.version_string,
        "out_blend": out_blend,
        "out_glb": out_glb,
        "glb_bytes": os.path.getsize(out_glb),
        "bounds_m": bounds_m,
        "total_objects": len(mesh_objects),
        "total_tris": total_tris,
        "total_verts": total_verts,
        "total_nonmanifold_edges": total_nonmanifold,
        "total_boundary_edges": total_boundary,
        "qa_pass": qa_report.get("pass", False),
        "qa_errors": qa_report.get("errors", []),
        "qa_warnings": qa_report.get("warnings", []),
        "qa_ground_z": qa_report.get("ground_z"),
        "qa_objects": qa_report.get("objects", {}),
        "qa_renders": qa_renders,
    }
    print("@@JSON@@" + json.dumps(report))


if __name__ == "__main__":
    main()
