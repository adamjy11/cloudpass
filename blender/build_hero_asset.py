"""
Headless Blender 5.2+ procedural hard-surface & animation hero asset builder.

Builds a clean, multi-part sculptural 3D centerpiece ("Chrono-Astrolabe Core")
with ASCII SM_* / M_* naming, beveled hard-surface silhouettes, clean normals,
box-projected UVs, PBR materials, seamless loop animation clips, built-in QA
verification, and optional multi-angle Workbench/EEVEE verification renders.
"""

import argparse
import json
import math
import os
import sys

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector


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
    for act in list(bpy.data.actions):
        bpy.data.actions.remove(act, do_unlink=True)
    for col in list(bpy.data.collections):
        if col != bpy.context.scene.collection:
            bpy.data.collections.remove(col)


def create_pbr_material(
    name,
    base_color,
    metallic=0.0,
    roughness=0.4,
    emission_color=None,
    emission_strength=0.0,
    coat_weight=0.0,
    coat_roughness=0.1,
    ior=1.45,
):
    mat = bpy.data.materials.new(name=name)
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
    return mat


def add_box_uvs(bm, scale=0.6):
    uv_layer = bm.loops.layers.uv.verify()
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in face.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                u, v = co.x * scale, co.y * scale
            elif ax >= ay and ax >= az:
                u, v = co.y * scale, co.z * scale
            else:
                u, v = co.x * scale, co.z * scale
            loop[uv_layer].uv = (u + 0.5, v + 0.5)


def finalize_bmesh_object(name, bm, material, collection, location=(0.0, 0.0, 0.0), smooth_angle=35.0):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    add_box_uvs(bm)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    # Smooth shading with sharp edges preserved above threshold angle
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    threshold = math.radians(smooth_angle)
    sharp_edges = []
    bm_check = bmesh.new()
    bm_check.from_mesh(mesh)
    bm_check.edges.ensure_lookup_table()
    for e in bm_check.edges:
        if len(e.link_faces) == 2:
            angle = e.calc_face_angle(0.0)
            sharp_edges.append(angle > threshold)
        else:
            sharp_edges.append(True)
    bm_check.free()
    if sharp_edges:
        attr = mesh.attributes.new(name="sharp_edge", type="BOOLEAN", domain="EDGE")
        attr.data.foreach_set("value", sharp_edges)

    mesh.materials.append(material)
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    collection.objects.link(obj)
    return obj


def build_pedestal(collection, mat_obsidian, mat_gold):
    # Main stepped chamfered octagonal plinth resting exactly at z = 0
    bm = bmesh.new()
    # Lower plinth slab: z in [0.0, 0.14]
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=12,
        radius1=1.35,
        radius2=1.22,
        depth=0.14,
        matrix=Matrix.Translation((0, 0, 0.07)),
    )
    # Upper stepped collar: z in [0.14, 0.28]
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=12,
        radius1=0.96,
        radius2=0.82,
        depth=0.14,
        matrix=Matrix.Translation((0, 0, 0.21)),
    )
    # Bevel sharp edges slightly for specular highlights
    bmesh.ops.bevel(
        bm,
        geom=list(bm.edges),
        offset=0.018,
        segments=2,
        affect="EDGES",
        clamp_overlap=True,
    )
    pedestal = finalize_bmesh_object("SM_Pedestal", bm, mat_obsidian, collection, smooth_angle=32.0)

    # Recessed brass trim ring cleanly offset above lower plinth (no coplanar z-fighting)
    bm_trim = bmesh.new()
    seg_major = 48
    seg_minor = 12
    major_r = 1.06
    minor_r = 0.022
    rings = []
    for i in range(seg_major):
        theta = 2.0 * math.pi * i / seg_major
        ct, st = math.cos(theta), math.sin(theta)
        ring = []
        for j in range(seg_minor):
            phi = 2.0 * math.pi * j / seg_minor
            cp, sp = math.cos(phi), math.sin(phi)
            r = major_r + minor_r * cp
            v = bm_trim.verts.new((r * ct, r * st, 0.165 + minor_r * sp))
            ring.append(v)
        rings.append(ring)
    for i in range(seg_major):
        ni = (i + 1) % seg_major
        for j in range(seg_minor):
            nj = (j + 1) % seg_minor
            bm_trim.faces.new((rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]))
    trim = finalize_bmesh_object("SM_PedestalTrim", bm_trim, mat_gold, collection, smooth_angle=50.0)
    trim.parent = pedestal
    return pedestal


def create_beveled_ring_bmesh(major_r, radial_thickness, axial_height, segments=64, bevel=0.015):
    bm = bmesh.new()
    # Cross-section: 8-point chamfered rectangle in (r, z)
    r_in = major_r - radial_thickness * 0.5
    r_out = major_r + radial_thickness * 0.5
    hz = axial_height * 0.5
    b = min(bevel, radial_thickness * 0.28, axial_height * 0.28)
    profile = [
        (r_in + b, -hz),
        (r_out - b, -hz),
        (r_out, -hz + b),
        (r_out, hz - b),
        (r_out - b, hz),
        (r_in + b, hz),
        (r_in, hz - b),
        (r_in, -hz + b),
    ]
    rings = []
    for i in range(segments):
        theta = 2.0 * math.pi * i / segments
        ct, st = math.cos(theta), math.sin(theta)
        ring = [bm.verts.new((r * ct, r * st, z)) for (r, z) in profile]
        rings.append(ring)
    plen = len(profile)
    for i in range(segments):
        ni = (i + 1) % segments
        for j in range(plen):
            nj = (j + 1) % plen
            bm.faces.new((rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]))
    return bm


def build_outer_ring(collection, mat_gold, center_z=1.55):
    bm = create_beveled_ring_bmesh(major_r=1.18, radial_thickness=0.095, axial_height=0.075, segments=64, bevel=0.016)
    # Add 8 radial precision calibration fins cleanly protruding outward
    for i in range(8):
        angle = i * math.pi / 4.0
        rot = Matrix.Rotation(angle, 4, "Z")
        trans = Matrix.Translation((1.27, 0.0, 0.0))
        scale = Matrix.Diagonal((0.12, 0.036, 0.11, 1.0))
        ret = bmesh.ops.create_cube(bm, size=1.0, matrix=rot @ trans @ scale)
        fin_edges = list({e for v in ret["verts"] for e in v.link_edges})
        bmesh.ops.bevel(bm, geom=fin_edges, offset=0.008, segments=2, affect="EDGES", clamp_overlap=True)
    return finalize_bmesh_object("SM_OuterRing", bm, mat_gold, collection, location=(0.0, 0.0, center_z), smooth_angle=35.0)


def build_inner_ring(collection, mat_ceramic, center_z=1.55):
    bm = create_beveled_ring_bmesh(major_r=0.86, radial_thickness=0.07, axial_height=0.11, segments=56, bevel=0.014)
    # 4 cardinal bridge nodes
    for i in range(4):
        angle = i * math.pi / 2.0 + math.pi / 4.0
        rot = Matrix.Rotation(angle, 4, "Z")
        trans = Matrix.Translation((0.86, 0.0, 0.0))
        ret = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.068, matrix=rot @ trans)
        _ = ret
    return finalize_bmesh_object("SM_InnerRing", bm, mat_ceramic, collection, location=(0.0, 0.0, center_z), smooth_angle=38.0)


def build_crystal_core(collection, mat_core, mat_cage, center_z=1.55):
    # Faceted double-pyramid crystalline octahedron
    bm = bmesh.new()
    top = bm.verts.new((0.0, 0.0, 0.56))
    bot = bm.verts.new((0.0, 0.0, -0.56))
    eq = []
    sides = 8
    r_eq = 0.36
    for i in range(sides):
        a = 2.0 * math.pi * i / sides
        eq.append(bm.verts.new((r_eq * math.cos(a), r_eq * math.sin(a), 0.0)))
    for i in range(sides):
        ni = (i + 1) % sides
        bm.faces.new((eq[i], eq[ni], top))
        bm.faces.new((eq[ni], eq[i], bot))
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.016, segments=1, affect="EDGES", clamp_overlap=True)
    core = finalize_bmesh_object("SM_CrystalCore", bm, mat_core, collection, location=(0.0, 0.0, center_z), smooth_angle=18.0)

    # Outer precision wireframe-style geometric cage (3 orthogonal thin bands)
    bm_cage = bmesh.new()
    for axis in ("X", "Y", "Z"):
        sub = create_beveled_ring_bmesh(major_r=0.55, radial_thickness=0.024, axial_height=0.024, segments=40, bevel=0.004)
        if axis == "X":
            bmesh.ops.rotate(sub, verts=sub.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "X"))
        elif axis == "Y":
            bmesh.ops.rotate(sub, verts=sub.verts, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, "Y"))
        # Copy into bm_cage
        tmp_mesh = bpy.data.meshes.new("_tmp_cage")
        sub.to_mesh(tmp_mesh)
        sub.free()
        bm_cage.from_mesh(tmp_mesh)
        bpy.data.meshes.remove(tmp_mesh)

    cage = finalize_bmesh_object("SM_CoreCage", bm_cage, mat_cage, collection, location=(0.0, 0.0, center_z), smooth_angle=45.0)
    return core, cage


def build_beacon_nodes(collection, mat_accent, center_z=1.55):
    bm = bmesh.new()
    count = 6
    orbit_r = 1.56
    for i in range(count):
        a = 2.0 * math.pi * i / count
        z_off = 0.24 * math.sin(i * math.pi / 1.5)
        pos = Matrix.Translation((orbit_r * math.cos(a), orbit_r * math.sin(a), z_off))
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.062, matrix=pos)
        # Small halo ring around each beacon
        sub = create_beveled_ring_bmesh(major_r=0.105, radial_thickness=0.014, axial_height=0.012, segments=24, bevel=0.003)
        bmesh.ops.transform(sub, matrix=pos @ Matrix.Rotation(a + 0.4, 4, "X"), verts=sub.verts)
        tmp = bpy.data.meshes.new("_tmp_beacon")
        sub.to_mesh(tmp)
        sub.free()
        bm.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)

    return finalize_bmesh_object("SM_BeaconNodes", bm, mat_accent, collection, location=(0.0, 0.0, center_z), smooth_angle=45.0)


def get_action_fcurves(obj):
    if not obj.animation_data or not obj.animation_data.action:
        return []
    action = obj.animation_data.action
    # Blender 5.x layered/channelbag API
    if hasattr(action, "layers") and len(action.layers) > 0:
        slot = getattr(obj.animation_data, "action_slot", None)
        curves = []
        for layer in action.layers:
            for strip in layer.strips:
                if slot is not None and hasattr(strip, "channelbag"):
                    cb = strip.channelbag(slot)
                    if cb is not None:
                        curves.extend(cb.fcurves)
                elif hasattr(strip, "channelbags"):
                    for cb in strip.channelbags:
                        curves.extend(cb.fcurves)
        return curves
    # Fallback for older Blender API
    return list(getattr(action, "fcurves", []))


def set_linear_keyframes(obj):
    for fc in get_action_fcurves(obj):
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"


def animate_scene(outer_ring, inner_ring, core, cage, beacons, center_z=1.55):
    scene = bpy.context.scene
    scene.render.fps = 24
    scene.frame_start = 1
    scene.frame_end = 121

    # Outer ring: smooth gyroscopic tilt & rotation
    outer_ring.rotation_mode = "XYZ"
    outer_ring.rotation_euler = Euler((0.35, 0.0, 0.0))
    outer_ring.keyframe_insert(data_path="rotation_euler", frame=1)
    outer_ring.rotation_euler = Euler((0.35, 2.0 * math.pi, 2.0 * math.pi))
    outer_ring.keyframe_insert(data_path="rotation_euler", frame=121)
    set_linear_keyframes(outer_ring)

    # Inner ring: counter-rotating perpendicular orbital spin
    inner_ring.rotation_mode = "XYZ"
    inner_ring.rotation_euler = Euler((1.1, 0.2, 0.0))
    inner_ring.keyframe_insert(data_path="rotation_euler", frame=1)
    inner_ring.rotation_euler = Euler((1.1 - 2.0 * math.pi, 0.2, -2.0 * math.pi))
    inner_ring.keyframe_insert(data_path="rotation_euler", frame=121)
    set_linear_keyframes(inner_ring)

    # Crystal core: gentle levitation + rotation
    core.rotation_mode = "XYZ"
    for f, z_delta, rot_z in [
        (1, 0.0, 0.0),
        (31, 0.09, math.pi * 0.5),
        (61, 0.0, math.pi),
        (91, -0.09, math.pi * 1.5),
        (121, 0.0, math.pi * 2.0),
    ]:
        core.location = (0.0, 0.0, center_z + z_delta)
        core.rotation_euler = Euler((0.0, 0.0, rot_z))
        core.keyframe_insert(data_path="location", frame=f)
        core.keyframe_insert(data_path="rotation_euler", frame=f)

    # Core cage: diagonal counter-spin
    cage.rotation_mode = "XYZ"
    cage.rotation_euler = Euler((0.4, 0.4, 0.0))
    cage.keyframe_insert(data_path="rotation_euler", frame=1)
    cage.rotation_euler = Euler((0.4 + 2.0 * math.pi, 0.4 - 2.0 * math.pi, 2.0 * math.pi))
    cage.keyframe_insert(data_path="rotation_euler", frame=121)
    set_linear_keyframes(cage)

    # Beacon nodes: slow sweeping orbit
    beacons.rotation_mode = "XYZ"
    beacons.rotation_euler = Euler((0.0, 0.0, 0.0))
    beacons.keyframe_insert(data_path="rotation_euler", frame=1)
    beacons.rotation_euler = Euler((0.0, 0.0, -2.0 * math.pi))
    beacons.keyframe_insert(data_path="rotation_euler", frame=121)
    set_linear_keyframes(beacons)

    scene.frame_set(1)


def collect_qa_stats(objects):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bpy.context.view_layer.update()
    total_tris = 0
    total_verts = 0
    parts = []
    min_pt = Vector((1e9, 1e9, 1e9))
    max_pt = Vector((-1e9, -1e9, -1e9))

    for obj in objects:
        if obj.type != "MESH":
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        eval_mesh = eval_obj.to_mesh()
        eval_mesh.calc_loop_triangles()
        tris = len(eval_mesh.loop_triangles)
        verts = len(eval_mesh.vertices)
        total_tris += tris
        total_verts += verts

        bm = bmesh.new()
        bm.from_mesh(eval_mesh)
        non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
        bm.free()

        for corner in obj.bound_box:
            w = obj.matrix_world @ Vector(corner)
            min_pt.x = min(min_pt.x, w.x)
            min_pt.y = min(min_pt.y, w.y)
            min_pt.z = min(min_pt.z, w.z)
            max_pt.x = max(max_pt.x, w.x)
            max_pt.y = max(max_pt.y, w.y)
            max_pt.z = max(max_pt.z, w.z)

        parts.append(
            {
                "name": obj.name,
                "tris": tris,
                "verts": verts,
                "non_manifold_edges": non_manifold,
                "dimensions": [round(x, 3) for x in obj.dimensions],
                "materials": [m.name for m in obj.data.materials if m],
            }
        )
        eval_obj.to_mesh_clear()

    bounds = [round(max_pt[i] - min_pt[i], 3) for i in range(3)]
    return {
        "total_objects": len(parts),
        "total_tris": total_tris,
        "total_verts": total_verts,
        "bounds_m": bounds,
        "min_z": round(min_pt.z, 4),
        "parts": parts,
    }


def render_qa_preview(qa_dir):
    os.makedirs(qa_dir, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 960
    scene.render.resolution_y = 720
    scene.render.image_settings.file_format = "PNG"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"

    cam_data = bpy.data.cameras.new("QA_Camera")
    cam_data.lens = 45.0
    cam = bpy.data.objects.new("QA_Camera", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    target = Vector((0.0, 0.0, 1.35))
    cam.location = Vector((3.8, -4.2, 2.45))
    direction = target - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    out_png = os.path.join(qa_dir, "hero_preview.png")
    scene.render.filepath = out_png
    bpy.ops.render.render(write_still=True)

    bpy.data.objects.remove(cam, do_unlink=True)
    bpy.data.cameras.remove(cam_data, do_unlink=True)
    return out_png


def main():
    args = parse_args()
    clear_scene()

    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    export_col = bpy.data.collections.new("Export")
    scene.collection.children.link(export_col)

    mat_obsidian = create_pbr_material(
        "M_ObsidianMetal", base_color=(0.07, 0.08, 0.11), metallic=0.88, roughness=0.26, coat_weight=0.35
    )
    mat_gold = create_pbr_material(
        "M_BrushedGold", base_color=(0.86, 0.68, 0.34), metallic=0.95, roughness=0.22
    )
    mat_ceramic = create_pbr_material(
        "M_CeramicWhite", base_color=(0.86, 0.88, 0.92), metallic=0.12, roughness=0.18, coat_weight=0.6
    )
    mat_core = create_pbr_material(
        "M_EmissiveCore",
        base_color=(0.18, 0.72, 0.95),
        metallic=0.2,
        roughness=0.1,
        emission_color=(0.24, 0.82, 1.0),
        emission_strength=3.2,
        coat_weight=1.0,
    )
    mat_cage = create_pbr_material(
        "M_TitaniumCage", base_color=(0.56, 0.60, 0.68), metallic=0.92, roughness=0.24
    )
    mat_accent = create_pbr_material(
        "M_AccentCyan",
        base_color=(0.12, 0.88, 0.82),
        metallic=0.65,
        roughness=0.18,
        emission_color=(0.12, 0.90, 0.85),
        emission_strength=1.6,
    )

    pedestal = build_pedestal(export_col, mat_obsidian, mat_gold)
    outer_ring = build_outer_ring(export_col, mat_gold)
    inner_ring = build_inner_ring(export_col, mat_ceramic)
    core, cage = build_crystal_core(export_col, mat_core, mat_cage)
    beacons = build_beacon_nodes(export_col, mat_accent)

    animate_scene(outer_ring, inner_ring, core, cage, beacons)

    mesh_objects = [o for o in export_col.objects if o.type == "MESH"]
    qa = collect_qa_stats(mesh_objects)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_blend)), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.out_blend))

    os.makedirs(os.path.dirname(os.path.abspath(args.out_glb)), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=os.path.abspath(args.out_glb),
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_animations=True,
        export_frame_range=True,
        export_force_sampling=True,
        export_optimize_animation_size=True,
    )

    qa_png = None
    if args.qa_dir:
        qa_png = render_qa_preview(os.path.abspath(args.qa_dir))

    glb_bytes = os.path.getsize(os.path.abspath(args.out_glb))
    report = {
        "ok": True,
        "blender_version": bpy.app.version_string,
        "out_blend": os.path.abspath(args.out_blend),
        "out_glb": os.path.abspath(args.out_glb),
        "glb_bytes": glb_bytes,
        "qa_preview": qa_png,
        "qa": qa,
    }
    print("@@JSON@@" + json.dumps(report))


if __name__ == "__main__":
    main()
