"""Runs inside Blender (see save_blend in src/v2/export.py): blender --background --python blender_scene.py -- plan.json plan.blend

Makes a scene in metres with separate, named objects: walls, floors, doors, windows, furniture and room names, each in its own
collection."""

import json
import math
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

SOURCE, TARGET = sys.argv[sys.argv.index("--") + 1:][:2]
with open(SOURCE) as f:
    PLAN = json.load(f)
CEILING, HEAD, SILL = (PLAN["heights"][k] for k in ("ceiling", "opening", "sill"))
corners = [p for part in PLAN["outer"] for p in part[0]]
W, D = (max(p[i] for p in corners) for i in (0, 1))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system, scene.unit_settings.length_unit = "METRIC", "METERS"


def collection(name):
    c = bpy.data.collections.new(name)
    scene.collection.children.link(c)
    return c


def material(name, color, rough=0.8, alpha=1.0):
    m = bpy.data.materials.new(name)
    if not m.node_tree:
        m.use_nodes = True
    rgb = [(int(color[i:i + 2], 16) / 255) ** 2.2 for i in (1, 3, 5)]
    shader = m.node_tree.nodes["Principled BSDF"].inputs
    shader["Base Color"].default_value, shader["Roughness"].default_value, shader["Alpha"].default_value = (*rgb, 1), rough, alpha
    m.diffuse_color = (*rgb, alpha)
    return m


def solid(name, shapes, low, high, look, where):
    """Flat outlines (with holes) pulled up into one closed mesh; the building is centred on the origin."""
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions, curve.fill_mode, curve.extrude = "2D", "BOTH", (high - low) / 2
    for shape in shapes:
        for ring in shape:
            line = curve.splines.new("POLY")
            line.points.add(len(ring) - 1)
            line.use_cyclic_u = True
            for p, (x, y) in zip(line.points, ring):
                p.co = (x - W / 2, y - D / 2, 0, 1)
    draft = bpy.data.objects.new(name, curve)
    scene.collection.objects.link(draft)
    bpy.context.view_layer.update()
    mesh = bpy.data.meshes.new_from_object(draft.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(draft)
    bpy.data.curves.remove(curve)
    mesh.name = name
    mesh.transform(Matrix.Translation((0, 0, (low + high) / 2)))
    mesh.materials.clear()
    mesh.materials.append(look)
    mesh.polygons.foreach_set("use_smooth", [False] * len(mesh.polygons))
    where.objects.link(bpy.data.objects.new(name, mesh))


walls, floors, doors, windows, pieces, labels = (collection(n) for n in ("Walls", "Floors", "Doors", "Windows", "Furniture", "Room names"))
wall, glass, wood, red = material("Wall", "#dedad0"), material("Glass", "#9fd0ee", 0.1, 0.35), material("Door", "#a9774a"), material("Front door", "#b8433a")
solid("Walls", PLAN["walls"], 0, CEILING, wall, walls)
solid("Base", PLAN["outer"], -0.12, 0, material("Base", "#8d8a84"), floors)
inside = 0
for d in PLAN["doors"]:
    inside += not d["front"]
    name = "Front door" if d["front"] else f"Door {inside}"
    solid(f"Wall above {name.lower()}", d["box"], HEAD, CEILING, wall, walls)
    hinge, end = Vector(d["hinge"]), Vector(d["open"])
    along = (end - hinge).normalized()
    half = Vector((-along.y, along.x)) * 0.02
    solid(name, [[[list(hinge + half), list(end + half), list(end - half), list(hinge - half)]]], 0.01, HEAD - 0.02, red if d["front"] else wood, doors)
for i, box in enumerate(PLAN["openings"], 1):
    solid(f"Wall above opening {i}", box, HEAD, CEILING, wall, walls)
for i, g in enumerate(PLAN["gates"], 1):
    solid(f"Wall above garage door {i}", g["box"], HEAD, CEILING, wall, walls)
    solid(f"Garage door {i}", g["pane"], 0.01, HEAD, material("Garage door", "#aeb4b8"), doors)
for i, w in enumerate(PLAN["windows"], 1):
    solid(f"Wall below window {i}", w["box"], 0, SILL, wall, walls)
    solid(f"Wall above window {i}", w["box"], HEAD, CEILING, wall, walls)
    solid(f"Window {i}", w["pane"], SILL, HEAD, glass, windows)
ink = material("Text", "#26282c")
for r in PLAN["rooms"]:
    solid(r["name"], r["shape"], 0, 0.02, material("Floor " + r["name"], r["color"]), floors)
    text = bpy.data.curves.new(r["name"] + " label", "FONT")
    text.body, text.size, text.align_x, text.align_y = f"{r['name']}\n{r['area']} m²", r["high"] * 1.3, "CENTER", "CENTER"
    text.materials.append(ink)
    label = bpy.data.objects.new(text.name, text)
    label.location = (r["middle"][0] - W / 2, r["middle"][1] - D / 2, 0.03)
    labels.objects.link(label)

looks = {}
for f in PLAN["furniture"]:  # one object per piece, its origin on the floor at the middle of its back
    mesh, build, used = bpy.data.meshes.new(f["name"]), bmesh.new(), []
    for shape, x0, y0, z0, x1, y1, z1, color, alpha in f["parts"]:
        if color not in looks:
            looks[color] = material(f"Furniture {len(looks) + 1}", color, 0.6, alpha)
        if color not in used:
            used.append(color)
            mesh.materials.append(looks[color])
        middle = Vector(((x0 + x1) / 2 - f["back"][0], (y0 + y1) / 2 - f["back"][1], (z0 + z1) / 2))
        place = Matrix.Translation(middle) @ Matrix.Diagonal((x1 - x0, y1 - y0, z1 - z0, 1))
        old = set(build.faces)
        if shape == "oval":
            bmesh.ops.create_cone(build, cap_ends=True, segments=24, radius1=0.5, radius2=0.5, depth=1, matrix=place)
        else:
            bmesh.ops.create_cube(build, size=1, matrix=place)
        for face in set(build.faces) - old:
            face.material_index = used.index(color)
    build.to_mesh(mesh)
    build.free()
    piece = bpy.data.objects.new(f["name"], mesh)
    piece.location = (f["back"][0] - W / 2, f["back"][1] - D / 2, 0.02)
    pieces.objects.link(piece)

camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
camera.location = Vector((0.12, -0.62, 1.7)) * max(W, D) * 1.36
camera.rotation_euler = (Vector((0, 0, 0.6)) - camera.location).to_track_quat("-Z", "Y").to_euler()
sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
sun.data.energy, sun.rotation_euler = 1.9, (math.radians(32), math.radians(18), math.radians(35))
for o in (camera, sun):
    scene.collection.objects.link(o)
scene.camera = camera
scene.world = bpy.data.worlds.new("World")
if not scene.world.node_tree:
    scene.world.use_nodes = True
sky = scene.world.node_tree.nodes["Background"].inputs
sky[0].default_value, sky[1].default_value = (0.93, 0.95, 1, 1), 0.55
scene.view_settings.view_transform = "Standard"
for screen in bpy.data.screens:  # open with colours, looking through the camera
    for area in screen.areas:
        if area.type == "VIEW_3D":
            area.spaces[0].shading.type, area.spaces[0].region_3d.view_perspective = "MATERIAL", "CAMERA"
bpy.ops.wm.save_as_mainfile(filepath=TARGET)
