"""
Seikilos stele - procedural Blender scene.

Run with an installed Blender:
    blender -b -P seikilos_scene.py -- --render previews
or with the official `bpy` module:
    python seikilos_scene.py --render previews

--render none | previews | final      (final refuses to run without --approved)

STATUS OF THE STELE GEOMETRY
No reference images were available when this file was written. STELE below is a
neutral, uninscribed placeholder, NOT a reconstruction. Replace the numbers
with values measured from the references; nothing else needs to change.
"""
import argparse
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------- parameters
STELE = {
    "is_placeholder": True,
    # Outer silhouette from top edge to ground: (height m, radius m).
    # Add rows for any moulding that is visible in the references.
    "profile": [(0.61, 0.135), (0.0, 0.150)],
    "buried": 0.05,
    "segments": 640,       # vertices around the circumference
    "step": 0.0014,        # vertex spacing along the profile, m
}
SUN_ELEVATION = math.radians(14)   # late afternoon
SUN_AZIMUTH = math.radians(236)    # clockwise from +Y; camera looks along +Y
HAZE_LENGTH = 4200.0               # e-folding distance of aerial haze, m
HAZE_NEAR = (0.86, 0.68, 0.50)     # warm dust in the valley
HAZE_FAR = (0.50, 0.61, 0.80)      # blue scattering on the far ranges
EXPOSURE = -3.75

FPS, SECONDS = 24, 12
FRAMES = FPS * SECONDS
ORBIT_DEG = 30.0
DOLLY = (3.05, 2.05)               # camera distance from the axis, start -> end
TARGET_Z = 0.335
CAMERA_RISE = 0.17                 # camera height above the target
FSTOP = 3.5


# --------------------------------------------------------------------- noise
_perm = np.random.default_rng(1883).permutation(256)
_perm = np.concatenate([_perm, _perm, _perm])
_grad = np.random.default_rng(7).normal(size=(256, 3))
_grad /= np.linalg.norm(_grad, axis=1, keepdims=True)


def perlin(p):
    """Gradient noise, roughly -1..1, for an (n, 3) array."""
    i = np.floor(p).astype(np.int64)
    f = p - i
    i &= 255
    u = f * f * f * (f * (f * 6 - 15) + 10)
    out = np.zeros(len(p))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = _perm[_perm[_perm[i[:, 0] + dx] + i[:, 1] + dy] + i[:, 2] + dz]
                d = f - (dx, dy, dz)
                w = (np.where(dx, u[:, 0], 1 - u[:, 0])
                     * np.where(dy, u[:, 1], 1 - u[:, 1])
                     * np.where(dz, u[:, 2], 1 - u[:, 2]))
                out += w * np.einsum("ij,ij->i", _grad[h], d)
    return out * 1.6


def fbm(p, octaves=5, gain=0.5, ridged=False):
    total, amp, norm = np.zeros(len(p)), 1.0, 0.0
    for o in range(octaves):
        n = perlin(p * 2.0 ** o + 17.3 * o)
        total += amp * ((1 - 2 * np.abs(n)) if ridged else n)
        norm += amp
        amp *= gain
    return total / norm


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- mesh helpers
def make_object(name, verts, faces, collection, material=None, smooth=True):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(verts).tolist(), [], np.asarray(faces).tolist())
    mesh.polygons.foreach_set("use_smooth", np.full(len(mesh.polygons), smooth))
    mesh.update()
    if material:
        mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    if collection:
        collection.objects.link(obj)
    return obj


def ring_grid_faces(rows, seg):
    r, s = np.meshgrid(np.arange(rows - 1), np.arange(seg), indexing="ij")
    r, s = r.ravel(), s.ravel()
    s2 = (s + 1) % seg
    return np.stack([r * seg + s, (r + 1) * seg + s,
                     (r + 1) * seg + s2, r * seg + s2], 1)


def add_attribute(obj, name, values):
    a = obj.data.attributes.new(name, "FLOAT", "POINT")
    a.data.foreach_set("value", np.asarray(values, dtype=np.float32))


# ------------------------------------------------------------------- materials
class Nodes:
    """Small helper that keeps node graphs readable."""

    def __init__(self, tree):
        self.t = tree
        self.x = 0

    def add(self, kind, inputs=None, **props):
        n = self.t.nodes.new(kind)
        n.location = (self.x, -60 * (len(self.t.nodes) % 9))
        self.x += 170
        for k, v in props.items():
            setattr(n, k, v)
        for k, v in (inputs or {}).items():
            self.set(n.inputs[k], v)
        return n

    def set(self, socket, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, socket)
        else:
            socket.default_value = v

    def math(self, op, a, b=0.0, clamp=False):
        n = self.add("ShaderNodeMath", operation=op, use_clamp=clamp)
        self.set(n.inputs[0], a)
        self.set(n.inputs[1], b)
        return n.outputs[0]

    def noise(self, coord, scale, detail=6.0, rough=0.55, distortion=0.0):
        return self.add("ShaderNodeTexNoise", {
            "Vector": coord, "Scale": scale, "Detail": detail,
            "Roughness": rough, "Distortion": distortion}).outputs[0]

    def ramp(self, value, lo, hi):
        return self.add("ShaderNodeMapRange", {
            "Value": value, "From Min": lo, "From Max": hi},
            interpolation_type="SMOOTHSTEP").outputs[0]

    def mix(self, fac, a, b, blend="MIX"):
        n = self.add("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        rgba = lambda v: (*v, 1.0) if isinstance(v, tuple) and len(v) == 3 else v
        self.set(n.inputs[0], fac)
        self.set(n.inputs[6], rgba(a))
        self.set(n.inputs[7], rgba(b))
        return n.outputs[2]

    def attr(self, name):
        return self.add("ShaderNodeAttribute", attribute_name=name).outputs["Fac"]


def new_material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, Nodes(m.node_tree)


def finish(n, bsdf, haze=False):
    """Optionally blend towards horizon light: 1 - exp(-distance / L)."""
    shader = bsdf.outputs[0]
    if haze:
        dist = n.add("ShaderNodeCameraData").outputs["View Distance"]
        fac = n.math("SUBTRACT", 1.0, n.math(
            "EXPONENT", n.math("DIVIDE", dist, -HAZE_LENGTH)))
        # camera rays only, so haze does not act as a light source
        fac = n.math("MULTIPLY", fac,
                     n.add("ShaderNodeLightPath").outputs["Is Camera Ray"])
        tint = n.mix(n.ramp(dist, 1200, 8000), HAZE_NEAR, HAZE_FAR)
        em = n.add("ShaderNodeEmission",
                   {"Color": tint, "Strength": HAZE_STRENGTH})
        mx = n.add("ShaderNodeMixShader", {0: fac, 1: shader, 2: em.outputs[0]})
        shader = mx.outputs[0]
    n.add("ShaderNodeOutputMaterial", {"Surface": shader})


HAZE_STRENGTH = 5.0


def marble_material():
    m, n = new_material("Weathered marble")
    co = n.add("ShaderNodeTexCoord").outputs["Object"]
    cavity, exposed, soil = n.attr("cavity"), n.attr("fresh"), n.attr("soil")

    body = n.mix(n.ramp(n.noise(co, 5, 8), .35, .68),
                 (.55, .49, .40), (.34, .285, .21))
    # faint grey veining, stretched and distorted
    vein = n.noise(co, 9, 5, .5, 1.6)
    vein = n.math("ABSOLUTE", n.math("SUBTRACT", vein, .5))
    vein = n.math("SUBTRACT", 1.0, n.ramp(vein, 0, .035))
    body = n.mix(n.math("MULTIPLY", vein, .38), body, (.33, .32, .31))
    # iron-rich patina
    patina = n.ramp(n.noise(co, 11, 9, .62), .48, .72)
    body = n.mix(n.math("MULTIPLY", patina, .65), body, (.33, .205, .11))
    # biological crust: patchy, dark, broken up at small scale
    crust = n.math("MULTIPLY", n.ramp(n.noise(co, 7.5, 10, .68), .53, .66),
                   n.ramp(n.noise(co, 75, 5, .7), .42, .60))
    body = n.mix(n.math("MULTIPLY", crust, .80), body, (.125, .115, .095))
    # rain-wash streaks: noise stretched along the vertical axis
    st = n.add("ShaderNodeMapping", {"Vector": co, "Scale": (1, 1, .07)})
    streak = n.ramp(n.noise(st.outputs[0], 34, 5, .6), .50, .70)
    body = n.mix(n.math("MULTIPLY", streak, .40), body, (.19, .165, .13))
    # grime in recesses, cleaner stone on breaks, soil splash at the foot
    body = n.mix(n.math("MULTIPLY", cavity, .60), body, (.17, .13, .09))
    body = n.mix(n.math("MULTIPLY", exposed, .50), body, (.58, .54, .47))
    body = n.mix(n.math("MULTIPLY", soil, .88), body, (.23, .145, .08))

    grain = n.noise(co, 420, 3, .6)
    pits = n.math("SUBTRACT", 1.0, n.ramp(n.noise(co, 160, 4, .6), .30, .44))
    h = n.math("ADD", n.math("MULTIPLY", n.noise(co, 60, 8, .62), .9),
               n.math("MULTIPLY", grain, .22))
    h = n.math("SUBTRACT", h, n.math("MULTIPLY", pits, .55))
    bump = n.add("ShaderNodeBump",
                 {"Height": h, "Strength": .6, "Distance": .0020})
    rough = n.math("ADD", .58, n.math("MULTIPLY", n.noise(co, 24), .35), True)
    # calcite crystals: a small share of ~1 mm cells is smooth and glints
    cell = n.add("ShaderNodeTexVoronoi", {"Vector": co, "Scale": 900})
    glint = n.math("GREATER_THAN", n.add("ShaderNodeSeparateColor", {
        "Color": cell.outputs["Color"]}).outputs[0], .93)
    rough = n.math("SUBTRACT", rough, n.math("MULTIPLY", glint, .35), True)
    b = n.add("ShaderNodeBsdfPrincipled", {
        "Base Color": body, "Roughness": rough, "IOR": 1.5,
        "Normal": bump.outputs[0],
        "Subsurface Weight": .12, "Subsurface Radius": (1.0, .75, .55),
        "Subsurface Scale": .003})
    finish(n, b)
    return m


def ground_material():
    m, n = new_material("Dry earth and hills")
    co = n.add("ShaderNodeTexCoord").outputs["Object"]
    dist = n.add("ShaderNodeCameraData").outputs["View Distance"]
    c = n.mix(n.ramp(n.noise(co, 1.7, 9, .6), .35, .65),
              (.25, .185, .115), (.37, .295, .195))
    c = n.mix(n.math("MULTIPLY", n.ramp(n.noise(co, 38, 6, .7), .5, .66), .5),
              c, (.20, .135, .085))
    c = n.mix(n.math("MULTIPLY", n.ramp(n.noise(co, .55, 11, .72), .47, .60), .6),
              c, (.20, .175, .085))
    # distant slopes: maquis over pale limestone
    slope = n.mix(n.ramp(n.noise(co, .035, 14, .78), .44, .54),
                  (.27, .215, .135), (.085, .09, .045))
    c = n.mix(n.ramp(dist, 25, 160), c, slope)
    h = n.math("ADD", n.noise(co, 22, 10, .65),
               n.math("MULTIPLY", n.noise(co, 170, 5, .65), .35))
    bump = n.add("ShaderNodeBump",
                 {"Height": h, "Strength": .7, "Distance": .012})
    finish(n, n.add("ShaderNodeBsdfPrincipled", {
        "Base Color": c, "Roughness": .95, "Normal": bump.outputs[0],
        "Specular IOR Level": .2}), haze=True)
    return m


def stone_material():
    m, n = new_material("Field stone")
    co = n.add("ShaderNodeTexCoord").outputs["Object"]
    rnd = n.add("ShaderNodeObjectInfo").outputs["Random"]
    c = n.mix(rnd, (.43, .36, .27), (.27, .215, .155))
    c = n.mix(n.math("MULTIPLY", n.ramp(n.noise(co, 2.2, 8), .45, .7), .6),
              c, (.20, .15, .10))
    bump = n.add("ShaderNodeBump", {"Height": n.noise(co, 7, 9, .65),
                                    "Strength": .5, "Distance": .15})
    finish(n, n.add("ShaderNodeBsdfPrincipled", {
        "Base Color": c, "Roughness": .9, "Normal": bump.outputs[0],
        "Specular IOR Level": .25}))
    return m


def leaf_material(name, a, b, transmission):
    m, n = new_material(name)
    rnd = n.add("ShaderNodeNewGeometry").outputs["Random Per Island"]
    c = n.mix(rnd, a, b)
    d = n.add("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": .7,
                                           "Specular IOR Level": .3})
    t = n.add("ShaderNodeBsdfTranslucent", {"Color": c})
    mx = n.add("ShaderNodeMixShader",
               {0: transmission, 1: d.outputs[0], 2: t.outputs[0]})
    finish(n, mx, haze=True)
    return m


# -------------------------------------------------------------------- geometry
def build_stele(col):
    prof = np.array(STELE["profile"], float)
    top_z, top_r = prof[0]
    path = np.vstack([[top_z, 0.0], prof, [[-STELE["buried"], prof[-1, 1]]]])
    rows = []
    for a, b in zip(path[:-1], path[1:]):
        k = max(2, int(np.linalg.norm(b - a) / STELE["step"]))
        rows.append(a + (b - a) * np.linspace(0, 1, k, endpoint=False)[:, None])
    rows = np.vstack(rows + [path[-1:]])
    rows[0, 1] = 1e-4
    seg = STELE["segments"]
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    Z, TH = np.repeat(rows[:, 0], seg), np.tile(th, len(rows))
    R = np.repeat(rows[:, 1], seg)
    cap = np.repeat(np.arange(len(rows)) < int(top_r / STELE["step"]), seg)

    # generic edge wear: a chamfer whose width varies around the rim
    rim = np.stack([np.cos(TH), np.sin(TH), np.zeros_like(TH)], 1)
    chip = (.0035 + .050 * smoothstep(.10, .55, fbm(rim * 2.1 + 5.2, 5))
            + .007 * smoothstep(0, .6, fbm(rim * 9 + 1.7, 3)))
    e = np.where(cap, top_r - R, top_z - Z)
    cut = np.clip(chip - e, 0, None) / 2
    fresh = smoothstep(0, .004, cut) * smoothstep(.010, .020, chip)
    R0, Z0 = R.copy(), Z.copy()
    R = np.where(cap, R0 - 0 * cut, R0) - cut
    Z = Z0 - cut
    P = np.stack([R * np.cos(TH), R * np.sin(TH), Z], 1)

    N = np.stack([np.cos(TH), np.sin(TH), np.zeros_like(TH)], 1)
    N[cap] = (0, 0, 1)
    broken = cut > 0
    N[broken] = N[broken] * 0 + np.stack(
        [np.cos(TH), np.sin(TH), np.ones_like(TH)], 1)[broken] / math.sqrt(2)

    low = fbm(P * 7 + 3.1, 4) * .0042
    mid = fbm(P * 38, 5, .55) * .0019
    cluster = smoothstep(-.05, .40, fbm(P * 8 + 40.0, 3))
    pits = (smoothstep(.30, .70, fbm(P * 95 + 9.0, 3)) * .0016
            + smoothstep(.34, .70, fbm(P * 40 + 3.0, 5, .6)) * .0040) * cluster
    scars = smoothstep(.22, .50, fbm(P * 10 + 21.0, 6, .55)) * .0060
    rough_break = fresh * fbm(P * 55 + 2, 5, .6) * .006
    disp = low + mid - pits - scars + rough_break
    P += N * disp[:, None]

    obj = make_object("Stele_PLACEHOLDER", P, ring_grid_faces(len(rows), seg),
                      col, marble_material())
    add_attribute(obj, "cavity",
                  np.clip(pits / .0032 * .8 + scars / .0065 * .45, 0, 1))
    add_attribute(obj, "fresh", np.clip(fresh - pits / .0032, 0, 1))
    add_attribute(obj, "soil", np.clip(
        1 - smoothstep(-.01, .13, P[:, 2] + .07 * fbm(P * 14, 5)), 0, 1))
    obj["note"] = "Placeholder form without inscription; awaiting references"
    return obj


def terrain_height(xy):
    r = np.linalg.norm(xy, axis=1)
    p = np.column_stack([xy, np.zeros(len(xy))])
    near = (fbm(p * 1.1 + .5, 5) * .035 * smoothstep(.15, 1.2, r)
            + fbm(p * 9, 4) * .010)
    mid = fbm(p * .035 + 4.4, 5) * 2.2 * smoothstep(10, 120, r)
    # ground falls away gently, then ranges of hills rise
    fall = -9 * smoothstep(20, 380, r)
    hills = (np.clip(fbm(p * .00115 + 2.6, 8, .5, True) + .32, 0, None) * 150
             * smoothstep(700, 2900, r))
    far = (np.clip(fbm(p * .00042 + 8.1, 7, .5, True) + .45, 0, None) * 620
           * smoothstep(3600, 8500, r))
    return near + mid + fall + hills + far


def build_terrain(col):
    seg = 900
    r = np.concatenate([[.001], np.geomspace(.05, 600, 260, endpoint=False),
                        np.geomspace(600, 11000, 380)])
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    R, TH = np.repeat(r, seg), np.tile(th, len(r))
    xy = np.stack([R * np.cos(TH), R * np.sin(TH)], 1)
    v = np.column_stack([xy, terrain_height(xy)])
    return make_object("Terrain", v, ring_grid_faces(len(r), seg)[:, ::-1],
                       col, ground_material())


def scatter(rng, meshes, name, xy, scale, col, sink=0.0, squash=None):
    z = terrain_height(xy)
    for i, ((x, y), h, s) in enumerate(zip(xy, z, scale)):
        o = bpy.data.objects.new(f"{name}.{i:04d}", meshes[rng.integers(len(meshes))])
        o.location = (x, y, h - sink * s)
        o.rotation_euler = (rng.normal(0, .12), rng.normal(0, .12),
                            rng.uniform(0, 2 * math.pi))
        o.scale = (s, s, s * (squash or 1))
        col.objects.link(o)


def polar_points(rng, count, rmin, rmax, power=1.0, front=None):
    r = rmin * (rmax / rmin) ** (rng.uniform(size=count) ** power)
    a = (rng.uniform(0, 2 * np.pi, count) if front is None
         else math.pi / 2 + rng.uniform(-front, front, count))
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def clear_of_camera(xy, margin=.25):
    """Drop points inside the wedge that the camera sweeps through."""
    r = np.linalg.norm(xy, axis=1)
    a = np.degrees(np.arctan2(xy[:, 0], -xy[:, 1]))
    return ~((np.abs(a) < ORBIT_DEG / 2 + 13) & (r > .55) & (r < DOLLY[0] + 1.5))


def build_scatter(col):
    rng = np.random.default_rng(42)
    # stones -------------------------------------------------------------
    smat, stones = stone_material(), []
    for k in range(9):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=1)
        o = bpy.context.object
        v = np.empty(len(o.data.vertices) * 3)
        o.data.vertices.foreach_get("co", v)
        v = v.reshape(-1, 3)
        # planar cuts give angular, fractured faces
        for _ in range(11):
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            over = np.clip(v @ d - rng.uniform(.5, .85), 0, None)
            v -= over[:, None] * d
        v *= 1 + .07 * fbm(v * 2.2 + k * 11, 5)[:, None]
        v *= rng.uniform((.8, .6, .45), (1.2, 1.0, .75))
        o.data.vertices.foreach_set("co", v.ravel())
        o.data.polygons.foreach_set("use_smooth", np.ones(len(o.data.polygons), bool))
        o.data.materials.append(smat)
        o.data.name = f"stone_{k}"
        stones.append(o.data)
        bpy.data.objects.remove(o)
    xy = polar_points(rng, 2600, .19, 14, .85)
    scatter(rng, stones, "Pebble", xy, rng.lognormal(-5.0, .5, len(xy)), col, .15)
    xy = polar_points(rng, 520, .5, 50, .8)
    xy = xy[clear_of_camera(xy)]
    scatter(rng, stones, "Stone", xy, np.clip(rng.lognormal(-3.1, .6, len(xy)), 0, .16),
            col, .25)

    # dry grass ------------------------------------------------------------
    gmat = leaf_material("Dry grass", (.50, .36, .17), (.33, .27, .12), .35)
    tufts = []
    for k in range(7):
        V, F = [], []
        for _ in range(70):
            a, lean = rng.uniform(0, 2 * np.pi), rng.uniform(.1, .95)
            root = rng.normal(0, .016, 2)
            L, w = rng.uniform(.03, .15), rng.uniform(.0007, .0015)
            d, s = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
            base = len(V)
            for j, t in enumerate(np.linspace(0, 1, 6)):
                c = root + d * L * lean * t ** 1.8
                z = L * t * (1 - .32 * lean * t)
                for side in (-1, 1):
                    V.append((*(c + s * side * w * (1 - .9 * t)), z))
                if j:
                    q = base + 2 * j
                    F.append((q - 2, q - 1, q + 1, q))
        o = make_object(f"tuft_{k}", V, F, None, gmat)
        tufts.append(o.data)
        bpy.data.objects.remove(o)
    xy = polar_points(rng, 8000, .24, 70, .62)
    clump = fbm(np.column_stack([xy * .9, np.zeros(len(xy))]), 3)
    xy = xy[(clump > -.02) & clear_of_camera(xy)]
    scatter(rng, tufts, "Grass", xy, np.clip(rng.lognormal(-.45, .35, len(xy)), .3, 1.3), col, .01)
    # short growth in front, low enough never to cover the stele
    xy = polar_points(rng, 260, .2, 3.0)
    scatter(rng, tufts, "GrassLow", xy, rng.uniform(.16, .34, len(xy)), col, .01)

    # maquis shrubs and low garrigue --------------------------------------------------------
    bmat = leaf_material("Maquis", (.075, .10, .035), (.17, .18, .075), .25)
    shrubs = []
    for k in range(4):
        n = 9000
        d = rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        d[:, 2] = np.abs(d[:, 2])
        shape = .72 + .38 * fbm(d * 2.4 + 13 * k, 4)
        c = d * (shape * rng.uniform(.55, 1, n) ** .5)[:, None] * (1, 1, .8)
        u = rng.normal(size=(n, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        w = np.cross(u, rng.normal(size=(n, 3)))
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        l = rng.uniform(.022, .045, n)[:, None]
        V = np.stack([c - u * l, c + w * l * .35, c + u * l, c - w * l * .35], 1)
        o = make_object(f"shrub_{k}", V.reshape(-1, 3),
                        np.arange(4 * n).reshape(-1, 4), None, bmat, False)
        shrubs.append(o.data)
        bpy.data.objects.remove(o)
    xy = polar_points(rng, 1500, 2.6, 60, .75, front=1.1)
    clump = fbm(np.column_stack([xy * .35 + 9, np.zeros(len(xy))]), 4)
    xy = xy[(clump > .0) & clear_of_camera(xy)]
    scatter(rng, shrubs, "Garrigue", xy,
            np.clip(rng.lognormal(-1.95, .40, len(xy)), .06, .34), col, .10)
    xy = polar_points(rng, 1500, 14, 900, .80, front=1.0)
    clump = fbm(np.column_stack([xy * .05, np.zeros(len(xy))]), 3)
    xy = xy[clump > .05]
    scatter(rng, shrubs, "Shrub", xy, np.clip(rng.lognormal(-.45, .55, len(xy)), .2, 2.4),
            col, .08)


# --------------------------------------------------------------- light, camera
def build_world(scene):
    w = bpy.data.worlds.new("Late afternoon sky")
    scene.world = w
    w.use_nodes = True
    w.node_tree.nodes.clear()
    n = Nodes(w.node_tree)
    sky = n.add("ShaderNodeTexSky")
    kinds = [i.identifier for i in
             sky.bl_rna.properties["sky_type"].enum_items]
    sky.sky_type = next(k for k in ("MULTIPLE_SCATTERING", "NISHITA") if k in kinds)
    sky.sun_disc = True
    sky.sun_size = math.radians(.545)
    sky.sun_elevation = SUN_ELEVATION
    sky.sun_rotation = SUN_AZIMUTH
    sky.altitude = 60
    for prop, val in (("aerosol_density", 1.7), ("dust_density", 1.7),
                      ("air_density", 1.0), ("ozone_density", 1.0)):
        if hasattr(sky, prop):
            setattr(sky, prop, val)
    bg = n.add("ShaderNodeBackground", {"Color": sky.outputs[0], "Strength": 1.0})
    n.add("ShaderNodeOutputWorld", {"Surface": bg.outputs[0]})


def fcurves_of(obj):
    act = obj.animation_data.action
    if hasattr(act, "fcurves"):
        return act.fcurves
    from bpy_extras import anim_utils
    return anim_utils.action_get_channelbag_for_slot(
        act, obj.animation_data.action_slot).fcurves


def new_camera(name, col, focus):
    data = bpy.data.cameras.new(name)
    data.lens, data.sensor_width = 50, 36
    data.clip_end = 20000
    data.clip_start = .02
    data.dof.use_dof = True
    data.dof.focus_object = focus
    data.dof.aperture_fstop = FSTOP
    data.dof.aperture_blades = 9
    cam = bpy.data.objects.new(name, data)
    col.objects.link(cam)
    return cam


def build_camera(scene, col):
    rig = bpy.data.objects.new("CameraRig (orbit)", None)
    rig.location = (0, 0, TARGET_Z)
    rig.empty_display_size = .1
    aim = bpy.data.objects.new("Aim", None)
    aim.location = (0, 0, TARGET_Z)
    focus = bpy.data.objects.new("Focus (front face)", None)
    focus.parent = rig
    focus.location = (0, -.13, 0)
    for o in (rig, aim, focus):
        col.objects.link(o)
    cam = new_camera("Camera", col, focus)
    cam.parent = rig
    con = cam.constraints.new("TRACK_TO")
    con.target, con.track_axis, con.up_axis = aim, "TRACK_NEGATIVE_Z", "UP_Y"
    half = math.radians(ORBIT_DEG / 2)
    for f, ang, d in ((1, -half, DOLLY[0]), (FRAMES, half, DOLLY[1])):
        rig.rotation_euler.z = ang
        rig.keyframe_insert("rotation_euler", index=2, frame=f)
        cam.location = (0, -d, CAMERA_RISE)
        cam.keyframe_insert("location", index=1, frame=f)
    for o in (rig, cam):
        for fc in fcurves_of(o):
            for k in fc.keyframe_points:
                k.interpolation = "SINE"
                k.easing = "EASE_IN_OUT"
    scene.camera = cam

    # extra still camera: low, close, across the light
    f2 = bpy.data.objects.new("Focus detail", None)
    f2.location = (-.05, -.10, .50)
    col.objects.link(f2)
    c2 = new_camera("Camera_detail", col, f2)
    c2.location = (.75, -.92, .80)
    c2.rotation_euler = (Vector((0, 0, .47)) - c2.location).to_track_quat(
        "-Z", "Y").to_euler()
    return cam, c2


# ---------------------------------------------------------------------- set-up
def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.preferences.addon_enable(module="cycles")
    s = bpy.context.scene
    s.name = "Seikilos"
    s.unit_settings.system = "METRIC"
    cols = {}
    for name in ("Stele", "Environment", "Scatter", "Cameras"):
        cols[name] = bpy.data.collections.new(name)
        s.collection.children.link(cols[name])
    build_stele(cols["Stele"])
    build_terrain(cols["Environment"])
    build_scatter(cols["Scatter"])
    build_world(s)
    build_camera(s, cols["Cameras"])

    s.render.engine = "CYCLES"
    s.render.fps = FPS
    s.frame_start, s.frame_end = 1, FRAMES
    s.render.resolution_x, s.render.resolution_y = 3840, 2160
    s.render.resolution_percentage = 100
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - Medium High Contrast"
    s.view_settings.exposure = EXPOSURE
    c = s.cycles
    c.samples, c.use_adaptive_sampling, c.adaptive_threshold = 256, True, .015
    c.use_denoising, c.denoiser = True, "OPENIMAGEDENOISE"
    c.max_bounces, c.diffuse_bounces, c.transparent_max_bounces = 8, 4, 8
    c.sample_clamp_indirect = 8
    s.render.use_persistent_data = True
    s.render.use_motion_blur = True
    s.render.motion_blur_shutter = .5
    return s


def render_still(s, path, camera, frame, samples, width):
    s.camera = bpy.data.objects[camera]
    s.frame_set(frame)
    s.cycles.samples = samples
    s.render.resolution_x, s.render.resolution_y = width, width * 9 // 16
    s.render.image_settings.file_format = "PNG"
    s.render.filepath = path
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"RENDERED {path} {width}px {samples}spp {time.time() - t:.0f}s", flush=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else (
        [] if bpy.app.binary_path else sys.argv[1:])
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--render", default="none", choices=["none", "previews", "final"])
    ap.add_argument("--approved", action="store_true")
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    if a.render == "final" and not a.approved:
        sys.exit("Final render is locked: previews must be approved (--approved).")
    out = os.path.abspath(a.out)
    print("Blender", bpy.app.version_string)
    s = build()
    bpy.ops.wm.save_as_mainfile(
        filepath=os.path.join(out, "seikilos.blend"), compress=True)
    if a.render == "previews":
        s.render.use_motion_blur = False   # stills
        os.makedirs(os.path.join(out, "previews"), exist_ok=True)
        for name, cam, f in (("1_opening", "Camera", 1),
                             ("2_closing", "Camera", FRAMES),
                             ("3_detail", "Camera_detail", 1)):
            render_still(s, os.path.join(out, "previews", f"preview_{name}{a.tag}.png"),
                         cam, f, a.samples, a.width)
    elif a.render == "final":
        # PNG sequence: resumable, and encoded to video afterwards
        s.render.use_overwrite = False
        s.render.image_settings.file_format = "PNG"
        s.render.filepath = os.path.join(out, "frames", "seikilos_")
        bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
