"""
Seikilos stele - procedural Blender scene, version 2.

Run with an installed Blender:
    blender -b -P seikilos_scene_v2.py -- --render previews
or with the official `bpy` module:
    python seikilos_scene_v2.py --render previews

--render none | stills | animatic | final      (final refuses to run without --approved)

THE STELE (Nationalmuseet, Copenhagen, inv. 14897)
Silhouette, moulding, breaks, veins and every carved stroke were measured on
the reference photograph "Seikilos epitaph 04.jpg" (Artem.G, CC BY-SA 4.0).
The strokes are listed in inscription.py. The sides and back are not visible in
any reference; they carry plain stone, not invented text. See REPORT_V2.md.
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
sys.path.insert(0, HERE)
import inscription  # noqa: E402  traced strokes

# ----------------------------------------------------------------- parameters
STELE = {
    # The photographs contain no scale. 0.61 m is an assumed overall height;
    # everything else follows from the measured proportions.
    "height": 0.61,
    "photo_height": 575.0,           # same height in tracing units (mm)
    # measured silhouette, tracing units: (height, radius)
    "profile": [(0, 101.7), (150, 97.0), (300, 92.1), (440, 87.8), (480, 86.4),
                (494, 86.3), (501, 86.8), (508, 88.4), (515, 91.2), (522, 93.0),
                (527, 93.0), (531, 92.5), (536, 95.0), (542, 97.2), (549.5, 97.9),
                (556, 96.6), (562, 93.4), (567, 88.8), (571, 82.5), (575, 73.0)],
    "groove": (2.0, 0.95),           # letters: width, depth
    "groove_notation": (1.35, 0.62),
    "front_step_deg": 0.21, "back_step_deg": 1.2, "row_step": 0.36,
}
SUN_ELEVATION = math.radians(15)   # late afternoon
SUN_AZIMUTH = math.radians(229)    # clockwise from +Y; rakes the front face
HAZE_LENGTH = 9500.0               # e-folding distance of aerial haze, m
HAZE_NEAR = (0.84, 0.72, 0.56)     # warm valley haze
HAZE_FAR = (0.50, 0.62, 0.82)      # blue scattering on the far ranges
EXPOSURE = -3.65

FPS, SECONDS = 24, 12
FRAMES = FPS * SECONDS
# second, orbit deg, distance from axis m, camera height m, aim height m, f-stop
SHOT = [
    (0.0, -20.0, 4.70, 0.20, 0.40, 2.8),    # establishing, slightly low
    (4.0, -15.0, 2.05, 0.30, 0.325, 3.2),   # end of approach
    (8.0,   3.0, 1.26, 0.38, 0.320, 5.0),   # orbit has revealed the text
    (12.0,  5.0, 0.44, 0.315, 0.264, 11.0), # musical notation, lines 6 and 7
]
FOCUS_RADIUS = 0.099               # front face, measured from the axis
WIND = 0.17                        # strongest grass sway, radians
RUINS = [("arches", 57.0, 88.0, 9.0), ("columns", 19.0, 62.0, 5.0),
         ("columns", -13.0, 78.0, 5.0)]      # kind, x, y, height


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
    mesh.from_pydata(np.asarray(verts).tolist(), [],
                     faces.tolist() if isinstance(faces, np.ndarray) else list(faces))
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
    m, n = new_material("Seikilos marble")
    co = n.add("ShaderNodeTexCoord").outputs["Object"]
    fresh, groove, soil = n.attr("fresh"), n.attr("groove"), n.attr("soil")
    k = STELE["photo_height"] / STELE["height"]

    # procedural stone for everything the photograph does not show
    body = n.mix(n.ramp(n.noise(co, 7, 8), .35, .68), (.335, .328, .318), (.26, .254, .246))
    st = n.add("ShaderNodeMapping", {"Vector": co, "Scale": (1, 1, .10)}).outputs[0]
    band = n.ramp(n.noise(st, 14, 5, .55, .8), .56, .70)
    body = n.mix(n.math("MULTIPLY", band, .55), body, (.20, .19, .185))

    # measured colour of the visible face, projected round the shaft
    xyz = n.add("ShaderNodeSeparateXYZ", {"Vector": co})
    ang = n.math("ARCTAN2", xyz.outputs[0], n.math("MULTIPLY", xyz.outputs[1], -1.0))
    u = n.math("ADD", n.math("DIVIDE", ang, math.radians(168)), .5)
    v = n.math("DIVIDE", n.math("MULTIPLY", xyz.outputs[2], k), 610.0)
    img = bpy.data.images.load(os.path.join(HERE, "marble_colour.png"))
    img.pack()
    tex = n.add("ShaderNodeTexImage", {
        "Vector": n.add("ShaderNodeCombineXYZ", {"X": u, "Y": v}).outputs[0]},
        extension="CLIP")
    tex.image = img
    # irregular transition, so the edge of the photographed area never shows
    ragged = n.math("ADD", tex.outputs["Alpha"], n.math("MULTIPLY", n.math(
        "SUBTRACT", n.noise(co, 26, 6, .6), .5), 1.1))
    known = n.math("MULTIPLY", n.ramp(ragged, .15, .85),
                   n.ramp(tex.outputs["Alpha"], .0, .25))
    body = n.mix(known, body, tex.outputs["Color"])

    # crystalline mottling at grain scale
    mott = n.noise(co, 330, 4, .7)
    body = n.mix(n.math("MULTIPLY", n.ramp(mott, .40, .68), .35), body, (.20, .194, .185))
    stain = n.ramp(n.noise(co, 19, 8, .65), .50, .75)
    body = n.mix(n.math("MULTIPLY", stain, .09), body, (.29, .22, .15))
    body = n.mix(n.math("MULTIPLY", groove, .42), body, (.15, .12, .09))
    body = n.mix(n.math("MULTIPLY", fresh, .55), body, (.50, .49, .475))
    body = n.mix(n.math("MULTIPLY", soil, .55), body, (.20, .145, .095))

    fine = n.noise(co, 900, 3, .6)
    h = n.math("ADD", n.math("MULTIPLY", n.noise(co, 210, 6, .62), .5),
               n.math("MULTIPLY", fine, .30))
    sugar = n.add("ShaderNodeTexVoronoi", {"Vector": co, "Scale": 1300})
    h = n.math("ADD", h, n.math("MULTIPLY", n.math(
        "MULTIPLY", sugar.outputs["Distance"], fresh), .6))
    bump = n.add("ShaderNodeBump", {"Height": h, "Strength": .40, "Distance": .0007})
    rough = n.math("ADD", .46, n.math("MULTIPLY", n.noise(co, 24), .30), True)
    tone = n.add("ShaderNodeSeparateColor", {"Color": sugar.outputs["Color"]})
    glint = n.math("GREATER_THAN", tone.outputs[0], .92)
    rough = n.math("SUBTRACT", rough, n.math("MULTIPLY", glint, .10), True)
    b = n.add("ShaderNodeBsdfPrincipled", {
        "Base Color": body, "Roughness": rough, "IOR": 1.5,
        "Normal": bump.outputs[0],
        "Subsurface Weight": .22, "Subsurface Radius": (1.0, .80, .62),
        "Subsurface Scale": .0022})
    finish(n, b)
    return m


def ground_material():
    m, n = new_material("Dry earth and hills")
    co = n.add("ShaderNodeTexCoord").outputs["Object"]
    dist = n.add("ShaderNodeCameraData").outputs["View Distance"]
    c = n.mix(n.ramp(n.noise(co, 1.7, 9, .6), .35, .65),
              (.17, .12, .075), (.27, .205, .13))
    c = n.mix(n.math("MULTIPLY", n.ramp(n.noise(co, 38, 6, .7), .5, .66), .5),
              c, (.20, .135, .085))
    c = n.mix(n.math("MULTIPLY", n.ramp(n.noise(co, .55, 11, .72), .42, .56), .85),
              c, (.135, .14, .055))
    # distant slopes: maquis over pale limestone
    slope = n.mix(n.ramp(n.noise(co, .035, 14, .78), .44, .54),
                  (.20, .185, .09), (.065, .085, .035))
    fields = n.add("ShaderNodeTexVoronoi", {"Vector": co, "Scale": .0045})
    tone = n.add("ShaderNodeSeparateColor", {"Color": fields.outputs["Color"]})
    plots = n.mix(tone.outputs[0], (.24, .20, .095), (.075, .105, .04))
    slope = n.mix(n.math("MULTIPLY", n.ramp(dist, 500, 1100), .6), slope, plots)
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
def carve(theta, rows, radius_at):
    """Rasterise the traced strokes to groove depth on the (row, angle) grid."""
    depth = np.zeros((len(rows), len(theta)))
    for s in inscription.STROKES:
        w, d = STELE["groove"] if s["kind"] == "letter" else STELE["groove_notation"]
        w *= s["w"]
        if s["certainty"] == "uncertain":
            d *= .6
        for (a0, z0), (a1, z1) in zip(s["pts"][:-1], s["pts"][1:]):
            mm = math.radians(1) * radius_at((z0 + z1) / 2)     # mm per degree
            pad = w / 2 + .2
            i0, i1 = np.searchsorted(rows, (min(z0, z1) - pad, max(z0, z1) + pad))
            j0, j1 = np.searchsorted(theta, (min(a0, a1) - pad / mm, max(a0, a1) + pad / mm))
            if i0 >= i1 or j0 >= j1:
                continue
            X, Z = np.meshgrid((theta[j0:j1] - a0) * mm, rows[i0:i1] - z0)
            bx, bz = (a1 - a0) * mm, z1 - z0
            t = np.clip((X * bx + Z * bz) / max(bx * bx + bz * bz, 1e-9), 0, 1)
            dist = np.hypot(X - t * bx, Z - t * bz)
            cut = d * np.clip(1 - dist / (w / 2), 0, 1) ** .85     # V section
            np.maximum(depth[i0:i1, j0:j1], cut, out=depth[i0:i1, j0:j1])
    return depth


def polyline_distance(T, Z, pts, mm):
    out = np.full(T.shape, 1e9)
    for (a0, z0), (a1, z1) in zip(pts[:-1], pts[1:]):
        X, Y, bx, bz = (T - a0) * mm, Z - z0, (a1 - a0) * mm, z1 - z0
        t = np.clip((X * bx + Y * bz) / (bx * bx + bz * bz), 0, 1)
        out = np.minimum(out, np.hypot(X - t * bx, Y - t * bz))
    return out


def build_stele(col):
    """Lathe of the measured profile, then breaks, chips and incised strokes.

    Works in tracing units (mm of the photograph) and degrees; 0 deg faces -Y.
    """
    k = STELE["height"] / STELE["photo_height"]          # units -> metres
    pz, pr = np.array(STELE["profile"], float).T
    top = pz[-1]
    radius_at = lambda z: np.interp(z, pz, pr)
    fs, bs = STELE["front_step_deg"], STELE["back_step_deg"]
    theta = np.concatenate([np.arange(-78, 78, fs), np.arange(78, 282, bs)])
    rows = np.append(np.arange(-3, top, STELE["row_step"]), top)
    T, Z = np.meshgrid(theta, rows)
    T = np.where(T > 180, T - 360, T)
    R = radius_at(np.clip(Z, 0, top))
    rad = np.radians(T)

    def noise(freq, octaves=5, gain=.5, seed=0., ridged=False):
        p = np.stack([R * np.sin(rad), -R * np.cos(rad), Z], -1).reshape(-1, 3)
        return fbm(p * freq + seed, octaves, gain, ridged).reshape(T.shape)

    n1, n2, n3 = noise(.022, 5, .5, 3.1), noise(.11, 5, .55, 9.0), noise(.42, 3, .6, 5.0)
    # hand-finished shaft: nearly true, very slightly uneven
    R = R + n1 * .75 + n2 * .16
    # soft wear of the moulding
    R = R - smoothstep(500, 540, Z) * (np.abs(n1) * 1.6 + np.clip(n2, 0, 1) * .9)

    # --- breaks of the crowning moulding -----------------------------------
    edge = 1.7 * n1 / .5 + n2 * 3
    Tb = T + 7 * n1 + 3.5 * n2
    low = np.interp(Tb, [-26, -21, -17, -8, -3, 4, 11, 16, 20, 24],
                    [585, 540, 509, 509, 503, 500, 501, 512, 524, 548]) + 2.2 * edge
    front = smoothstep(-1.5, 3.5, Z - low) * (np.abs(T) < 36)
    facet = noise(.045, 4, .5, 12.0, True)
    bite = (86.0 - 6.0 * smoothstep(0, 45, Z - low) + 3.8 * facet + .9 * n2 + .45 * n3
            + 5 * smoothstep(12, 24, np.abs(Tb + 1)))
    R = np.where(front > 0, R * (1 - front) + np.minimum(R, bite) * front, R)
    # right of the break the upper roll is sheared off along a sloping plane
    side = (smoothstep(17, 24, T) * (1 - smoothstep(59, 66, T + 2 * edge))
            * smoothstep(514, 524, Z + 3 * n1))
    plane = (np.interp(Z, [508, 520, 533, 545, 575], [89.2, 91.4, 92.4, 88.5, 74.0])
             + (2.4 * facet + .9 * n2 + .4 * n3) * smoothstep(528, 540, Z) + .8 * n1)
    sheared = side * smoothstep(0, 1.2, R - plane)
    R = R * (1 - side) + np.minimum(R, plane) * side

    # --- smaller losses on the shaft ----------------------------------------
    mm = math.radians(1) * 92
    chip = np.zeros(T.shape)
    for a, z, ra, rz, tilt, d in ((-.5, 364, 4.6, 7.5, -.45, 2.2), (4.2, 355, 3.6, 5.0, -.3, 1.5),
                                  (11.8, 327, 5.6, 8.8, 0, 2.6), (18.2, 317, 5.0, 7.5, .2, 2.3),
                                  (-15, 228, 3.0, 4.0, .4, .9)):
        X, Y = (T - a) * mm, Z - z
        q = np.hypot((X - tilt * Y) / (ra * mm), Y / rz) + .8 * n2 + .7 * n1
        chip = np.maximum(chip, d * smoothstep(1.05, .55, q) * (1 + .55 * n3))
    # shallow light scratches above line 1 and through line 10
    arcs = [[(-22, 464), (-12, 470), (0, 474), (11, 477.5), (17, 476)],
            [(-6, 471), (17, 474.5), (38, 473), (52, 475), (60, 476.5)]]
    scratch = np.zeros(T.shape)
    for a in arcs:
        scratch = np.maximum(scratch, smoothstep(2.6, .4, polyline_distance(T, Z, a, 86 * math.radians(1)) - 1.6 * n3))
    peck = smoothstep(1, .5, np.hypot((T + .5) / 4.5, (Z - 459) / 9) + .8 * n3) * smoothstep(.05, .3, n3)
    scratch = np.maximum(scratch, peck)
    line = smoothstep(.55, .1, polyline_distance(T, Z, [(-20.2, 117), (-20.6, 95), (-20.3, 70)], mm))
    R = R - chip - .32 * scratch - .30 * line

    # --- inscription ----------------------------------------------------------
    depth = carve(theta, rows, radius_at)
    wear = np.clip(.92 + .22 * n1 / .5, .62, 1.05)
    depth *= wear * (1 - smoothstep(.35, 1.4, chip)) * (1 - front)
    R = R - depth
    # worn lower arris
    foot = np.clip(3.2 + 5.5 * np.clip(noise(.05, 4, .5, 30.0), -.4, 1), .8, 9)
    R = R - np.clip(foot - Z, 0, None) * .55

    fresh = np.clip(np.maximum.reduce([front, .8 * sheared, smoothstep(.3, 1.2, chip), .75 * scratch]), 0, 1)
    dip = np.interp(T, [-60, -25, 0, 14, 26, 42, 58, 66], [0, -3, -10, -9, -2, 1, -7, 0])
    lift = smoothstep(540, top, Z)
    Zw = Z + lift * (dip + 3 * n2)

    seg = len(theta)
    P = [np.stack([R * np.sin(rad), -R * np.cos(rad), Zw], -1).reshape(-1, 3)]
    F, G = [fresh.ravel()], [(depth / STELE["groove"][1]).ravel()]
    # top surface: uneven, with the rough central cavity seen in the photographs
    t = np.linspace(0, 1, 170)[1:]
    ring_r = R[-1][None] * (1 - t[:, None]) + 1e-3
    X, Y = ring_r * np.sin(rad[-1]), -ring_r * np.cos(rad[-1])
    q = np.stack([X, Y, np.zeros_like(X)], -1).reshape(-1, 3)
    rough = (fbm(q * .035 + 4, 6, .55) * 4 + fbm(q * .3, 4, .6) * .8).reshape(X.shape)
    hole = smoothstep(16, 9, np.hypot(X, Y) + 5 * fbm(q * .06 + 8, 3).reshape(X.shape))
    # rim relief dies away within a few centimetres of the edge
    fall = np.exp(-(t[:, None] * R[-1][None] / 16) ** 1.5)
    zt = (top - 2) + (Zw[-1][None] - top + 2) * fall
    zt = zt + rough * smoothstep(0, .08, t)[:, None] - 20 * hole
    P.append(np.stack([X, Y, zt], -1).reshape(-1, 3))
    F.append(np.full(X.size, .55)); G.append(np.zeros(X.size))
    P = np.vstack(P) * k
    obj = make_object("Seikilos stele", P,
                      ring_grid_faces(len(rows) + len(t), seg)[:, ::-1], col, marble_material())
    add_attribute(obj, "fresh", np.concatenate(F))
    add_attribute(obj, "groove", np.concatenate(G))
    add_attribute(obj, "soil", np.clip(1 - smoothstep(-.002, .016, P[:, 2]
                  + .012 * fbm(P * 45, 4)), 0, 1))
    obj["source"] = "Traced from Seikilos_epitaph_04.jpg (Artem.G, CC BY-SA 4.0)"
    obj["assumed_height_m"] = STELE["height"]
    return obj


def terrain_height(xy):
    """Hillside terrace above a broad river plain, mountains beyond."""
    r = np.linalg.norm(xy, axis=1)
    y = xy[:, 1]
    p = np.column_stack([xy, np.zeros(len(xy))])
    near = (fbm(p * 1.1 + .5, 5) * .035 * smoothstep(.15, 1.2, r)
            + fbm(p * 9, 4) * .010 * smoothstep(.10, .45, r))
    mid = fbm(p * .035 + 4.4, 5) * 2.4 * smoothstep(8, 90, r)
    # smooth start of the slope, zero at the stele
    down = 8 * (np.logaddexp(0, (y - 9) / 8) - np.logaddexp(0, -9 / 8))
    fall = -62 * (1 - np.exp(-.085 * down / 62))
    fall += fbm(p * .006 + 1.4, 5) * 14 * smoothstep(60, 300, r) * (
        1 - smoothstep(500, 1000, r))
    foot = (np.clip(fbm(p * .00055 + 2.6, 8, .5, True) + .30, 0, None) * 330
            * smoothstep(3800, 8200, r))
    far = (np.clip(fbm(p * .00019 + 8.1, 9, .5, True) + .50, 0, None) * 1500
           * smoothstep(9000, 17000, r))
    return near + mid + fall + foot + far


def build_terrain(col):
    seg = 840
    r = np.concatenate([[.001], np.geomspace(.05, 600, 230, endpoint=False),
                        np.geomspace(600, 24000, 330)])
    th = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    R, TH = np.repeat(r, seg), np.tile(th, len(r))
    xy = np.stack([R * np.cos(TH), R * np.sin(TH)], 1)
    v = np.column_stack([xy, terrain_height(xy)])
    return make_object("Terrain", v, ring_grid_faces(len(r), seg)[:, ::-1],
                       col, ground_material())


# ------------------------------------------------- instancing (geometry nodes)
def library(name, meshes):
    """Hidden collection that holds the source meshes of one scatter layer."""
    lib = bpy.data.collections.new("SRC " + name)
    root = bpy.data.collections["Sources"]
    root.children.link(lib)
    for i, me in enumerate(meshes):
        lib.objects.link(bpy.data.objects.new(f"{name}_src_{i:02d}", me))
    return lib


def scatter(rng, meshes, name, xy, scale, col, sink=0.0, sway=0.0, tilt=.12,
            lib=None):
    """One editable point object; geometry nodes instance the meshes on it."""
    k = len(xy)
    z = terrain_height(xy) - sink * scale
    pts = make_object(name, np.column_stack([xy, z]), [], col)
    at = pts.data.attributes
    rot = np.column_stack([rng.normal(0, tilt, (k, 2)), rng.uniform(0, 2 * np.pi, k)])
    at.new("rot", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", rot.ravel())
    at.new("scl", "FLOAT", "POINT").data.foreach_set("value", np.asarray(scale))
    at.new("var", "INT", "POINT").data.foreach_set(
        "value", rng.integers(len(meshes), size=k))

    g = bpy.data.node_groups.new("Scatter " + name, "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n = Nodes(g)
    geo = n.add("NodeGroupInput").outputs[0]

    def named(attr, kind, out):
        node = n.add("GeometryNodeInputNamedAttribute", data_type=kind)
        node.inputs["Name"].default_value = attr
        return node.outputs[out]

    src = n.add("GeometryNodeCollectionInfo", {
        "Collection": lib or library(name, meshes), "Separate Children": True,
        "Reset Children": True})
    rotation = named("rot", "FLOAT_VECTOR", 0)
    if sway:
        # gusts travel along +X; a second, faster noise adds flutter
        t = n.add("GeometryNodeInputSceneTime").outputs["Seconds"]
        pos = n.add("GeometryNodeInputPosition").outputs[0]
        def gust(scale_, speed):
            shift = n.add("ShaderNodeCombineXYZ", {"X": n.math("MULTIPLY", t, -speed)})
            v = n.add("ShaderNodeVectorMath", {0: pos, 1: shift.outputs[0]},
                      operation="ADD").outputs[0]
            return n.add("ShaderNodeTexNoise", {
                "Vector": v, "Scale": scale_, "Detail": 1.0}).outputs[0]
        slow = n.ramp(gust(.50, 1.1), .30, .72)
        quick = n.math("SUBTRACT", gust(1.7, .55), .5)
        lean = n.math("ADD", n.math("MULTIPLY", slow, sway),
                      n.math("MULTIPLY", quick, sway * .55))
        by = n.add("ShaderNodeCombineXYZ",
                   {"X": n.math("MULTIPLY", quick, sway * .6), "Y": lean})
        rr = n.add("FunctionNodeRotateRotation",
                   {0: rotation, 1: by.outputs[0]}, rotation_space="GLOBAL")
        rotation = rr.outputs[0]
    inst = n.add("GeometryNodeInstanceOnPoints", {
        "Points": geo, "Instance": src.outputs[0], "Pick Instance": True,
        "Instance Index": named("var", "INT", 0), "Rotation": rotation,
        "Scale": named("scl", "FLOAT", 0)})
    n.add("NodeGroupOutput", {0: inst.outputs[0]})
    pts.modifiers.new("Scatter", "NODES").node_group = g
    return pts


def polar_points(rng, count, rmin, rmax, power=1.0, front=None):
    r = rmin * (rmax / rmin) ** (rng.uniform(size=count) ** power)
    a = (rng.uniform(0, 2 * np.pi, count) if front is None
         else math.pi / 2 + rng.uniform(-front, front, count))
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def camera_track(samples=60):
    k = np.array(SHOT)
    t = np.linspace(0, SECONDS, samples)
    a = np.radians(np.interp(t, k[:, 0], k[:, 1]))
    d = np.interp(t, k[:, 0], k[:, 2])
    return np.stack([np.sin(a) * d, -np.cos(a) * d], 1)


def clear_of_camera(xy, body=.45, sight=.26):
    """Keep the lens and the sightline to the stele free of tall objects."""
    ok = np.ones(len(xy), bool)
    for c in camera_track():
        L = np.linalg.norm(c)
        u = c / L
        along = xy @ u
        across = np.abs(xy @ np.array([-u[1], u[0]]))
        ok &= ~((along > .1) & (along < L + .3) & (across < sight))
        ok &= np.linalg.norm(xy - c, axis=1) > body
    return ok


# ---------------------------------------------------------------- source meshes
def stone_meshes(rng, mat):
    out = []
    for k in range(9):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=1)
        o = bpy.context.object
        v = np.empty(len(o.data.vertices) * 3)
        o.data.vertices.foreach_get("co", v)
        v = v.reshape(-1, 3)
        for _ in range(11):                      # planar, fractured faces
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            over = np.clip(v @ d - rng.uniform(.5, .85), 0, None)
            v -= over[:, None] * d
        v *= 1 + .07 * fbm(v * 2.2 + k * 11, 5)[:, None]
        v *= rng.uniform((.8, .6, .45), (1.2, 1.0, .75))
        o.data.vertices.foreach_set("co", v.ravel())
        o.data.polygons.foreach_set("use_smooth", np.ones(len(o.data.polygons), bool))
        o.data.materials.append(mat)
        o.data.name = f"stone_{k}"
        out.append(o.data)
        bpy.data.objects.remove(o)
    return out


def take_mesh(o):
    me = o.data
    bpy.data.objects.remove(o)
    return me


def grass_meshes(rng, mat, count=7, blades=70, height=(.03, .15)):
    out = []
    for k in range(count):
        V, F = [], []
        for _ in range(blades):
            a, lean = rng.uniform(0, 2 * np.pi), rng.uniform(.1, .95)
            root = rng.normal(0, .018, 2)
            L, w = rng.uniform(*height), rng.uniform(.0007, .0016)
            d = np.array([np.cos(a), np.sin(a)])
            s = np.array([-d[1], d[0]])
            base = len(V)
            for j, t in enumerate(np.linspace(0, 1, 6)):
                c = root + d * L * lean * t ** 1.8
                z = L * t * (1 - .32 * lean * t)
                for side in (-1, 1):
                    V.append((*(c + s * side * w * (1 - .9 * t)), z))
                if j:
                    q = base + 2 * j
                    F.append((q - 2, q - 1, q + 1, q))
        out.append(take_mesh(make_object(f"tuft_{k}", V, F, None, mat)))
    return out


def leaf_quads(c, u, length, width, rng):
    """Rhombic leaves at centres c along unit vectors u."""
    w = np.cross(u, rng.normal(size=u.shape))
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    l = length[:, None]
    return np.stack([c - u * l, c + w * l * width, c + u * l, c - w * l * width],
                    1).reshape(-1, 3)


def shrub_meshes(rng, mat):
    out = []
    for k in range(4):
        n = 9000
        d = rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        d[:, 2] = np.abs(d[:, 2])
        shape = .72 + .38 * fbm(d * 2.4 + 13 * k, 4)
        c = d * (shape * rng.uniform(.55, 1, n) ** .5)[:, None] * (1, 1, .8)
        u = rng.normal(size=(n, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        V = leaf_quads(c, u, rng.uniform(.022, .045, n), .35, rng)
        out.append(take_mesh(make_object(
            f"shrub_{k}", V, np.arange(4 * n).reshape(-1, 4), None, mat, False)))
    return out


def olive_meshes(rng, bark, leaf, count=4):
    """Branching skeleton with gnarled tubes, leaves along the outer twigs."""
    out = []
    for k in range(count):
        V, F, twigs = [], [], []

        def grow(p, d, length, rad, depth):
            sides, rings = (11, 7) if depth < 2 else (6, 4)
            prev = None
            for j in range(rings):
                t = j / (rings - 1)
                if j:
                    d = d + rng.normal(0, .16 if depth else .10, 3)
                    d[2] += .03
                    d = d / np.linalg.norm(d)
                    p = p + d * length / (rings - 1)
                side = np.cross(d, (.3, .9, .2))
                side /= np.linalg.norm(side)
                up = np.cross(d, side)
                a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
                flare = 1 + (.75 * (1 - t) ** 3 if depth == 0 else 0)
                lump = 1 + (.22 * np.sin(3 * a + 2.2 * t + k) if depth < 2 else 0)
                q = rad * (1 - .32 * t) * flare * lump
                base = len(V)
                V.extend(p + np.outer(np.cos(a) * q, side) + np.outer(np.sin(a) * q, up))
                if prev is not None:
                    F.extend((prev + i, prev + (i + 1) % sides,
                              base + (i + 1) % sides, base + i) for i in range(sides))
                prev = base
                if depth >= 3:
                    twigs.append((p.copy(), d.copy()))
            if depth == 6:
                return
            for i in range(3 if depth in (0, 2, 4) else 2):
                a = rng.uniform(0, 2 * np.pi)
                out_ = np.array([np.cos(a), np.sin(a), rng.uniform(-.55, .35)])
                nd = d * .75 + out_ * rng.uniform(.55, .95)
                grow(p, nd / np.linalg.norm(nd), length * rng.uniform(.62, .82),
                     rad * .56, depth + 1)

        grow(np.array([0, 0, -.15]), np.array([rng.normal(0, .18), rng.normal(0, .18), 1.]),
             1.25, .19, 0)
        tw = np.array([t[0] for t in twigs])
        td = np.array([t[1] for t in twigs])
        n = 36000
        i = rng.integers(len(tw), size=n)
        u = td[i] * .8 + rng.normal(0, .6, (n, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        c = tw[i] + rng.normal(0, .17, (n, 3))
        L = leaf_quads(c, u, rng.uniform(.044, .074, n), .25, rng)
        nv, nf = len(V), len(F)
        faces = F + (np.arange(4 * n).reshape(-1, 4) + nv).tolist()
        o = make_object(f"olive_{k}", np.vstack([V, L]), faces, None, bark)
        o.data.materials.append(leaf)
        o.data.polygons.foreach_set("material_index",
                                    (np.arange(nf + n) >= nf).astype(np.int32))
        out.append(take_mesh(o))
    return out


# ------------------------------------------------------- ruins (artistic, generic)
def ruin_material():
    m, n = new_material("Ruin masonry")
    co = n.add("ShaderNodeTexCoord").outputs["Object"]
    c = n.mix(n.ramp(n.noise(co, .9, 8), .35, .65), (.33, .25, .165), (.17, .12, .08))
    brick = n.add("ShaderNodeTexBrick", {
        "Vector": n.add("ShaderNodeMapping", {
            "Vector": co, "Rotation": (math.pi / 2, 0, 0)}).outputs[0],
        "Scale": 1.0, "Mortar Size": .02, "Brick Width": .75, "Row Height": .34})
    c = n.mix(n.math("MULTIPLY", brick.outputs["Factor"], .55), c, (.12, .09, .06))
    bump = n.add("ShaderNodeBump", {"Height": n.noise(co, 5, 9, .65),
                                    "Strength": .8, "Distance": .12})
    finish(n, n.add("ShaderNodeBsdfPrincipled", {
        "Base Color": c, "Roughness": .95, "Normal": bump.outputs[0]}), haze=True)
    return m


def build_ruins(col):
    """Weathered arcade and column stumps. Not a survey of any monument."""
    rng, mat = np.random.default_rng(5), ruin_material()
    for i, (kind, x0, y0, H) in enumerate(RUINS):
        base = float(terrain_height(np.array([[x0, y0]]))[0]) - .4
        if kind == "arches":
            W, depth, bay = 19.0, 2.4, 6.0
            xs = np.linspace(-W / 2, W / 2, 260)
            p = np.column_stack([xs, np.zeros((len(xs), 2))])
            top = H * (.90 - .10 * np.abs(xs / W * 2) ** 2) + 1.6 * fbm(p * .55 + 3, 5)
            local = (xs + bay * 1.5) % bay - bay / 2
            half, spring = 2.0, H * .50
            opening = (np.abs(local) < half) & (np.abs(xs) < bay * 1.5)
            low = np.where(opening, spring + np.sqrt(np.clip(half**2 - local**2, 0, None)), -1)
            low = np.minimum(low, top - .5)
            nz, V, F = 40, [], []
            t = np.linspace(0, 1, nz)
            for side in (-1, 1):
                Z = low[:, None] + (top - low)[:, None] * t
                X = np.repeat(xs[:, None], nz, 1)
                q = np.column_stack([X.ravel(), np.full(X.size, side * 3.), Z.ravel()])
                Y = side * depth / 2 + .22 * fbm(q * .9, 5)
                V.append(np.column_stack([X.ravel(), Y, Z.ravel()]))
            V, m = np.vstack(V), len(xs) * nz
            idx = lambda a, b, s: s * m + a * nz + b
            for a in range(len(xs) - 1):
                for b in range(nz - 1):
                    F.append((idx(a, b, 0), idx(a + 1, b, 0), idx(a + 1, b + 1, 0), idx(a, b + 1, 0)))
                    F.append((idx(a, b, 1), idx(a, b + 1, 1), idx(a + 1, b + 1, 1), idx(a + 1, b, 1)))
                for b, fl in ((0, 1), (nz - 1, 0)):
                    q = (idx(a, b, 0), idx(a + 1, b, 0), idx(a + 1, b, 1), idx(a, b, 1))
                    F.append(q[::-1] if fl else q)
            for a in (0, len(xs) - 1):
                F.extend((idx(a, b, 0), idx(a, b + 1, 0), idx(a, b + 1, 1), idx(a, b, 1))
                         for b in range(nz - 1))
            o = make_object("Ruin_arches (artistic)", V, F, col, mat)
            o.location, o.rotation_euler.z = (x0, y0, base), math.radians(-24)
        else:
            for j in range(5):
                h = H * rng.choice([1.0, .82, .45, .22, .6])
                rows, seg = max(6, int(h / .12)), 48
                a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
                Z = np.linspace(0, h, rows)
                rad = .36 * (1 - .13 * Z / H)
                R = np.repeat(rad, seg) * (1 - .035 * np.abs(np.sin(np.tile(a, rows) * 10)))
                P = np.column_stack([R * np.cos(np.tile(a, rows)),
                                     R * np.sin(np.tile(a, rows)), np.repeat(Z, seg)])
                P[-seg:, 2] += .25 * fbm(P[-seg:] * 2.5 + j * 7, 3)
                P = np.vstack([P, [0, 0, h - .05]])
                F = ring_grid_faces(rows, seg)[:, ::-1].tolist()
                last = (rows - 1) * seg
                F += [(last + q, last + (q + 1) % seg, len(P) - 1) for q in range(seg)]
                x, y = x0 + (j - 2) * 2.5, y0 + (j - 2) * .7
                o = make_object(f"Ruin_column.{i}{j} (artistic)", P, F, col, mat)
                o.location = (x, y, float(terrain_height(np.array([[x, y]]))[0]) - .2)


# --------------------------------------------------------------------- planting
def ruins_visible(xy):
    a, d = np.arctan2(xy[:, 0], xy[:, 1]), np.linalg.norm(xy, axis=1)
    keep = np.ones(len(xy), bool)
    for _, x, y, _h in RUINS:
        keep &= ~((np.abs(a - math.atan2(x, y)) < .13) & (d < math.hypot(x, y) + 12))
    return keep


def build_scatter(col):
    rng = np.random.default_rng(42)
    stones = stone_meshes(rng, stone_material())
    lib = library("Stones", stones)
    xy = polar_points(rng, 2600, .19, 14, .85)
    scatter(rng, stones, "Pebbles", xy, rng.lognormal(-5.0, .5, len(xy)), col, .15, lib=lib)
    xy = polar_points(rng, 420, .5, 50, .8)
    xy = xy[clear_of_camera(xy)]
    scatter(rng, stones, "Stones", xy,
            np.clip(rng.lognormal(-3.1, .6, len(xy)), 0, .22), col, .25, lib=lib)

    gold = leaf_material("Dry grass", (.46, .35, .17), (.29, .26, .11), .35)
    green = leaf_material("Green grass", (.20, .24, .07), (.32, .31, .12), .40)
    dry, fresh = grass_meshes(rng, gold), grass_meshes(rng, green, 5, 80, (.03, .11))
    dlib, flib = library("DryGrass", dry), library("GreenGrass", fresh)

    def patches(xy, seed, cut_):
        q = np.column_stack([xy * .8 + seed, np.zeros(len(xy))])
        return xy[fbm(q, 3) > cut_]

    size = lambda k, m: np.clip(rng.lognormal(m, .35, k), .3, 1.5)
    xy = patches(polar_points(rng, 13000, .24, 75, .60), 0, -.05)
    xy = xy[clear_of_camera(xy)]
    scatter(rng, dry, "Grass dry", xy, size(len(xy), -.40), col, .01, WIND, lib=dlib)
    xy = patches(polar_points(rng, 16000, .22, 60, .62), 31, -.12)
    xy = xy[clear_of_camera(xy)]
    scatter(rng, fresh, "Grass green", xy, size(len(xy), -.25), col, .01, WIND * .8, lib=flib)
    # lower growth fills the lens corridor, so it does not read as a path
    for k, (meshes, lb, nm) in enumerate(((dry, dlib, 'dry'), (fresh, flib, 'green'))):
        xy = polar_points(rng, 26000, .30, 8, .52)
        xy = patches(xy, 31 * k, -.30)
        xy = xy[~clear_of_camera(xy, .45)]
        scatter(rng, meshes, f'Grass low {nm}', xy, rng.uniform(.28, .62, len(xy))
                * (.5 + .5 * smoothstep(.3, .8, np.linalg.norm(xy, axis=1))), col,
                .01, WIND * .7, lib=lb)
    # short turf everywhere, too low to hide the stele
    xy = polar_points(rng, 15000, .125, 7.5, .62)
    near = np.linalg.norm(xy, axis=1)
    scatter(rng, fresh, "Turf", xy, rng.uniform(.15, .36, len(xy))
            * (.45 + .55 * smoothstep(.15, .5, near)), col, .01,
            WIND * .5, lib=flib)

    shrubs = shrub_meshes(rng, leaf_material("Maquis", (.065, .095, .03),
                                             (.15, .17, .065), .25))
    slib = library("Maquis", shrubs)
    xy = polar_points(rng, 1500, 2.8, 60, .75, front=1.25)
    q = np.column_stack([xy * .35 + 9, np.zeros(len(xy))])
    xy = xy[(fbm(q, 4) > .03) & clear_of_camera(xy, 1.0, .6)]
    scatter(rng, shrubs, "Garrigue", xy,
            np.clip(rng.lognormal(-1.95, .40, len(xy)), .06, .34), col, .10, WIND * .12, lib=slib)
    xy = polar_points(rng, 2600, 14, 900, .8, front=1.15)
    q = np.column_stack([xy * .05, np.zeros(len(xy))])
    xy = xy[(fbm(q, 3) > .0) & ruins_visible(xy)]
    scatter(rng, shrubs, "Maquis", xy,
            np.clip(rng.lognormal(-.35, .5, len(xy)), .2, 2.0), col, .08, WIND * .08, lib=slib)

    # olives: loose groups on the terrace, groves on slope and plain ----------
    m, n = new_material("Olive bark")
    co = n.add("ShaderNodeTexCoord").outputs["Object"]
    c = n.mix(n.ramp(n.noise(co, 6, 8, .65), .35, .65), (.13, .105, .08), (.05, .04, .03))
    finish(n, n.add("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": .95}), True)
    olives = olive_meshes(rng, m, leaf_material("Olive leaves", (.13, .155, .075),
                                                (.30, .33, .22), .22))
    olib = library("Olives", olives)
    fixed = np.array([(-6.5, 15.5), (17.5, 13.0), (3.0, 31.0), (-15.5, 24.0),
                      (30.0, 24.0), (-3.5, 47.0), (41.0, 34.0)])
    xy = polar_points(rng, 420, 34, 420, .9, front=1.15)
    xy = xy[ruins_visible(xy)]
    xy = np.vstack([fixed, xy])
    scatter(rng, olives, "Olive trees", xy, rng.uniform(.75, 1.2, len(xy)), col, .0,
            WIND * .035, tilt=.05, lib=olib)
    g = np.stack(np.meshgrid(np.arange(-150, 150), np.arange(35, 260)), -1).reshape(-1, 2) * 11.
    g = g + rng.normal(0, 2.2, g.shape)
    q = np.column_stack([g * .0035 + 5, np.zeros(len(g))])
    g = g[(fbm(q, 4) > .10) & (np.abs(np.arctan2(g[:, 0], g[:, 1])) < 1.0)]
    scatter(rng, olives, "Olive groves", g, rng.uniform(.7, 1.15, len(g)), col, .0,
            0, tilt=.04, lib=olib)


def build_motes(col):
    """Sunlit dust drifting on a slow breeze; wraps inside a box."""
    rng = np.random.default_rng(9)
    m, n = new_material("Dust mote")
    c = n.add("ShaderNodeBsdfTranslucent", {"Color": (.95, .85, .68, 1)})
    d = n.add("ShaderNodeBsdfDiffuse", {"Color": (.95, .85, .68, 1)})
    finish(n, n.add("ShaderNodeMixShader", {0: .5, 1: c.outputs[0], 2: d.outputs[0]}))
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=1)
    src = bpy.context.object
    src.data.materials.append(m)
    lo, box = np.array([-2.6, -4.2, .03]), np.array([5.2, 7.0, 1.5])
    k = 900
    pts = make_object("Dust motes", rng.uniform(size=(k, 3)) * box + lo, [], col)
    at = pts.data.attributes
    at.new("vel", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", (
        np.array([.10, .02, .008]) + rng.normal(0, .018, (k, 3))).ravel())
    at.new("scl", "FLOAT", "POINT").data.foreach_set(
        "value", np.clip(rng.lognormal(-7.15, .35, k), .0003, .0014))
    lib = library("Motes", [take_mesh(src)])
    g = bpy.data.node_groups.new("Dust drift", "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n = Nodes(g)
    geo = n.add("NodeGroupInput").outputs[0]
    vel = n.add("GeometryNodeInputNamedAttribute", {"Name": "vel"}, data_type="FLOAT_VECTOR")
    scl = n.add("GeometryNodeInputNamedAttribute", {"Name": "scl"}, data_type="FLOAT")
    t = n.add("GeometryNodeInputSceneTime").outputs["Seconds"]
    step = n.add("ShaderNodeVectorMath", {0: vel.outputs[0], "Scale": t}, operation="SCALE")
    pos = n.add("ShaderNodeVectorMath", {
        0: n.add("GeometryNodeInputPosition").outputs[0], 1: step.outputs[0]}, operation="ADD")
    wrap = n.add("ShaderNodeVectorMath", {
        0: pos.outputs[0], 1: tuple(lo + box), 2: tuple(lo)}, operation="WRAP")
    sp = n.add("GeometryNodeSetPosition", {"Geometry": geo, "Position": wrap.outputs[0]})
    # nothing right in front of the lens
    cam = n.add("GeometryNodeObjectInfo", {"Object": bpy.data.objects["Camera"]},
                transform_space="RELATIVE")
    dist = n.add("ShaderNodeVectorMath", {
        0: n.add("GeometryNodeInputPosition").outputs[0], 1: cam.outputs["Location"]},
        operation="DISTANCE")
    # fade by size, so motes never pop in or out
    fade = n.ramp(dist.outputs["Value"], .35, .75)
    inst = n.add("GeometryNodeInstanceOnPoints", {
        "Points": sp.outputs[0],
        "Instance": n.add("GeometryNodeCollectionInfo", {"Collection": lib}).outputs[0],
        "Scale": n.math("MULTIPLY", scl.outputs[0], fade)})
    n.add("NodeGroupOutput", {0: inst.outputs[0]})
    pts.modifiers.new("Drift", "NODES").node_group = g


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
    way = n.add("ShaderNodeTexCoord").outputs["Generated"]
    xyz = n.add("ShaderNodeSeparateXYZ", {"Vector": way})
    up = n.math("MAXIMUM", xyz.outputs[2], .03)
    flat = n.add("ShaderNodeCombineXYZ", {
        "X": n.math("DIVIDE", xyz.outputs[0], up),
        "Y": n.math("MULTIPLY", n.math("DIVIDE", xyz.outputs[1], up), 2.2)})
    cloud = n.ramp(n.noise(flat.outputs[0], .23, 9, .60, .6), .44, .74)
    cloud = n.math("MULTIPLY", cloud, n.ramp(xyz.outputs[2], .03, .16))
    cloud = n.math("MULTIPLY", n.math("MULTIPLY", cloud, .75),
                   n.add("ShaderNodeLightPath").outputs["Is Camera Ray"])
    col = n.mix(cloud, sky.outputs[0], (7.5, 6.3, 5.2))
    bg = n.add("ShaderNodeBackground", {"Color": col, "Strength": 1.0})
    n.add("ShaderNodeOutputWorld", {"Surface": bg.outputs[0]})


def fcurves_of(obj):
    act = obj.animation_data.action
    if hasattr(act, "fcurves"):
        return act.fcurves
    from bpy_extras import anim_utils
    return anim_utils.action_get_channelbag_for_slot(
        act, obj.animation_data.action_slot).fcurves


def build_camera(scene, col):
    """Orbit rig > aim > focus; every value is an ordinary, editable keyframe."""
    rig = bpy.data.objects.new("Camera orbit", None)
    aim = bpy.data.objects.new("Aim", None)
    focus = bpy.data.objects.new("Focus", None)
    aim.parent, focus.parent = rig, aim
    focus.location = (0, -FOCUS_RADIUS, 0)
    data = bpy.data.cameras.new("Camera")
    cam = bpy.data.objects.new("Camera", data)
    cam.parent = rig
    for o in (rig, aim, focus):
        o.empty_display_size = .06
    for o in (rig, aim, focus, cam):
        col.objects.link(o)
    data.lens, data.sensor_width = 50, 36
    data.clip_start, data.clip_end = .02, 40000
    data.dof.use_dof, data.dof.focus_object = True, focus
    data.dof.aperture_blades = 9
    con = cam.constraints.new("TRACK_TO")
    con.target, con.track_axis, con.up_axis = aim, "TRACK_NEGATIVE_Z", "UP_Y"
    for sec, deg, dist, height, aim_z, stop in SHOT:
        f = 1 + sec / SECONDS * (FRAMES - 1)
        rig.rotation_euler.z = math.radians(deg)
        rig.keyframe_insert("rotation_euler", index=2, frame=f)
        cam.location = (0, -dist, height)
        cam.keyframe_insert("location", index=1, frame=f)
        cam.keyframe_insert("location", index=2, frame=f)
        aim.location.z = aim_z
        aim.keyframe_insert("location", index=2, frame=f)
        data.dof.aperture_fstop = stop
        data.dof.keyframe_insert("aperture_fstop", frame=f)
    for o in (rig, cam, aim, data):
        for fc in fcurves_of(o):
            for i, k in enumerate(fc.keyframe_points):
                k.interpolation = "BEZIER"
                # flat ends give ease-in/out; interior keys keep moving
                k.handle_left_type = k.handle_right_type = "AUTO_CLAMPED"
            fc.auto_smoothing = "CONT_ACCEL"
            fc.update()
    scene.camera = cam
    return cam


# ---------------------------------------------------------------------- set-up
def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.preferences.addon_enable(module="cycles")
    s = bpy.context.scene
    s.name = "Seikilos"
    s.unit_settings.system = "METRIC"
    cols = {}
    for name in ("Stele", "Environment", "Ruins", "Scatter", "Cameras", "Sources"):
        cols[name] = bpy.data.collections.new(name)
        s.collection.children.link(cols[name])
    build_stele(cols["Stele"])
    build_terrain(cols["Environment"])
    build_ruins(cols["Ruins"])
    build_scatter(cols["Scatter"])
    build_world(s)
    build_camera(s, cols["Cameras"])
    build_motes(cols["Scatter"])
    s.view_layers[0].layer_collection.children["Sources"].exclude = True

    s.render.engine = "CYCLES"
    s.render.fps = FPS
    s.frame_start, s.frame_end = 1, FRAMES
    s.render.resolution_x, s.render.resolution_y = 3840, 2160
    s.render.resolution_percentage = 100
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - High Contrast"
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


STILLS = [("1_establishing", 1), ("2_approach", 72), ("3_orbit", 144),
          ("4_reveal", 200), ("5_closeup", 288)]


def fast_settings(s, samples):
    """Low-cost Cycles for the animatic: this build has no GPU viewport."""
    c = s.cycles
    c.samples, c.use_adaptive_sampling = samples, False
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces = 3, 2, 1
    c.transmission_bounces = 1
    c.sample_clamp_direct, c.sample_clamp_indirect = 40, 4
    c.denoising_quality = "BALANCED"
    c.seed, c.use_animated_seed = 0, False
    s.render.use_motion_blur = False


def render_frames(s, folder, names, width):
    """names: list of (file stem, frame). Existing files are kept."""
    os.makedirs(folder, exist_ok=True)
    s.render.resolution_x, s.render.resolution_y = width, width * 9 // 16
    s.render.image_settings.file_format = "PNG"
    for stem, f in names:
        path = os.path.join(folder, stem + ".png")
        if os.path.exists(path):
            continue
        t = time.time()
        s.frame_set(f)
        s.render.filepath = path
        bpy.ops.render.render(write_still=True)
        print(f"RENDERED {stem} {width}px {time.time() - t:.1f}s", flush=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else (
        [] if bpy.app.binary_path else sys.argv[1:])
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--render", default="none",
                    choices=["none", "stills", "animatic", "final"])
    ap.add_argument("--approved", action="store_true")
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--step", type=int, default=1, help="animatic: every n-th frame")
    ap.add_argument("--load", help="render an existing .blend instead of rebuilding")
    a = ap.parse_args(argv)
    if a.render == "final" and not a.approved:
        sys.exit("Final render is locked: previews must be approved (--approved).")
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    print("Blender", bpy.app.version_string)
    if a.load:
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.load))
        s = bpy.context.scene
    else:
        s = build()
        bpy.ops.wm.save_as_mainfile(
            filepath=os.path.join(out, "seikilos_v2.blend"), compress=True)
    if a.render == "stills":
        s.cycles.samples = a.samples or 128
        s.render.use_motion_blur = False
        render_frames(s, os.path.join(out, "previews"),
                      [("v2_" + n, f) for n, f in STILLS], a.width or 1280)
    elif a.render == "animatic":
        fast_settings(s, a.samples or 12)
        render_frames(s, os.path.join(out, "animatic_frames"),
                      [(f"f_{f:04d}", f) for f in range(1, FRAMES + 1, a.step)],
                      a.width or 640)
    elif a.render == "final":
        s.render.resolution_x, s.render.resolution_y = 3840, 2160
        s.render.use_overwrite = False
        s.render.filepath = os.path.join(out, "frames", "seikilos_")
        bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
