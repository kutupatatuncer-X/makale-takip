"""
Seikilos stele, version 3: visual refinement of the approved version 2 scene.

    python refine_v3.py --render none | stills | animatic | final

The script opens ../v2/seikilos_v2.blend and changes only materials, light,
haze, grass and the length of the timeline. The stele mesh with every traced
stroke, the camera keyframes, the terrain, trees, shrubs and ruins are the
version 2 data; `fingerprint()` stops the build if any of them has changed.
`final` (4K) refuses to run without --approved.
"""
import argparse
import hashlib
import math
import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.join(os.path.dirname(HERE), "v2")
sys.path.insert(0, V2)
import seikilos_scene_v2 as v2  # noqa: E402

# ----------------------------------------------------------------- parameters
SECONDS = 14                          # 12 s move of version 2 + 2 s hold
FRAMES = v2.FPS * SECONDS
SUN_ELEVATION = math.radians(11)      # golden hour (version 2: 15)
SUN_AZIMUTH = math.radians(227)       # keeps K I Z of line 6 in the light (version 2: 229)
EXPOSURE = -3.22
LOOK = "AgX - Medium High Contrast"
HAZE_LENGTH = 6800.0                  # e-folding distance at valley level, m
HAZE_HEIGHT = 700.0                   # the haze thins with height, m
HAZE_LOW, HAZE_HIGH = (1.06, .88, .72), (.47, .58, .82)
HAZE_STRENGTH = 5.0
STILLS = [("1_establishing", 1), ("2_orbit", 144), ("3_closeup", 336)]
V2_GRASS = ("Grass dry", "Grass green", "Grass low dry", "Grass low green", "Turf")


# --------------------------------------------------------------- preservation
def fingerprint():
    """Hashes of everything that has to stay as approved in version 2."""
    out = {}
    for o in bpy.context.scene.objects:
        if o.type == "MESH" and not o.name.startswith(V2_GRASS) and "_src_" not in o.name \
                and not o.name.startswith("Meadow"):
            co = np.empty(len(o.data.vertices) * 3, np.float32)
            o.data.vertices.foreach_get("co", co)
            out[o.name] = hashlib.sha1(co.tobytes()
                                       + np.array(o.matrix_world).tobytes()).hexdigest()
    cam = bpy.data.objects["Camera"]
    for ob in (cam, cam.data, bpy.data.objects["Aim"], bpy.data.objects["Camera orbit"]):
        out["keys " + ob.name + ob.rna_type.name] = str(
            [(fc.data_path, fc.array_index, [(*k.co, *k.handle_left, *k.handle_right)
              for k in fc.keyframe_points]) for fc in v2.fcurves_of(ob)])
    return out


# ------------------------------------------------------------------ materials
def finish(n, bsdf, haze=False):
    """Aerial perspective: valley haze that thins with height.

    Mean density along the sight line to height h is H/h (1 - exp(-h/H)), so
    the foot of each range dissolves while the crests stay legible.
    """
    shader = bsdf.outputs[0]
    if haze:
        dist = n.add("ShaderNodeCameraData").outputs["View Distance"]
        pos = n.add("ShaderNodeSeparateXYZ", {
            "Vector": n.add("ShaderNodeNewGeometry").outputs["Position"]}).outputs[2]
        h = n.math("DIVIDE", n.math("MAXIMUM", n.math("ADD", pos, 62.0), 5.0), HAZE_HEIGHT)
        mean = n.math("DIVIDE", n.math("SUBTRACT", 1.0, n.math(
            "EXPONENT", n.math("MULTIPLY", h, -1.0))), h)
        depth = n.math("MULTIPLY", n.math("DIVIDE", dist, HAZE_LENGTH), mean)
        fac = n.math("SUBTRACT", 1.0, n.math("EXPONENT", n.math("MULTIPLY", depth, -1.0)))
        # camera rays only, so haze does not act as a light source
        fac = n.math("MULTIPLY", fac, n.add("ShaderNodeLightPath").outputs["Is Camera Ray"])
        tint = n.mix(n.ramp(h, .05, 1.5), HAZE_LOW, HAZE_HIGH)
        em = n.add("ShaderNodeEmission", {"Color": tint, "Strength": HAZE_STRENGTH})
        shader = n.add("ShaderNodeMixShader",
                       {0: fac, 1: shader, 2: em.outputs[0]}).outputs[0]
    n.add("ShaderNodeOutputMaterial", {"Surface": shader})


def marble_material():
    """Weathered, medium-grained grey-white marble.

    Colour of the visible face still comes from the reference photograph. All
    additions are soft clouds, crystal grain or sub-millimetre pitting: nothing
    linear is added that could be mistaken for a carved stroke.
    """
    m, n = v2.new_material("Seikilos marble")
    co = n.add("ShaderNodeTexCoord").outputs["Object"]
    fresh, groove, soil = n.attr("fresh"), n.attr("groove"), n.attr("soil")
    k = v2.STELE["photo_height"] / v2.STELE["height"]

    # stone not covered by the photograph: soft foliation, same tone as the front
    body = n.mix(n.ramp(n.noise(co, 7, 8), .32, .70), (.340, .342, .345), (.268, .270, .276))
    st = n.add("ShaderNodeMapping", {"Vector": co, "Rotation": (0, .16, 0),
                                     "Scale": (1, 1, .13)}).outputs[0]
    band = n.ramp(n.noise(st, 13, 6, .58, .9), .54, .74)
    body = n.mix(n.math("MULTIPLY", band, .50), body, (.165, .163, .168))

    xyz = n.add("ShaderNodeSeparateXYZ", {"Vector": co})
    ang = n.math("ARCTAN2", xyz.outputs[0], n.math("MULTIPLY", xyz.outputs[1], -1.0))
    u = n.math("ADD", n.math("DIVIDE", ang, math.radians(168)), .5)
    v = n.math("DIVIDE", n.math("MULTIPLY", xyz.outputs[2], k), 610.0)
    tex = n.add("ShaderNodeTexImage", {
        "Vector": n.add("ShaderNodeCombineXYZ", {"X": u, "Y": v}).outputs[0]},
        extension="CLIP")
    tex.image = bpy.data.images["marble_colour.png"]
    # the showcase lighting left an orange cast in the grey vein
    photo = n.add("ShaderNodeHueSaturation", {
        "Color": tex.outputs["Color"], "Saturation": .34}).outputs[0]
    photo = n.add("ShaderNodeGamma", {"Color": photo, "Gamma": 1.12}).outputs[0]
    photo = n.mix(1.0, photo, (1.07, 1.12, 1.19), "MULTIPLY")
    ragged = n.math("ADD", tex.outputs["Alpha"], n.math("MULTIPLY", n.math(
        "SUBTRACT", n.noise(co, 26, 6, .6), .5), 1.1))
    known = n.math("MULTIPLY", n.ramp(ragged, .15, .85),
                   n.ramp(tex.outputs["Alpha"], .0, .25))
    body = n.mix(known, body, photo)

    # mineral variation: broad clouds of calcite and faint graphite, iron warmth
    cloud = n.noise(co, 11, 7, .60, .5)
    body = n.mix(n.math("MULTIPLY", n.ramp(cloud, .50, .78), .26), body, (.47, .475, .48))
    body = n.mix(n.math("MULTIPLY", n.ramp(cloud, .48, .24), .32), body, (.165, .172, .185))
    iron = n.math("MULTIPLY", n.ramp(n.noise(co, 23, 8, .68, .3), .55, .80),
                  n.ramp(n.noise(co, 5, 3), .42, .66))
    body = n.mix(n.math("MULTIPLY", iron, .26), body, (.33, .235, .14))
    # patina kept in shallow rain tracks
    rain = n.add("ShaderNodeMapping", {"Vector": co, "Scale": (1, 1, .07)}).outputs[0]
    body = n.mix(n.math("MULTIPLY", n.ramp(n.noise(rain, 34, 5, .6), .54, .80), .16),
                 body, (.22, .195, .16))

    # interlocking crystals, about half a millimetre, each with its own tone
    warp = n.add("ShaderNodeTexNoise", {"Vector": co, "Scale": 1500, "Detail": 3.0})
    bent = n.add("ShaderNodeVectorMath", {0: warp.outputs["Color"], 1: (.0009,) * 3},
                 operation="MULTIPLY").outputs[0]
    bent = n.add("ShaderNodeVectorMath", {0: co, 1: bent}, operation="ADD").outputs[0]
    grain = n.add("ShaderNodeTexVoronoi", {"Vector": bent, "Scale": 1900})
    g = n.add("ShaderNodeSeparateColor", {"Color": grain.outputs["Color"]})
    body = n.mix(n.math("MULTIPLY", g.outputs[0], .13), body, (.52, .51, .50))
    body = n.mix(n.math("MULTIPLY", g.outputs[1], .13), body, (.13, .13, .13))

    # solution pits, under half a millimetre, in loose colonies; none on the
    # inscribed face, where a pit could pass for a point of the notation
    pit = n.add("ShaderNodeTexVoronoi", {"Vector": co, "Scale": 430})
    chance = n.add("ShaderNodeSeparateColor", {"Color": pit.outputs["Color"]}).outputs[2]
    colony = n.ramp(n.noise(co, 17, 6, .62), .46, .66)
    pits = n.math("MULTIPLY", n.ramp(pit.outputs["Distance"], .34, .12),
                  n.math("MULTIPLY", n.math("GREATER_THAN", chance, .55), colony))
    pits = n.math("MULTIPLY", pits, n.math("SUBTRACT", 1.0, n.math(
        "MULTIPLY", n.math("LESS_THAN", n.math("ABSOLUTE", ang), math.radians(75)),
        n.math("LESS_THAN", xyz.outputs[2], 455 / k)), True))
    body = n.mix(n.math("MULTIPLY", pits, .38), body, (.13, .108, .082))

    # fine dust rests in the strokes; breaks are cleaner and slightly paler
    body = n.mix(n.math("MULTIPLY", groove, .62), body, (.13, .108, .082))
    old = n.mix(n.ramp(n.noise(co, 42, 7, .66), .38, .66), (.40, .392, .382), (.20, .185, .165))
    body = n.mix(n.math("MULTIPLY", fresh, .72), body, old)
    body = n.mix(n.math("MULTIPLY", soil, .62), body, (.155, .112, .072))

    # relief: soft handwork, etched crystals, pits
    h = n.math("MULTIPLY", n.noise(co, 95, 7, .62), .85)
    h = n.math("ADD", h, n.math("MULTIPLY", n.noise(co, 700, 5, .70), .42))
    etched = n.math("ADD", .20, n.math("MULTIPLY", fresh, .55))
    h = n.math("ADD", h, n.math("MULTIPLY", g.outputs[2], etched))
    h = n.math("SUBTRACT", h, n.math("MULTIPLY", pits, .55))
    bump = n.add("ShaderNodeBump", {"Height": h, "Strength": .55, "Distance": .00055})
    rough = n.math("ADD", .50, n.math("MULTIPLY", n.noise(co, 24, 5), .26), True)
    glint = n.math("MULTIPLY", n.math("GREATER_THAN", g.outputs[0], .93),
                   n.math("ADD", .10, n.math("MULTIPLY", fresh, .14)))
    rough = n.math("SUBTRACT", rough, glint, True)
    rough = n.math("ADD", rough, n.math("MULTIPLY", n.math("ADD", soil, groove), .2), True)
    finish(n, n.add("ShaderNodeBsdfPrincipled", {
        "Base Color": body, "Roughness": rough, "IOR": 1.5, "Normal": bump.outputs[0],
        "Subsurface Weight": .30, "Subsurface Radius": (1.0, .78, .58),
        "Subsurface Scale": .0026}))
    return m


def ground_material():
    m, n = v2.new_material("Dry earth and hills")
    co = n.add("ShaderNodeTexCoord").outputs["Object"]
    dist = n.add("ShaderNodeCameraData").outputs["View Distance"]
    # earth under dead grass, never a clean brown surface
    c = n.mix(n.ramp(n.noise(co, 1.7, 9, .6), .35, .65), (.125, .092, .060), (.215, .168, .108))
    straw = n.add("ShaderNodeMapping", {"Vector": co, "Rotation": (0, 0, .7),
                                        "Scale": (1, .16, 1)}).outputs[0]
    c = n.mix(n.math("MULTIPLY", n.ramp(n.noise(straw, 230, 5, .7, .8), .50, .64), .65),
              c, (.34, .27, .155))
    c = n.mix(n.math("MULTIPLY", n.ramp(n.noise(co, .55, 11, .72), .40, .58), .80),
              c, (.125, .125, .055))
    # distance: maquis, dry pasture, plots on the plain, limestone on steep ground
    slope = n.mix(n.ramp(n.noise(co, .035, 14, .78), .40, .58), (.170, .150, .085), (.085, .092, .050))
    slope = n.mix(n.math("MULTIPLY", n.ramp(n.noise(co, .0021, 9, .62), .42, .62), .55),
                  slope, (.060, .072, .040))
    fields = n.add("ShaderNodeTexVoronoi", {"Vector": co, "Scale": .0045})
    tone = n.add("ShaderNodeSeparateColor", {"Color": fields.outputs["Color"]})
    plots = n.mix(tone.outputs[0], (.235, .195, .105), (.080, .100, .046))
    flat = n.add("ShaderNodeSeparateXYZ", {
        "Vector": n.add("ShaderNodeNewGeometry").outputs["True Normal"]}).outputs[2]
    slope = n.mix(n.math("MULTIPLY", n.math("MULTIPLY", n.ramp(dist, 500, 1100),
                                            n.ramp(flat, .93, .99)), .6), slope, plots)
    crag = n.math("MULTIPLY", n.ramp(flat, .90, .72), n.ramp(n.noise(co, .006, 10, .7), .40, .62))
    slope = n.mix(n.math("MULTIPLY", crag, .38), slope, (.26, .235, .20))
    c = n.mix(n.ramp(dist, 25, 160), c, slope)
    near = n.math("ADD", n.noise(co, 22, 10, .65), n.math("MULTIPLY", n.noise(co, 170, 5, .65), .35))
    bump = n.add("ShaderNodeBump", {"Height": near, "Strength": .7, "Distance": .012})
    # gullies too fine for the terrain mesh
    gully = n.add("ShaderNodeBump", {
        "Height": n.noise(co, .0042, 11, .60), "Distance": 130.0,
        "Strength": n.math("MULTIPLY", n.ramp(dist, 2500, 6000), .30), "Normal": bump.outputs[0]})
    finish(n, n.add("ShaderNodeBsdfPrincipled", {
        "Base Color": c, "Roughness": .95, "Normal": gully.outputs[0],
        "Specular IOR Level": .2}), haze=True)
    return m


def plant_material(name, root, tip, other, transmission, patch=.55):
    """Colour varies along the blade, by plant, by blade and across the meadow."""
    m, n = v2.new_material(name)
    gen = n.add("ShaderNodeSeparateXYZ", {
        "Vector": n.add("ShaderNodeTexCoord").outputs["Generated"]}).outputs[2]
    geo = n.add("ShaderNodeNewGeometry")
    c = n.mix(n.ramp(gen, .02, .62), root, tip)
    where = n.ramp(n.noise(geo.outputs["Position"], .75, 5, .6), .36, .64)
    plant = n.add("ShaderNodeObjectInfo").outputs["Random"]
    shift = n.math("ADD", n.math("MULTIPLY", where, patch), n.math(
        "MULTIPLY", n.math("ADD", plant, geo.outputs["Random Per Island"]), (1 - patch) / 2))
    c = n.mix(shift, c, n.mix(n.ramp(gen, .02, .5), root, other))
    val = n.math("ADD", .80, n.math("MULTIPLY", geo.outputs["Random Per Island"], .40))
    c = n.add("ShaderNodeHueSaturation", {"Color": c, "Value": val}).outputs[0]
    d = n.add("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": .62,
                                           "Specular IOR Level": .28})
    t = n.add("ShaderNodeBsdfTranslucent", {"Color": c})
    finish(n, n.add("ShaderNodeMixShader", {
        0: transmission, 1: d.outputs[0], 2: t.outputs[0]}), haze=True)
    return m


def ruin_material():
    m, n = v2.new_material("Ruin masonry")
    co = n.add("ShaderNodeTexCoord").outputs["Object"]
    c = n.mix(n.ramp(n.noise(co, .9, 9, .62), .34, .66), (.30, .245, .180), (.165, .130, .095))
    brick = n.add("ShaderNodeTexBrick", {
        "Vector": n.add("ShaderNodeMapping", {
            "Vector": co, "Rotation": (math.pi / 2, 0, 0)}).outputs[0],
        "Scale": 1.0, "Mortar Size": .018, "Mortar Smooth": .4, "Bias": 0.0,
        "Brick Width": .62, "Row Height": .27})
    c = n.mix(n.math("MULTIPLY", brick.outputs["Factor"], .5), c, (.10, .08, .06))
    c = n.mix(n.math("MULTIPLY", n.ramp(n.noise(co, 2.6, 9, .7), .54, .74), .5),
              c, (.095, .095, .075))
    bump = n.add("ShaderNodeBump", {"Height": n.noise(co, 5, 9, .65),
                                    "Strength": .8, "Distance": .12})
    finish(n, n.add("ShaderNodeBsdfPrincipled", {
        "Base Color": c, "Roughness": .95, "Normal": bump.outputs[0]}), haze=True)
    return m


def replace_material(name, make):
    old = bpy.data.materials[name]
    old.name = name + " v2"
    old.user_remap(make())
    bpy.data.materials.remove(old)


# --------------------------------------------------------------------- meadow
def blades(rng, k, length, width, spread, droop, seg=7):
    """k arching blades; curvature grows towards the tip."""
    a = rng.uniform(0, 2 * np.pi, k)
    L = rng.uniform(*length, k) * rng.beta(4, 2, k) * 1.3
    w = rng.uniform(*width, k)
    root = rng.normal(0, spread, (k, 2))
    start, bend = rng.uniform(.02, .38, k), rng.gamma(2.2, droop / 2.2, k)
    t = np.linspace(0, 1, seg)
    ang = start[:, None] + bend[:, None] * t ** 1.7
    step = L[:, None] / (seg - 1)
    out = np.concatenate([np.zeros((k, 1)), np.cumsum(np.sin(ang[:, 1:]) * step, 1)], 1)
    up = np.concatenate([np.zeros((k, 1)), np.cumsum(np.cos(ang[:, 1:]) * step, 1)], 1)
    turn = a[:, None] + rng.normal(0, .35, k)[:, None] * t
    c = np.stack([root[:, :1] + out * np.cos(turn), root[:, 1:] + out * np.sin(turn), up], -1)
    twist = a + np.pi / 2 + rng.normal(0, .5, k)
    s = np.stack([np.cos(twist), np.sin(twist), np.zeros(k)], -1)[:, None]
    hw = (w[:, None] * (1 - .93 * t ** 1.6))[..., None]
    V = np.stack([c - s * hw, c + s * hw], 2).reshape(-1, 3)
    i = (np.arange(k)[:, None] * seg * 2 + np.arange(seg - 1) * 2).ravel()
    return V, np.stack([i, i + 1, i + 3, i + 2], 1), c


def join(parts):
    V, F, base = [], [], 0
    for v, f in parts:
        V.append(v); F.append(f + base); base += len(v)
    return np.vstack(V), np.vstack(F)


def mesh(name, parts, mat):
    V, F = join(parts)
    return v2.take_mesh(v2.make_object(name, V, F, None, mat))


def quads(c, u, length, width, rng):
    V = v2.leaf_quads(c, u, length, width, rng)
    return V, np.arange(len(V)).reshape(-1, 4)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def tussocks(rng, mat, name, count, k, length, droop, spread=.016):
    return [mesh(f"{name}_{i}", [blades(rng, int(k * rng.uniform(.6, 1.3)), length,
            (.00045, .0012), spread * rng.uniform(.6, 1.6), droop)[:2]], mat)
            for i in range(count)]


def wild_oats(rng, mat, count=6):
    """Thin flowering stems with nodding spikelets, as in dry Aegean pasture."""
    out = []
    for i in range(count):
        V, F, c = blades(rng, int(rng.integers(3, 8)), (.15, .29), (.00035, .0006), .012, .55, 9)
        parts = [(V, F)]
        for line in c:
            n = int(rng.integers(9, 18))
            t = rng.uniform(5.2, 8, n)
            j = np.minimum(t.astype(int), 7)
            p = line[j] + (line[j + 1] - line[j]) * (t - j)[:, None]
            u = unit(rng.normal(0, .45, (n, 3)) + (0, 0, -.7) + unit(line[8] - line[4]) * .5)
            parts.append(quads(p + u * .006, u, rng.uniform(.0035, .0065, n), .24, rng))
        parts.append(blades(rng, 9, (.05, .12), (.0005, .001), .012, .9)[:2])
        out.append(mesh(f"oats_{i}", parts, mat))
    return out


def herbs(rng, mat, count=5):
    """Low broad-leaved rosettes."""
    out = []
    for i in range(count):
        n = int(rng.integers(26, 60))
        a, r = rng.uniform(0, 2 * np.pi, n), rng.uniform(.004, .045, n)
        c = np.stack([r * np.cos(a), r * np.sin(a), .006 + rng.uniform(0, .035, n)
                      * (1 - r / .06)], -1)
        u = unit(np.stack([np.cos(a), np.sin(a), rng.uniform(-.1, .8, n)], -1)
                 + rng.normal(0, .2, (n, 3)))
        out.append(mesh(f"herb_{i}", [quads(c, u, rng.uniform(.006, .014, n), .36, rng)], mat))
    return out


def field(xy, freq, seed, octaves=4):
    return v2.fbm(np.column_stack([xy * freq + seed, np.zeros(len(xy))]), octaves)


def build_meadow(col):
    """Species follow shared soil and moisture fields instead of even noise."""
    rng = np.random.default_rng(1883)
    straw = plant_material("Dry grass", (.20, .155, .075), (.47, .37, .205), (.36, .315, .165), .36)
    green = plant_material("Green grass", (.085, .095, .035), (.215, .225, .085), (.335, .305, .135), .40)
    oat = plant_material("Wild oats", (.24, .20, .095), (.54, .44, .27), (.45, .35, .19), .40)
    leaf = plant_material("Low herbs", (.065, .085, .035), (.13, .155, .070), (.20, .20, .10), .25)
    libs = {}
    for key, ms in dict(
            dry=tussocks(rng, straw, "straw", 9, 62, (.05, .17), .95),
            green=tussocks(rng, green, "green", 8, 66, (.035, .13), .85),
            sparse=tussocks(rng, straw, "sparse", 6, 20, (.04, .13), 1.3, .030),
            oats=wild_oats(rng, oat), herb=herbs(rng, leaf)).items():
        libs[key] = (ms, v2.library("Meadow " + key, ms))

    def layer(name, key, xy, size, sway):
        ms, lib = libs[key]
        v2.scatter(rng, ms, "Meadow " + name, xy, size, col, .01, sway, lib=lib)

    def sow(count, rmin, rmax, power, density):
        """Rejection sampling against a density field, with offspring clumps."""
        xy = v2.polar_points(rng, count, rmin, rmax, power)
        xy = xy[rng.uniform(size=len(xy)) < density(xy)]
        kids = np.repeat(xy, rng.poisson(.9, len(xy)), 0)
        r = np.linalg.norm(kids, axis=1, keepdims=True)
        kids = kids + rng.normal(0, 1, kids.shape) * (.035 + .012 * r)
        xy = np.vstack([xy, kids])
        return xy[np.linalg.norm(xy, axis=1) > rmin]

    step = v2.smoothstep
    moist = lambda q: field(q, .42, 3.7) + .45 * field(q, 1.7, 8.1)
    soil = lambda q: field(q, .85, 21.4, 5) + .35 * field(q, 3.1, 5.2, 3)

    def size(q, lo, hi, wild=.28):
        # height drifts across the field, and stays low beside the stone
        r = np.linalg.norm(q, axis=1)
        drift = step(-.35, .45, field(q, .60, 13.0) + .3 * field(q, 2.3, 2.0))
        s = (lo + (hi - lo) * drift) * rng.lognormal(0, wild, len(q))
        return np.clip(s * (.42 + .58 * step(.22, .95, r)), .16, 1.7)

    def split(q):
        ok = v2.clear_of_camera(q)
        return q[ok], q[~ok]

    q = sow(14500, .22, 75, .60, lambda p: step(-.42, .12, soil(p)) * step(.42, -.22, moist(p)))
    a, b = split(q)
    layer("straw", "dry", a, size(a, .45, 1.10), v2.WIND)
    low = [b]
    q = sow(16500, .20, 62, .62, lambda p: step(-.45, .05, soil(p)) * step(-.42, .22, moist(p)))
    a, b = split(q)
    layer("green", "green", a, size(a, .50, 1.15), v2.WIND * .8)
    low.append(b)
    q = sow(3000, .55, 34, .74, lambda p: step(-.02, .42, soil(p)) * step(.35, -.15, moist(p)))
    a, _ = split(q)
    layer("oats", "oats", a, size(a, .55, 1.0, .18), v2.WIND * 1.15)
    q = sow(9000, .16, 16, .70, lambda p: step(.30, -.35, soil(p)) * .8 + .1)
    layer("sparse", "sparse", q, size(q, .28, .70), v2.WIND * .7)
    q = sow(3600, .15, 14, .72, lambda p: step(-.10, .40, moist(p)) * .8 + .05)
    layer("herbs", "herb", q, size(q, .55, 1.15), v2.WIND * .2)
    # the lens corridor carries the same species, only shorter
    for nm, key in (("low straw", "dry"), ("low green", "green")):
        sign = 1 if key == "dry" else -1
        q = sow(17000, .28, 8, .52, lambda p: step(-.45, .10, soil(p))
                * step(.45, -.25, sign * moist(p)))
        q = q[~v2.clear_of_camera(q, .45)]
        r = np.linalg.norm(q, axis=1)
        layer(nm, key, q, np.clip(size(q, .28, .60), .16, .62) * (.5 + .5 * step(.3, .8, r)),
              v2.WIND * .7)
    # soft foreground directly under the lens
    for nm, key in (("lens straw", "dry"), ("lens green", "green")):
        q = np.stack([rng.uniform(-3.2, .6, 5200), rng.uniform(-4.75, -1.9, 5200)], 1)
        cam = v2.camera_track()
        ok = np.min(np.linalg.norm(q[:, None] - cam[None], axis=2), 1) > .16
        q = q[ok & (rng.uniform(size=len(q)) < .35 + .65 * step(-.45, .1, soil(q)))]
        layer(nm, key, q, np.clip(size(q, .40, .85), .2, .72), v2.WIND * .7)
    q = sow(9500, .122, 7.5, .62, lambda p: .35 + .65 * step(-.40, .15, soil(p)))
    r = np.linalg.norm(q, axis=1)
    layer("turf", "green", q, rng.uniform(.14, .34, len(q)) * (.45 + .55 * step(.15, .5, r)),
          v2.WIND * .5)


# ----------------------------------------------------------------------- light
def refine_light(s):
    n = s.world.node_tree.nodes
    sky = n["Sky Texture"]
    sky.sun_elevation, sky.sun_rotation = SUN_ELEVATION, SUN_AZIMUTH
    for prop, val in (("aerosol_density", 1.9), ("dust_density", 1.9)):
        if hasattr(sky, prop):
            setattr(sky, prop, val)
    s.world.name = "Golden hour sky"
    s.view_settings.look = LOOK
    s.view_settings.exposure = EXPOSURE


# ----------------------------------------------------------------------- build
def build():
    bpy.ops.wm.open_mainfile(filepath=os.path.join(V2, "seikilos_v2.blend"))
    s = bpy.context.scene
    before = fingerprint()
    v2.finish = finish
    for name in V2_GRASS:
        o = bpy.data.objects[name]
        me = o.data
        bpy.data.objects.remove(o)
        bpy.data.meshes.remove(me)
    for name in ("SRC DryGrass", "SRC GreenGrass"):
        c = bpy.data.collections[name]
        for o in list(c.objects):
            bpy.data.objects.remove(o)
        bpy.data.collections.remove(c)
    for name in ("Dry grass", "Green grass"):
        bpy.data.materials.remove(bpy.data.materials[name])
    replace_material("Seikilos marble", marble_material)
    replace_material("Dry earth and hills", ground_material)
    replace_material("Ruin masonry", ruin_material)
    replace_material("Field stone", v2.stone_material)
    replace_material("Maquis", lambda: plant_material(
        "Maquis", (.055, .072, .030), (.115, .130, .055), (.17, .165, .080), .25))
    replace_material("Olive leaves", lambda: v2.leaf_material(
        "Olive leaves", (.115, .135, .075), (.27, .29, .205), .24))

    def bark():
        m, n = v2.new_material("Olive bark")
        co = n.add("ShaderNodeTexCoord").outputs["Object"]
        c = n.mix(n.ramp(n.noise(co, 6, 8, .65), .35, .65), (.15, .125, .10), (.055, .045, .035))
        finish(n, n.add("ShaderNodeBsdfPrincipled", {"Base Color": c, "Roughness": .95}), True)
        return m
    replace_material("Olive bark", bark)
    build_meadow(bpy.data.collections["Scatter"])
    refine_light(s)
    s.frame_end = FRAMES       # keys end at frame 288; the last pose is held
    after = fingerprint()
    changed = [k for k in before if after.get(k) != before[k]]
    if changed or len(after) != len(before):
        sys.exit(f"Protected data changed: {changed}")
    print(f"PRESERVED {len(before)} protected items identical to version 2")
    bpy.data.orphans_purge(do_recursive=True)
    return s


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else (
        [] if bpy.app.binary_path else sys.argv[1:])
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--render", default="none", choices=["none", "stills", "animatic", "final"])
    ap.add_argument("--approved", action="store_true")
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--frames", type=int, nargs="*", help="only these frames")
    ap.add_argument("--load", help="render an existing .blend instead of rebuilding")
    a = ap.parse_args(argv)
    if a.render == "final" and not a.approved:
        sys.exit("Final render is locked: previews must be approved (--approved).")
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    if a.load:
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.load))
        s = bpy.context.scene
    else:
        s = build()
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "seikilos_v3.blend"),
                                    compress=True)
    if a.render == "stills":
        s.cycles.samples = a.samples or 72
        s.render.use_motion_blur = False
        v2.render_frames(s, os.path.join(out, "previews"),
                         [("v3_" + n, f) for n, f in STILLS], a.width or 1920)
    elif a.render == "animatic":
        v2.fast_settings(s, a.samples or 12)
        v2.render_frames(s, os.path.join(out, "animatic_frames"), [
            (f"f_{f:04d}", f) for f in (a.frames or range(1, FRAMES + 1, a.step))],
            a.width or 640)
    elif a.render == "final":
        s.render.resolution_x, s.render.resolution_y = 3840, 2160
        s.render.use_overwrite = False
        s.render.filepath = os.path.join(out, "frames", "seikilos_")
        bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
