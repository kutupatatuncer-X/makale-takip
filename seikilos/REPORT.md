# Seikilos stele: status and visual limitations

**Status: awaiting references and preview approval. The final animation has not been rendered.**

## The stele is a placeholder

No reference images were found in the project folder. The object is therefore a
plain cylinder, 0.61 m high above ground and 0.27-0.30 m in diameter. These
figures are provisional and were not measured from any supplied source.

- No inscription, musical notation, moulding or documented damage is modelled.
- The chips, pits, stains and veins are generic procedural weathering. They do
  not record the condition of the real monument.
- The landscape is invented and does not represent the find-spot.

## Improvement rounds

| Round | Weakness seen in the renders | Change |
|---|---|---|
| 1 | Overexposed, plaster-like stone | Lower albedo and exposure; stronger patina, veining and rain streaks |
| 1 | Uniform pits, like travertine | Fewer, clustered pits of varied size; irregular edge breaks |
| 1 | Frontal light, flat form | Sun moved to the side |
| 1 | Blurry hills filled the frame | Lower, more distant ranges with finer mesh; sky visible |
| 1 | Grass wall and hedge-like shrubs | Shorter, clumped grass; varied shrub sizes |
| 2 | Too much of the face in shadow | Sun at a compromise angle, 14 degrees above the horizon |
| 2 | Empty desert middle ground | Low scrub, more stones, less pink soil |
| 2 | Flat grey haze | Warm near haze shifting to blue on the far ranges |
| 2 | Concrete-like stone, weak soil line | Wider tonal range, crystal glints, soil staining at the foot |

## Remaining visual limitations

1. The stele's form and surface are unverified (see above).
2. The silhouette is still very regular, and the stone can look like limestone
   or concrete from a distance.
3. Aerial perspective is computed from distance in the shaders, not simulated
   as a volume. There are no visible light shafts or drifting dust.
4. Grass and shrubs are simplified geometry and do not move in wind.
5. Fine stone grain is bump mapping. It may need more detail for 4K close-ups.
6. Previews are 960 x 540, denoised and without motion blur. Flicker between
   frames can only be judged from a moving test.

## Final render cost

The previews took 127-172 s each (960 x 540, 96 samples, 4 CPU cores, no motion
blur). 4K has 16 times the pixels, so 288 frames would take very roughly eight
days on that machine at the same sample count. A computer with a GPU is needed.
This is an extrapolation; no 4K frame has been timed.

## Running the script

Tested only with Blender 5.3.1 (official `bpy` module, Linux).

    blender -b -P seikilos_scene.py -- --render previews
    blender -b -P seikilos_scene.py -- --render final --approved

The final command writes a PNG sequence to `frames/`, which must then be encoded
to video. As written, it renders on the CPU unless a GPU is enabled in Blender.
