# Seikilos stele, version 3: visual refinement

Version 3 opens the approved version 2 project and changes only materials,
light, haze, grass and duration. No 4K rendering has been started.

## Preserved, and how it was checked

| Item | Check |
|---|---|
| Stele mesh, including every traced stroke | All 1,621,488 vertices and the groove data are identical to version 2 |
| Camera movement, 0-12 s | Position, aim, lens, focus and aperture identical in frames 1-288 |
| Hold, 12-14 s | Frames 289-336 keep the pose of frame 288 exactly; grass and dust keep moving |
| Terrain, ruins, shrubs, olive trees | Positions identical to version 2 |

`refine_v3.py` repeats the mesh and keyframe comparison on every build and stops
if anything protected has changed.

## Changed

| Area | Change |
|---|---|
| Marble | Half-millimetre crystal grain, soft light and dark mineral clouds, faint iron staining, patina in rain tracks, dust in the strokes, damp soil at the foot, slightly deeper translucency |
| Marble colour | The orange cast left by the showcase lighting was reduced further, so the vein is greyer |
| Broken surfaces | Darker and more varied, less like plaster |
| Grass | Rebuilt: arching blades, wild oats and low herbs, sown in clumps that follow shared soil and moisture patterns |
| Mountains | Haze that lies in the valley and thins with height; subdued limestone and scrub |
| Light | Sun lowered from 15 to 11 degrees and turned by 2 degrees, so K I Z above line 6 stays lit |
| Grading | Contrast reduced from "High" to "Medium High" in the AgX display transform; no colour effects added |

## Decisions on accuracy

- Weathering is invented but restrained. It is limited to soft clouds, crystal
  grain and pits under half a millimetre; no linear marks were added.
- A first test had pits on the inscribed face. They could be mistaken for the
  points of the notation, so they are now excluded from it.
- Wild oats and herbs are a plausible Aegean pasture, not a botanical record.
- All uncertainties listed in `../v2/REPORT_V2.md` still apply.

## Animation checks

`seikilos_v3_preview.mp4`: 640 x 360, 24 fps, 336 frames, 14.0 s, H.264.
Rendered at 12 samples per pixel, so it shows movement and light, not final detail.

- No missing, black or duplicate frames.
- No brightness flicker: frame-to-frame jitter is at most 0.26 of 255 levels.
- In the hold, the centre of the stone differs from frame 289 by at most 0.20
  of 255 levels, while the grass keeps moving.
- The camera stays at least 0.33 m from the stone and 0.11 m above the ground.

## Use

    python refine_v3.py --render stills      # three stills, 1920 x 1080
    python refine_v3.py --render animatic    # 336 frames, 14 s

The script needs the `../v2` folder. `final` (4K) refuses to run without `--approved`.
`previews/comparison_v2_left_v3_right.jpg` shows both versions side by side.
Image credits and licences: `../references/README.md`.
