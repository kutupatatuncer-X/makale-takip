# Seikilos stele, version 2: reconstruction report

Object: Nationalmuseet, Copenhagen, inv. 14897. Preview stage; no 4K rendering
has been started.

## Method

1. The camera of "Seikilos epitaph 04" was recovered from the stele's outline
   and base ellipse in a 1434 x 2576 image.
   Error along the side outline: median 1.1 pixels, largest 4.1. Along the base
   ellipse the fit is weaker: median 6.6, largest 11.1, so the lowest part of the
   shaft is the least accurately placed.
2. The photograph was unwrapped round the shaft. The carved lines came out level,
   although they were not used in the fit, which supports the geometry.
3. Each visible stroke was traced by hand on that unwrapped image
   (`inscription.py`) and cut into the mesh as a V-shaped groove.
4. The outline, moulding, rim break and larger chips were measured the same way.
5. The colour of the front, including the dark V-shaped vein, comes from the
   photograph, with lighting and lettering removed.
6. The model was rendered through the recovered camera and compared with the
   photograph: `previews/comparison_photo_and_model.jpg`.

## What is carved

Only marks visible in the photograph. "Partly visible" letters run round the
edge of the visible surface or are damaged.

| Line | Letters carved | Partly visible | Notation carved above the line |
|---|---|---|---|
| 1 | ΚΩΝΗΛΙΘΟΣ | Κ Σ | - |
| 2 | ΜΙΤΙΘΗΣΙΜΕ | Μ | - |
| 3 | ΕΙΚΙΛΟΣΕΝΘΑ | Ε Α | - |
| 4 | ΗΜΗΣΑΘΑΝΑΤ | Η Θ Α Τ | - |
| 5 | ΗΜΑΠΟΛΥΧΡΟΝ | Η Μ Ν | - |
| 6 | ΣΟΝΖΗΣΦΑΙΝΟ | Σ Ο | Ζ, overline, Ζ, overline with rising end, point, Κ, Ι, Ζ, Ι (?) *(uncertain)* |
| 7 | ΔΕΝΟΛΩΣΣΥ | Υ | Ι, Ζ *(partial)*, Ι, Κ |
| 8 | ΥΠΟΥΠΡΟΣΟ | Υ | Ο, Φ, overline with rising end, Ϲ |
| 9 | ΟΝΕΣΤΙΤΟΖΗΝ | Ο Η Ν | Κ, Ι, Κ, Ϲ, overline, Ϲ *(partial)*, overline; signs below illegible *(uncertain)* |
| 10 | ΤΕΛΟΣΟΧΡΟ | - | Κ, Ο, Ι, Ζ |
| 11 | ΣΑΠΑΙΤΕΙ | - | Ϲ, Ϲ, overline, Ϲ (?) *(uncertain)*, crossing strokes (?) *(uncertain)*, overline |
| 12 | ΚΙΛΟΣΕΥΤΕ | Ε | - |

## Uncertain decisions

| Matter | Decision |
|---|---|
| Absolute size | No photograph contains a scale. An overall height of 0.61 m is assumed; the proportions are measured. |
| Beginnings and ends of lines | Letters hidden round the sides are left uncarved, not supplied from published editions. The sides therefore look blank where the real stone continues. |
| Back of the stele | Not visible in any photograph. Plain stone with invented generic veining. |
| Line 6, last sign | A faint upright stroke is carved as a possible iota. |
| Line 9, end | An overline is carved; the signs beneath it are illegible and omitted. |
| Line 11, last signs | The visible strokes are carved, but their reading is not secure. |
| Line 7, above the initial letters | Faint marks could not be read and are omitted. |
| Joined letters, lines 4, 5 and 9 | MH, HM and HN are carved with a shared upright, as they appear in the photograph. Lines 5 and 9 are less certain because they lie near the edge. |
| Groove depth | Estimated: 0.95 mm for letters and 0.62 mm for notation. Depth cannot be measured from one photograph. |
| Depth of the rim break and top cavity | Estimated. Only their outlines are measured. |
| Setting | The stele stands directly on the ground. Landscape, olive trees and ruins are an artistic interpretation, not a survey of Tralleis. |

The musical signs should be checked against a published edition by a specialist
before the film is presented as a scholarly reconstruction.

## Quality-control rounds

**Round 1.** Checked with stone-only renders, camera-path measurements and a
72-frame motion test (every fourth frame).

| Found | Change |
|---|---|
| A false gouge ran down the right side of the shaft | Side break limited to the rim |
| Marble looked like white plaster | Darker, greyer stone; stronger veins |
| Rim break too clean, one chip perfectly round | Irregular outlines and facetted fracture |
| Grass moved too abruptly between frames | Slower, weaker wind |
| Camera too near the stone at 8 s | Distance from the axis increased from 1.12 to 1.26 m |

**Round 2.** Checked by rendering through the recovered museum camera, beside
the photograph.

| Found | Change |
|---|---|
| Dark vein still too faint, stone too yellow | Colour map deepened and made more neutral |
| Edge of the photographed area could show as a line | Irregular blend into the generic stone |
| Rim too square, right side too complete | Rim rounded; sloping loss on the right extended |
| Image rather flat, dust invisible | Higher contrast; slightly larger dust motes |

## Check of the finished 12-second preview

`seikilos_v2_preview.mp4`: 288 frames, 24 fps, 640 x 360, H.264.

- No black or duplicate frames, and no brightness jumps (largest frame-to-frame
  jitter 0.28 on a 0-255 scale).
- The camera stays at least 0.33 m from the stone and 0.11 m above the ground.
- Distance shortens and the orbit turns in one direction throughout; the move
  starts and ends almost at rest.
- Large local differences in the last three seconds were examined: they follow
  the edges of the letters as the camera closes in and are not flicker.
- Clearance was measured against the stone and terrain, not against each grass blade.

## Remaining limitations

- In the sunlit scene the stone is warmer and lighter than in the museum
  photograph, and the vein is less dark.
- The rim fracture is rougher and more regular in texture than the real one.
- The small chip between Z and H in line 6 looks slightly like a pebble in close-up.
- The stills use 72 samples per pixel and the animation 12, both with denoising.
  Fine grass and lettering can shimmer slightly in the animation.

## Use

    python seikilos_scene_v2.py --render stills      # rebuild and render stills
    python seikilos_scene_v2.py --render animatic    # 288 frames, 640 x 360

`--load seikilos_v2.blend` renders the saved project without rebuilding it.
The `final` option refuses to run without `--approved`.
Image credits and licences: `../references/README.md`.
