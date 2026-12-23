"""
Seikilos stele, version 3: final 4K render on a computer with a graphics card.

    blender -b ../seikilos_v3.blend -P render_4k.py -- test     three frames and a time estimate
    blender -b ../seikilos_v3.blend -P render_4k.py -- render   all 336 frames; run again to resume
    blender -b -P render_4k.py -- video                         frames -> seikilos_v3_4k.mp4

Only output settings are set here. The approved .blend is never saved.
"""
import argparse
import os
import sys
import time

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
FRAMES = 336
FPS = 24
GPU_TYPES = ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI")


def use_gpu(scene, allow_cpu):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in GPU_TYPES:
        try:
            prefs.compute_device_type = kind
            prefs.refresh_devices()
        except Exception:
            continue
        found = [d for d in prefs.devices if d.type == kind]
        if found:
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            print("GRAPHICS CARD", kind, ", ".join(d.name for d in found))
            return
    if not allow_cpu:
        sys.exit("STOPPED: no supported graphics card found. Update its driver, "
                 "or add --allow-cpu (very slow).")
    scene.cycles.device = "CPU"
    print("PROCESSOR ONLY")


def complete(path):
    """A finished PNG ends with its IEND chunk."""
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        return False
    with open(path, "rb") as f:
        f.seek(-12, 2)
        return f.read()[4:8] == b"IEND"


def render(a):
    scene = bpy.context.scene
    if bpy.data.objects.get("Camera") is None or scene.frame_end != FRAMES:
        sys.exit("STOPPED: open seikilos_v3.blend with this script.")
    use_gpu(scene, a.allow_cpu)
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = a.width, a.width * 9 // 16, 100
    r.use_motion_blur = a.motion_blur
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.color_depth = "16"
    if a.samples:
        scene.cycles.samples = a.samples
    test = a.mode == "test"
    folder = os.path.join(a.out, f"{'test' if test else 'frames'}_{a.width}")
    os.makedirs(folder, exist_ok=True)
    wanted = a.frames or ([1, 144, 336] if test else range(1, FRAMES + 1))
    todo = [f for f in wanted if not complete(os.path.join(folder, f"seikilos_{f:04d}.png"))]
    print(f"{len(todo)} frames to render, {scene.cycles.samples} samples, {folder}", flush=True)
    times = []
    for i, f in enumerate(todo, 1):
        t = time.time()
        scene.frame_set(f)
        part = os.path.join(folder, f"part_{f:04d}.png")
        r.filepath = part
        bpy.ops.render.render(write_still=True)
        if not complete(part):
            sys.exit(f"STOPPED: frame {f} was not written. Is the disk full?")
        # renamed only when finished, so an interrupted frame is rendered again
        os.replace(part, os.path.join(folder, f"seikilos_{f:04d}.png"))
        times.append(time.time() - t)
        mean = sum(times) / len(times)
        left = f", about {mean * (len(todo) - i) / 3600:.1f} h left" if not test else ""
        print(f"FRAME {f} done in {times[-1]:.0f} s ({i}/{len(todo)}){left}", flush=True)
    if test and times:
        print(f"ESTIMATE for all {FRAMES} frames: about {sum(times) / len(times) * FRAMES / 3600:.1f} hours")


def video(a):
    folder = os.path.join(a.out, f"frames_{a.width}")
    names = [f"seikilos_{f:04d}.png" for f in range(1, FRAMES + 1)]
    missing = [n for n in names if not complete(os.path.join(folder, n))]
    if missing:
        sys.exit(f"STOPPED: {len(missing)} frames are missing, first {missing[0]}. Run render again.")
    scene = bpy.data.scenes.new("Video")
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = a.width, a.width * 9 // 16, 100
    r.fps, r.fps_base = FPS, 1.0
    scene.frame_start, scene.frame_end = 1, FRAMES
    # The frames are already graded: pass their colours through unchanged.
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    ed = scene.sequence_editor_create()
    strip = ed.strips.new_image("frames", os.path.join(folder, names[0]), 1, 1)
    for n in names[1:]:
        strip.elements.append(n)
    strip.frame_final_duration = FRAMES
    r.use_sequencer = True
    if hasattr(r.image_settings, "media_type"):
        r.image_settings.media_type = "VIDEO"
    r.image_settings.file_format = "FFMPEG"
    r.ffmpeg.format = "MPEG4"
    r.ffmpeg.codec = "H264"
    r.ffmpeg.constant_rate_factor = "PERC_LOSSLESS"
    r.ffmpeg.ffmpeg_preset = "GOOD"
    r.ffmpeg.audio_codec = "NONE"
    target = os.path.join(a.out, "seikilos_v3_4k.mp4" if a.width == 3840 else f"seikilos_v3_{a.width}.mp4")
    r.filepath = target
    r.use_file_extension = False
    bpy.ops.render.render(animation=True, scene=scene.name)
    print("VIDEO", target)


if __name__ == "__main__":
    if bpy.app.version < (5, 3, 0):
        sys.exit("STOPPED: Blender 5.3 or newer is needed; this is " + bpy.app.version_string)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["test", "render", "video"])
    p.add_argument("--out", default=os.path.join(HERE, "output"))
    p.add_argument("--width", type=int, default=3840)
    p.add_argument("--samples", type=int, default=0)
    p.add_argument("--frames", type=int, nargs="*")
    p.add_argument("--motion-blur", action="store_true")
    p.add_argument("--allow-cpu", action="store_true")
    a = p.parse_args(argv)
    a.out = os.path.abspath(a.out)
    video(a) if a.mode == "video" else render(a)
