"""Films: render a shot frame by frame, with a change per frame, then encode the frames."""
import json
import os
import shutil
import subprocess
import time

import bpy

from . import render


def _grain(scene, frame):
    """New grain on every frame (the finishing pass draws it from a 4D noise)."""
    group = scene.compositing_node_group
    for node in (group.nodes if group else []):
        if node.bl_idname == "ShaderNodeTexWhiteNoise":
            node.inputs["W"].default_value = float(frame)


def frames(scene, folder, update=None, only=None):
    """Render frames `scene.frame_start..frame_end` (or just `only`) to `folder/####.png`.
    `update(frame)` runs before each frame. Returns seconds per frame."""
    os.makedirs(folder, exist_ok=True)
    seconds = {}
    for frame in only or range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)
        if update:
            update(frame)
        _grain(scene, frame)
        scene.render.filepath = os.path.join(folder, f"{frame:04d}.png")
        start = time.time()
        bpy.ops.render.render(write_still=True)
        seconds[frame] = round(time.time() - start, 1)
        print(f"[frame] {frame}  {seconds[frame]} s")
    return seconds


def encode(folder, path, fps, crf=18):
    """H.264 MP4 of `folder/####.png` (a preview encode: no LUT, no grain added here)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("[encode] ffmpeg not found; frames left in", folder)
        return None
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(folder, "%04d.png"),
                    "-an", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", path], check=True)
    return path


def record(scene, path, seconds, notes=None):
    """Write the film's render times and settings next to it as `.json`."""
    total = sum(seconds.values())
    data = {
        "file": os.path.basename(path),
        "frames": len(seconds),
        "fps": scene.render.fps,
        "render_seconds_total": round(total, 1),
        "render_seconds_per_frame": round(total / max(len(seconds), 1), 1),
        **render.settings(scene),
        "per_frame": seconds,
    }
    data.update(notes or {})
    with open(os.path.splitext(path)[0] + ".json", "w") as fh:
        json.dump(data, fh, indent=2)
    return data
