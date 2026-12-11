"""Running a shot: command-line options, rendering a still, and a settings record."""
import argparse
import json
import os
import sys
import time

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def options(extra=None):
    """Options after `--` (under `blender -b -P`) or straight from the command line."""
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="960x540, few samples")
    mode.add_argument("--final", action="store_true", help="full size and quality")
    parser.add_argument("--out", default=os.path.join(ROOT, "renders"))
    if extra:
        extra(parser)
    return parser.parse_args(argv)


def still(scene, path, notes=None):
    """Render the current frame to `path` and write its settings next to it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    scene.render.filepath = path
    start = time.time()
    bpy.ops.render.render(write_still=True)
    seconds = time.time() - start
    record = {"file": os.path.basename(path), "render_seconds": round(seconds, 1), **settings(scene)}
    record.update(notes or {})
    with open(os.path.splitext(path)[0] + ".json", "w") as fh:
        json.dump(record, fh, indent=2)
    print(f"[render] {path}  {seconds:.1f} s")
    return record


def settings(scene):
    """The render settings worth keeping with a picture or a film."""
    cy = scene.cycles
    return {
        "blender": bpy.app.version_string,
        "engine": scene.render.engine,
        "device": cy.device,
        "threads": os.cpu_count(),
        "resolution": [scene.render.resolution_x, scene.render.resolution_y],
        "samples_max": cy.samples,
        "adaptive_noise_threshold": cy.adaptive_threshold if cy.use_adaptive_sampling else None,
        "denoiser": cy.denoiser if cy.use_denoising else None,
        "max_bounces": cy.max_bounces,
        "motion_blur": scene.render.use_motion_blur,
        "view_transform": scene.view_settings.view_transform,
        "contrast_look": scene.view_settings.look,
        "output": f"PNG {scene.render.image_settings.color_depth}-bit RGB",
    }
