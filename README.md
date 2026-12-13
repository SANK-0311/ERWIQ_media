# ERWIQ media

Blender scripts for the pictures and films on the ERWIQ website. The plan is `MEDIA_PLAN.md`:
its rules (§2), look (§4) and kit (§5) apply to everything here.

Every frame is an **illustration**. The flow lines are visual effects (idealised potential
flow round airfoil sections; a distance-field effect round 3D bodies), not simulation results.
No text, numbers, colour scales, logos, real products or people appear in any frame.

## Layout

| Folder | What |
|---|---|
| `kit/` | Studio, lights, materials, camera, flow lines, points, loops: shared by every shot |
| `objects/` | Wing, blade row, car, concept car, city: unbranded and invented |
| `shots/<id>/shot.py` | One script per picture or film |
| `renders/`, `masters/` | Output. Never in Git |

## Running

Blender 5.2 LTS, either as the Python module or the application:

    pip install bpy==5.2.5 numpy
    python shots/look_frame/shot.py --preview              # 960x540, quick
    python shots/look_frame/shot.py --final --look brand   # 1920x1080 Cycles still

    blender -b -P shots/look_frame/shot.py -- --final

Each render writes a `.json` next to the picture with its render time and settings.

## Shots

| Shot | What |
|---|---|
| `shots/look_frame` | Gate G-M0: the wing in the studio with flow lines. Looks: `brand` (the main look), `tech_dark` (brand toned down, technical media on dark sections), `tech_light` (technical media on light sections) |
| `shots/kit_check` | Quick previews of the blade row, car and city with flow lines, and a test that loops close. Not a deliverable |
| `shots/a01_blender` | Applications, Aerospace & Defence still (A-01), all in Blender: a generic twin-engine swept-wing transport research model (`shape.py` numbers, `model.py` meshes and the matte carbon-composite material with weave and panel seams) in a dark tunnel with perforated walls and floor and ceiling strip lights along the flow (`tunnel.py`). The smoke lines are computed, not drawn (`flow.py`, `lines.py`): potential flow round the fuselage (slender-body sources and doublets) plus a vortex-ring lattice on the wing and winglets with a relaxed free wake at 4 degrees angle of attack; lines traced with RK4: a sparse far-field rake, lines through points close to the body (round the nose, over and under the wing, along the flank) traced back to the rake plane and on downstream, and a tight ring just outboard of each tip that rolls up into the tip vortex; any line that touches the model is dropped and smoke is cleared from in front of the nose and cockpit. Smoke as soft layered tubes in `smoke.py`; model detail: panel seams, woven graphite, intakes with fan faces, framed cockpit panes, flap track fairings. Scene, render and the nose and wingtip close-ups (same camera, 2x, `--closeups`) in `still.py`; web copy, 4:3 crop and review copies in `post.py`. Outputs in `pilot/a01/` |
| `shots/a02_pilot` | Pilot for Applications, Automotive (A-02): A1 concept car in a dark wind tunnel, A2 the car with a framed flow panel over its rear half (light and dark floor) in `a1_cinematic.py` and `a2_panel.py`; B1 and B2 from the generated frames in `pilot/kling/` in `b_route.py` (badge-like marks taken off in `clean.py`; B2's outline, distance fields, surface field and lines are computed here; `b2-panel-v2` is the round 2 panel); C "The Model's View" from `pilot/kling/kling-c2-closeup.png` in `c_view.py` (photo in front of a soft seam, a point cloud lit by an illustrative blue-to-gold field behind it; depth and car mask from two open-source models run on the CPU with onnxruntime, see `models.py`; seams at 40, 55 and 70% of the car's length in frame; round 4 in `c_view_r4.py`: shut-line seam, points in scan rows, flow-led field, at 55 and 60%; round 5 in `c_view_r5.py`: paint and glass near black behind the seam with only the smoke kept, points on a grid that follows the body (ribs across the length axis, rings on wheels and arches), no glow at the seam, at 55%); the Home loop in `c_loop.py` from `pilot/kling/kling-c4-video.mp4` and its still (marks, emblem and wheel caps taken off with fixed masks in `loop_clean.py`; depth, car mask and points made once from the cleaned still and reused on every frame; 24 to 30 fps by optical flow; the seam sweeps 35 to 70% of the car's length and back once per 6 s loop; web MP4 and WebM at 1280x880 and 960x720, posters and a strip in `pilot/a02/check/`; full-quality masters stay local in `pilot/a02/loop/masters/`); the clean loop in `c_clean.py`: the same video and masks with no points and no seam, only a light grade towards the brand dark look, as `home-a02-loop-clean-*`; web copies, 4:3 checks and contact sheets in `sheet.py`. Outputs in `pilot/a02/`: PNG masters, WebP for the web, 4:3 checks |
