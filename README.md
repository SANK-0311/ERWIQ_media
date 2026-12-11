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
| `objects/` | Wing, blade row, car, city: unbranded and invented |
| `shots/<id>/shot.py` | One script per picture or film |
| `renders/`, `masters/` | Output. Never in Git |

## Running

Blender 5.2 LTS, either as the Python module or the application:

    pip install bpy==5.2.5 numpy
    python shots/look_frame/shot.py --preview              # 960x540, quick
    python shots/look_frame/shot.py --final --look brand   # 1920x1080 Cycles still

    blender -b -P shots/look_frame/shot.py -- --final

Each render writes a `.json` next to the picture with its render time and settings. A film
(`kit/sequence.py`) renders its frames one by one, encodes an MP4 with ffmpeg and writes the
total and per-frame render times next to it:

    python shots/h01_hero/a_track.py                     # renders/h01_hero/home-h01-a-track-960x540.mp4
    python shots/h01_hero/b_stage.py --frames 1,30,60    # a few frames only, to check framing

## Shots

| Shot | What |
|---|---|
| `shots/look_frame` | Gate G-M0: the wing in the studio with flow lines. Looks: `brand` (the main look), `tech_dark` (brand toned down, technical media on dark sections), `tech_light` (technical media on light sections) |
| `shots/kit_check` | Quick previews of the blade row, car and city with flow lines, and a test that loops close. Not a deliverable |
| `shots/h01_hero` | Gate G-M1, first step: the Home hero's three 4 s directions as previews (960x540, 15 fps, Cycles with denoise). `a_track.py` continuous track, `b_stage.py` one stage, `c_points.py` points first; `stage.py` and `systems.py` are what they share |
