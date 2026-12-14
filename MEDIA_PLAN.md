# 08 — Media Production Plan (videos, images, animations)

How every picture and film on the site is made. Owner, 8 Dec 2026: **we build the website first, then make the
media**; Blender first (scripts written and run by the coding agent), AI only where Blender falls short. What each
item must show is in `06_Media_Production_Brief.md`; this file is the plan for making it. Last update: 8 Dec 2026
(revised the same day after an outside review).

**The bar:** ambitious and aspirational, at the level of scale.com and PhysicsX. The pictures show where ERWIQ is
heading; the words and captions never claim a result.

---

## 1. At a glance

| Group | Count | How | When |
|---|---:|---|---|
| **To make** | **28** | 24 in Blender; 4 outdoor shots try Blender first, AI likely | After the site is built (phases M0–M6, §11) |
| Waiting for your CAD or real geometry | 8 | Blender, from your files | When you send them (07 X1–X3, ON3) |
| Optional, later | 4 | Blender, from real assets | Your call |
| Done | 41 | Already in the templates | Wired in during the build |
| Made in code | 13 | the site build (V1–V10) | During the build |

### The 28 to make

| # | ID | Page · slot | Kind | Route | Frame | Length | Effort | Phase |
|---|---|---|---|---|---|---|---|---|
| 1 | **H-01** | Home · hero | Video | Blender (Cycles) | 16:9 + 4:5 | 16 s loop | **L** | M1 |
| 2 | A-01 | Home · Applications: Aerospace & Defence | Video | Blender first, AI likely | 16:11 | 8 s loop | M | M4 |
| 3 | A-02 | Home · Applications: Automotive & Mobility | Video | Blender | 16:11 | 8 s loop | M | M2 |
| 4 | A-03 | Home · Applications: Energy & Industrial Machinery | Video | Blender | 16:11 | 8 s loop | M | M2 |
| 5 | A-04 | Home · Applications: Semiconductors & Electronics | Video | Blender | 16:11 | 8 s loop | M | M2 |
| 6 | A-05 | Home · Applications: Advanced Materials & Manufacturing | Video | Blender | 16:11 | 8 s loop | M | M2 |
| 7 | A-06 | Home · Applications: Medical Devices | Video | Blender | 16:11 | 8 s loop | M | M2 |
| 8 | A-07 | Home · Applications: Buildings & Cities | Video | Blender first, AI likely | 16:11 | 8 s loop | M | M4 |
| 9 | A-08 | Home · Applications: Robotics | Video | Blender | 16:11 | 8 s loop | M | M2 |
| 10 | A-09 | Home · Applications: Earth Systems & Energy Transition | Video | Blender first, AI likely | 16:11 | 8 s loop | M | M4 |
| 11 | V-01 | Home · Vision | Video | Blender (NASA Earth maps) | 16:9 + 9:16 | 16 s loop | M | M2 |
| 12 | IN-H01 | Industries · hero | Video | Blender | 16:9 + 9:16 | 16 s loop | M | M2 |
| 13 | AB-H01 | About · hero | Video | Blender | 16:9 + 4:5 | 16 s loop | M | M2 |
| 14–19 | P-D01…D06 | Platform · physics domains | Line art, inline SVG (no film, no photo) | **Drawn in code** on the site (§9.6) | 16:10 | still | S each | **Done** (14 Dec 2026) |
| 20–22 | AB-W01…W03 | About · Who We Are tiles | Still (loop optional) | Blender | 4:5 | still / 8 s | S each | M3 |
| 23 | AB-V01 | About · Vision strip "Understand" | Still | Blender | 3:4 | — | S | M3 |
| 24 | AB-V03 | About · Vision strip "Shape" | Still | Blender (A-09 scene) or AI | 3:4 | — | S | M4 |
| 25–28 | PA-M01…M04 | Partners · collaboration cards | Still (loop optional) | Blender | 16:9 | still / 8 s | S each | M3 |

13 videos and 15 stills. Effort: S = hours, M = a day or two, L = several rounds over a week.

---

## 2. Rules every item keeps

| Rule | What it means |
|---|---|
| Kind A only (06 §1) | Brand storytelling: no numbers, legends, colour bars or fields that look like results; no text or UI on screen |
| Ambition, not claims | A visual may show the vision (many systems, one direction); it never suggests that one ERWIQ model already handles them all |
| Caption | Every item is captioned "Illustration" on the site; its alt text says it is a conceptual illustration; never used as evidence of what a model does |
| What the flow lines are | Visual effects, not solutions. The Joukowski lines are idealised potential flow (no viscosity, not transonic, not CFD); the distance-field lines are an effect only. Captions never say "simulated" or "computed"; real results appear only as kind B (06 §1), labelled |
| No borrowed identity | No real manufacturer's product, livery, logo or shape; no real landmarks or skylines; no weapons |
| People | None in these 28. Footage of the team later would need you to change rule 8 (no founder or team details) |
| Confidential data | Never upload CAD, proprietary or institute geometry, unpublished results, customer data or datasets to an AI platform; AI tools get text prompts and our own style stills only |
| Safety | Never more than 3 flashes a second; no strobing; slow, steady motion |
| Licences | Only CC0 or free-to-use assets, and AI output only from a plan that allows commercial use; every asset logged (06 §18) |
| Repo rules | Media scripts follow the repo rules: author Santhosh Kumar, no mention of any AI assistant is pushed |

---

## 3. Tools and cost

| Tool | Used for | Cost | Note |
|---|---|---|---|
| **Blender** (current LTS) | All studio shots, films, stills | Free | Scenes built by Python scripts (no paid add-ons) |
| **Coding agent** | Writes the scripts, renders previews, looks at frames, encodes | Your plan | Strongest model for the hero |
| **ffmpeg**, `avifenc`, `cwebp` | Encode, grade, posters | Free | Homebrew |
| Poly Haven, ambientCG | Skies, textures, a few models | Free (CC0) | Logged per asset |
| NASA Blue Marble / Black Marble | Earth day and night maps (V-01) | Free, commercial use allowed by NASA Earth Observatory where no copyright is marked | Credit "NASA" on the site; no NASA name, logo or wording that suggests endorsement; check each map's page for a copyright note |
| AI free tiers (Kling, Google Flow) | **Tests only** for the 4 outdoor shots | Free | Free output is watermarked or not for commercial use: never on the site. Prompts and outputs may be reviewed or used for training |
| One paid AI month, only if needed | Finals of the outdoor shots Blender can't match | Kling Standard about $10, or Higgsfield Plus $49 (prices seen 7 Dec 2026) | Buy only after the free tests. Read the terms at purchase: commercial rights, training use, whether outputs are exclusive |
| Rented cloud GPU, if needed | Cycles 4K finals of the long films | Pay by the hour | Only if the Mac is too slow |

**Where to render**

| Place | For | Note |
|---|---|---|
| MacBook Air M3 | Previews (EEVEE) and most finals | Frames on an external SSD (the 256 GB disk fills fast) |
| Rented GPU | Cycles 4K finals of H-01, V-01, IN-H01, AB-H01 | A few hours each at most |
| IIT Bombay HPC | Only if its rules allow work for your company | Ask first; access ends after the M.Tech |

---

## 4. One look (from 06 §2, made exact)

| Item | Value |
|---|---|
| Background | Ink `#0A0F1A`; slot edges fall off to the site's media colour `#0B1222`, so every clip blends into its slot |
| Deep tones | `#05080F`, navy `#1D2F4E` |
| Key light | Cool, from upper left; colour near `#BFD6F5`; one key only |
| Rim light | Gold `#D9A441`, from behind, on edges |
| Flow lines | Thin emissive tubes: white core `#F5F5F7` fading through `#8DB8F2` to transparent |
| Heat | Faint warm glow, gold-soft `#E9C57C`; never a colour scale |
| Points (what a model reads) | Tiny dots `#8DB8F2` |
| Materials | Satin dark metal (wing, blades); deep satin graphite (car); matte warm grey (city, models); dark glass (layers) |
| Lens | 35 mm for wide shots, 50–85 mm for objects and macro; shallow depth of field only on macro shots |
| Camera | Slow track, push or orbit; constant speed with soft ease; never shakes, never stops hard, no cuts in loops |
| Frame rate | 30 fps everywhere, motion blur on |
| Colour | Blender AgX view; one 3D LUT `erwiq.cube`, tuned on the hero, is the **starting** grade for every clip; each shot may then be corrected (Earth, outdoor and technical shots will need it), and the set is checked side by side |
| Grain | A light temporal grain before encoding, so dark gradients don't band |
| Quiet areas | Each item names where text sits; that area stays dark and plain |

**Three families, one palette** (so the site doesn't look the same everywhere)

| Family | Items | Treatment |
|---|---|---|
| Brand stories | H-01, A-01…A-09, V-01, IN-H01, AB-H01, AB-V03 | Cinematic: dark, atmospheric, haze, slow camera |
| Technical explanation | AB-W01…W03, AB-V01, PA-M01…M04 | Clean and precise. On dark sections: the brand look toned down (brighter key, little haze, softer glow). On light sections: the light studio. The grey studio was dropped at G-M0 (11 Dec 2026) |
| Evidence (real work) | §10.1, §10.2 | Real geometry and labelled outputs only; plain, accurate light |

---

## 5. The Blender kit (built once in M0, reused everywhere)

Everything is a small Python file, run headless: `blender -b -P shots/<id>/shot.py -- --preview` (EEVEE,
960×540, every second frame) or `-- --final`.

| File | What it builds | Used in |
|---|---|---|
| `kit/studio.py` | Endless dark backdrop, floor fading to black, light haze | All |
| `kit/lights.py` | Key, gold rim, faint fill (§4) | All |
| `kit/materials.py` | Satin metal, graphite paint, matte models, dark glass, emissive lines, warm glow | All |
| `kit/camera.py` | Paths (track, push, orbit, closed loops), lens, depth of field, motion blur | All |
| `kit/flow.py` | Flow lines: exact Joukowski flow on airfoil sections (the site's own maths); surface-following flow from a distance field for 3D bodies (the Home illustration's method); vortex filaments for wingtips | H-01, A-01/02/03/07, AB-H01, AB-W02, AB-V01, PA-M02 |
| `kit/points.py` | Surface sampling points (what a model reads), appearing and fading | H-01, AB-H01, PA-M01 |
| `kit/loop.py` | Makes everything periodic: light pulses travel along lines with the clip's period; rotations in whole blade pitches; 4D noise moved in a circle | All loops |
| `objects/wing.py` | Unbranded swept wing from airfoil sections | H-01, A-01, AB-W03, AB-V01, PA-M01 |
| `objects/blade_row.py` | Turbine blade row (generic profiles, arrayed) | H-01, A-03 |
| `objects/blade_cooled.py` | One turbine blade with cooling-hole rows | AB-H01 |
| `objects/car.py` | Generic concept car body: smooth, no grille, no badge | H-01, A-02 |
| `objects/city.py` | Invented city block: instanced towers, few lit windows | H-01, A-07 |
| `objects/bracket.py`, `heatsink.py`, `coil.py`, `grain.py` | The physics-domain objects | Not needed: P-D02…D05 are drawn in code (§9.6) |
| `objects/lattice.py` | Periodic lattice part (gyroid or octet truss) | A-05, IN-H01 |
| `objects/robot_arm.py` | Six-axis arm from primitives, neutral colours | A-08, IN-H01 |
| `objects/turbine_wind.py`, `terrain.py` | Wind turbine, ridge, mist | A-09, AB-V03, IN-H01 |
| `objects/chip.py`, `stent.py`, `parts.py` | Die and board; stent and vessel; shaft and coupling, the four-state part | A-04, A-06, PA-M03/M04 |
| `objects/earth.py` | Earth with NASA maps, clouds, night lights, atmosphere shell | V-01 |

Render settings: EEVEE for previews and most finals; Cycles (Metal on the Mac, OptiX on a rented GPU) with
OpenImageDenoise for the four films; 16-bit PNG frames; masters in ProRes 422 HQ.

---

## 6. AI (only for what Blender can't match)

| Step | What |
|---|---|
| 1 | Blender attempt first (same kit) |
| 2 | Free-tier tests with the prompts below; compare with the Blender version side by side |
| 3 | Buy one month only for the shots AI clearly wins; make finals there |
| Consistency | Give the tool a style reference still from our Blender studio; same prompt skeleton; the same image as start and end frame to force a seamless loop |
| Grade | Every AI clip goes through `erwiq.cube` like the rest |
| Log | Tool, exact model, subscription tier, the terms' date, commercial-use permission, prompt, seed and date in 06 §18 |
| Never upload | Anything from the confidential-data rule (§2) |

Prompt skeleton (06 §5.4): `<shot>, <camera>, deep navy and black palette, cool key light, subtle gold rim light,
photoreal, calm, seamless loop, no text, no logos`. Negative: `text, numbers, logos, brand, people, faces, colour
bars, heat map, lens flare, fast motion, camera shake`.

---

## 7. Files and folders

| What | Where | In Git? |
|---|---|---|
| Blender scripts (kit, objects, shots) | `~/projects/ERWIQ_media/` (its own private repo) | Yes, small modular files |
| Frames and renders | `~/projects/ERWIQ_media/renders/<id>/` (external SSD) | No |
| Masters (ProRes) | `~/projects/ERWIQ_media/masters/` + a second backup | No |
| Web videos | Site repo `public/media/<page>/` | Yes (each ≤ 4 MB) |
| Posters and stills | Site repo `src/assets/media/<page>/`, each with an entry in `src/data/media.ts` | Yes |

Names (06 §4): `<page>-<id>-<slug>-<w>x<h>.<ext>`, e.g. `home-h01-hero-1920x1080.mp4`,
`home-a02-automotive-1600x1100.mp4`, `platform-pd03-heat-1600x1000.webp`.

---

## 8. Post-production (every clip)

| Step | How |
|---|---|
| Grade | `-vf lut3d=erwiq.cube` |
| Loop seam | Blender loops are exact by design; an AI clip that shows a seam gets a 0.5 s crossfade |
| Master | `ffmpeg -framerate 30 -i f/%04d.png -c:v prores_ks -profile:v 3 master.mov` |
| Web, every browser | `ffmpeg -i master.mov -an -vf "lut3d=erwiq.cube,noise=alls=2:allf=t,scale=1920:-2" -c:v libx264 -preset slow -crf 22 -profile:v high -pix_fmt yuv420p -movflags +faststart out.mp4` |
| Web, smaller (AV1) | `ffmpeg -i master.mov -an -vf "lut3d=erwiq.cube,scale=1920:-2" -c:v libsvtav1 -preset 4 -crf 34 -pix_fmt yuv420p10le -movflags +faststart out.av1.mp4` (the site offers it first, H.264 as the fallback) |
| Phone versions | Rendered with their own camera, not cropped, for H-01, V-01, IN-H01, AB-H01 |
| Poster | First frame → `poster.png` → AVIF and WebP (`avifenc`, `cwebp`), ≤ 150 KB |
| Sizes | 06 §3: hero ≤ 3 MB desktop, ≤ 1.5 MB phone; Applications loop ≤ 1.5 MB; Vision ≤ 4 MB / 2 MB; stills ≤ 200 KB |

**On the site (every video)**

| Rule | How |
|---|---|
| Poster first | The poster shows at once; the video loads only when its slot nears the viewport |
| One at a time | At most one video plays on screen; the rest show their poster |
| Off-screen | Paused when out of view or in a hidden tab |
| Saving data | With Save-Data on or a slow connection: posters only (07 B5) |
| Reduced motion | Poster only |
| Pause | A visible pause / play control on every video and every animation that runs more than 5 s (WCAG 2.2.2) |
| Home Applications | Only the selected industry's loop loads (one ≤ 1.5 MB at a time, never all nine) |

---

## 9. Every item in detail

### 9.1 H-01 — Home hero video ★ the most important shot

| Field | Plan |
|---|---|
| Job | The first thing every visitor sees. In three seconds: the ambition of physics AI across many engineered systems: where ERWIQ is heading, not a claim that one model already handles them all |
| Working title | "One flow, many systems": a single stream of light travels through four systems; the flow is the visual thread |
| Where | Full hero, behind the headline and supporting line; the header sits clear over it |
| Route | Blender, Cycles final; the strongest model, high effort |
| Frame | Desktop 16:9: master 3840×2160, web 1920×1080. Phone 4:5: own camera, master 2160×2700, web 1080×1350 |
| Length | 16 s seamless loop, 480 frames |
| Quiet area | Desktop: lower-left 45 % dark and plain (headline). Phone: lower half |
| Caption · alt | "Illustration" · "Illustration: flow lines around a wing, a turbine blade row, a car and a city." |

**Story beats**

| Time | Frames | What we see | Camera |
|---|---|---|---|
| 0–1.5 s | 1–45 | Dark studio; a sparse field of faint particles drifts left to right (the free stream) | Slow track right |
| 1.5–5 s | 46–150 | A swept wing comes out of the dark, gold rim along its leading edge. Its surface lights for a moment as a fine grid of points (what a model reads); the points fade as blue-white flow lines wrap it, faster and brighter over the upper surface; a soft tip vortex spirals away | Gentle push-in on the wing |
| 5–8.5 s | 151–255 | The vortex streak leads to a turbine blade row turning slowly; lines thread the passages; trailing edges warm to faint gold | Track continues; slight push |
| 8.5–12 s | 256–360 | The lines gather into one ribbon that drapes over an unbranded concept car, hug the roof and peel into a calm wake | Track continues, lower |
| 12–15 s | 361–450 | The camera rises; the wake becomes wind between the towers of a city block | Rise and slow track |
| 15–16 s | 451–480 | The lines leave the city and thin back into the same drifting particles as frame 1: the loop closes | Track settles |

| Field | Plan |
|---|---|
| Set | The four systems stand along one long dark set; dark volumes between them hide every change; no cuts |
| Loop | The particle field is periodic and identical at both ends; light pulses along the lines have a 16 s period; the blade row turns a whole number of pitches |
| Light | Cool key upper left, gold rim behind, faint fill, very light haze for depth |
| Materials | Wing and blades satin dark metal; car deep satin graphite; city matte warm grey; lines and points as §4 |
| Flow lines | 1,500–3,000 lines from `kit/flow.py`: exact Joukowski flow on the wing's sections; surface-following flow on the blade row, car and city |
| Avoid | Text, numbers, logos, real aircraft or car shapes, coloured result fields, lens flares, fast moves |

**Three directions first** (4 s each, EEVEE previews, 960×540); you pick one or a mix, then we make the full 16 s:

| Direction | Idea |
|---|---|
| A. Continuous track | The beats above: one long move through four systems |
| B. One stage | The camera slowly orbits one plinth; the flow stays while the object morphs wing → blade row → car → city |
| C. Points first | Each system first appears only as its points; the flow "reads" them and the solid surface forms; then the next |

| Field | Plan |
|---|---|
| Review bar | Side by side with the scale.com and PhysicsX heroes at 1440 and 390 px; the 20 craft items of PLAN §3.4; frame by frame for judder, banding and shimmer on thin lines; headline legible over it at both widths |
| On the site (V3) | Plays muted and inline over the code illustration once loaded; poster first; poster only under reduced motion; paused off-screen; see 07 B5 for slow connections |
| Files | `home-h01-hero-3840x2160.mov`, `home-h01-hero-mobile-2160x2700.mov`; web `home-h01-hero-1920x1080.mp4` + `.av1.mp4`, `home-h01-hero-mobile-1080x1350.mp4` + `.av1.mp4`; posters `.avif`, `.webp` |
| Budget | ≤ 3 MB desktop, ≤ 1.5 MB phone; if quality suffers we show you both and you decide |

### 9.2 A-01…A-09 — Applications loops (Home; Industries uses them later in a 4:3 crop)

Common to all nine:

| Field | Plan |
|---|---|
| Frame | 16:11; master 2200×1512, web 1600×1100; the subject stays inside the centre 4:3 (Industries crops to 4:3) |
| Length | 8 s seamless loop, 240 frames |
| Quiet area | None: the domain name and text sit below the stage |
| Loop | Camera on a small closed path (a few % of the frame); the motion comes from the subject (flow, rotation, build) with an 8 s period |
| Caption · alt | "Illustration" · "Illustration: " + the shot in one line |
| Budget | ≤ 1.5 MB each; poster ≤ 150 KB |
| Until made | The site shows the matching Industries still (07 B1); each loop replaces its still as it is made |
| Loading | Only the selected industry's loop loads, when the stage is in view (§8) |

| ID | Shot | Blender recipe | AI prompt (fallback) |
|---|---|---|---|
| A-01 Aerospace & Defence | Unbranded swept wing in cruise above a sea of clouds at blue hour; faint streaks off the wingtip | `wing.py` at 8 m semi-span; cloud sea as a noise volume; low blue-hour sky; tip vortex from `flow.py`; Cycles (volumes) | Slow tracking shot alongside an unbranded swept aircraft wing in cruise above a sea of clouds at blue hour, faint thin luminous airflow streaks trailing from the wingtip + skeleton. Avoid: airline livery, real aircraft, weapons |
| A-02 Automotive & Mobility | Concept car in a dark wind tunnel; thin smoke lines over the roof and down the rear | `car.py` on a plinth; tunnel walls dark with faint ribs; smoke lines from `flow.py` as soft white wisps | Unbranded concept car in a dark wind tunnel, thin white smoke lines flowing over the roof and down the rear, slow dolly from front three-quarter + skeleton. Avoid: badges, real car models |
| A-03 Energy & Industrial Machinery | Turbine blade row turning slowly in a dark machine hall; heat shimmer behind; gold glints on blade edges | `blade_row.py`, one blade pitch per 8 s; refractive shimmer from looping noise; gold rim on edges | Turbine blade row turning slowly in a dark machine hall, soft heat shimmer behind, gold glints on blade edges, slow push toward the blades + skeleton. Avoid: brand plates, real engines |
| A-04 Semiconductors & Electronics | Macro of a chip die on a dark board; soft warm glow spreading from small hotspots | `chip.py`: die with a procedural pattern (no text, no marks); hotspots breathe once per loop; shallow focus | Macro of an unmarked silicon chip die on a dark circuit board, a soft warm glow spreading slowly from small hotspots, slow push-in, shallow focus + skeleton. Avoid: colour bars, temperatures, brand marks |
| A-05 Advanced Materials & Manufacturing | Metal 3D printer building a lattice part layer by layer; thin glowing melt line | `lattice.py` revealed by a rising plane with a glowing melt line; the camera rises one lattice cell per 8 s, so the frame repeats exactly | Macro of a metal 3D printer building a lattice part layer by layer, a thin glowing melt line tracing the top layer, slow lateral move + skeleton. Avoid: spark bursts, machine brand |
| A-06 Medical Devices | Abstract macro: metal stent inside a translucent vessel; cells drifting through in slow pulses | `stent.py`: diamond-cell stent in a translucent tube; cells as soft amber discs, evenly spaced, moving one spacing per loop | Abstract macro of a metal stent inside a translucent vessel, soft cells drifting through in slow pulses, slow push along the vessel + skeleton. Avoid: anything graphic or surgical |
| A-07 Buildings & Cities | Aerial view of an invented city at dusk; faint wind streaks between towers | `city.py`, dusk sky (CC0 HDRI), streaks from `flow.py`; stylised. AI likely more photoreal | Aerial view of an invented modern city at dusk, faint luminous wind streaks moving between towers, slow drone push + skeleton. Avoid: real skylines, landmarks |
| A-08 Robotics | Unbranded six-axis arm placing a part with precision in a dark studio | `robot_arm.py`: pick-and-place cycle that returns to its start in 8 s; slow sway of ±10° | Unbranded industrial robot arm placing a metal part with precision in a dark studio, slow orbit + skeleton. Avoid: brand colours such as a well-known orange |
| A-09 Earth Systems & Energy Transition | Wind farm on a ridge at sunrise; mist in the valley; blades turning slowly | `terrain.py` + `turbine_wind.py` (120° per 8 s), mist volume, sunrise sky. AI likely more photoreal | Wind farm on a ridge at sunrise, mist in the valley, blades turning slowly, slow drone orbit + skeleton. Avoid: real turbine brands |

### 9.3 V-01 — Vision film (Home)

| Field | Plan |
|---|---|
| Job | The ambition at planet scale, under "Our Vision" text |
| Route | Blender: `earth.py` with NASA Blue Marble (day), Black Marble (night lights), a cloud layer and a thin atmosphere shell (maps from NASA Earth Observatory; §3) |
| Credit | Caption "Illustration · Earth imagery: NASA"; no NASA name or logo anywhere else |
| Frame | 16:9 master 3840×2160, web 1920×1080; phone 9:16 own camera, web 1080×1920 |
| Length | 16 s seamless loop |
| Shot | Earth from low orbit at dawn: sunlight sweeping across clouds and oceans, city lights fading on the night side, a thin bright atmosphere line |
| Camera | Very slow drift on a closed path; the terminator and clouds move with a 16 s period |
| Quiet area | Centre dark (text sits there): horizon low or at the top edge; phone: horizon in the lower third |
| Avoid | Recognisable country outlines centred under the text; satellites; text |
| Alt | "Illustration: Earth from orbit at dawn." |
| AI prompt (fallback) | 06 §5.5 |
| Budget | ≤ 4 MB desktop, ≤ 2 MB phone |

### 9.4 IN-H01 — Industries hero film

| Field | Plan |
|---|---|
| Job | "Physics AI across industries": the same physics in many systems |
| Route | Blender, reusing the domain and Applications scenes |
| Frame | 16:9 web 1920×1080; phone 9:16 1080×1920 (own camera) |
| Length | 16 s seamless loop |
| Quiet area | Left 45 % and lower third dark (desktop); lower half (phone) |
| Beats | Five short scenes (2.5 s each) passing through darkness: airflow round a body → heat rising off fins → a lattice's structure → field lines round a coil → a robot joint turning; the last 3.5 s end on a wind-turbine rotor in studio light, then fade to dark into frame 1 |
| Caption · alt | "Illustration" · "Illustration: airflow, heat, material structure, magnetic field lines and motion, ending on a wind turbine." |
| Until made | The nine sector stills shown in turn (V4) |

### 9.5 AB-H01 — About hero film

| Field | Plan |
|---|---|
| Job | Abstract physics settling into a real engineering system: "from understanding to engineering" |
| Route | Blender (`points.py`, `flow.py`, `blade_cooled.py`) |
| Frame | 16:9 web 1920×1080; phone 4:5 1080×1350 (own camera) |
| Length | 16 s seamless loop |
| Quiet area | Lower-left 45 % (desktop); lower half (phone) |
| Beats | 0–6 s: drifting flow lines, a sparse lattice of points and a warm glow, scattered. 6–11 s: they settle onto a turbine blade: the points become its surface, the lines wrap it, the glow sits on the leading edge. 11–16 s: it holds, then dissolves back into the field |
| Caption · alt | "Illustration" · "Illustration: flow lines, points and heat settling into a turbine blade." |

### 9.6 P-D01…D06 — Platform physics-domain tiles (drawn in code)

**Owner, 14 Dec 2026:** the six tiles are precise line art calculated from closed-form physics, so the page reads as
computational physics, not hardware. The photo set made for Platform is **parked, unused**, in
`ERWIQ_media/platform/parked/`. The Blender recipes that stood here (wing, bracket, heat sink, coil, polished grains,
cooled blade) are dropped.

Common: 16:10 inline SVG (320 × 200 units), drawn at build, no JavaScript, 8 kB or less each. One gold accent per
drawing; no letters, numbers, legends or colour scales, only arrows and the dot and cross of the wires. Caption
"Illustration". Code: `src/lib/physics/` (one file per drawing) through `DomainDrawing.astro`; the physics is held by
`tests/unit/domain-physics.test.ts`.

| ID | Domain | What is drawn | In gold |
|---|---|---|---|
| P-D01 | Fluid Mechanics | Potential flow past a spinning cylinder (uniform stream, doublet, clockwise vortex, Γ/(4πUa) = 0.5); streamlines at equal steps of the stream function | The two stagnation points, at −30° and −150° |
| P-D02 | Solid Mechanics | Kirsch's plate with a circular hole under horizontal tension; the two families of principal stress trajectories | The two points where the hoop stress is three times the pull |
| P-D03 | Thermodynamics & Heat Transfer | Laplace's equation in a rectangular plate with a hot top edge (Fourier series); isotherms at equal steps, heat-flow lines from the harmonic conjugate | The hot edge |
| P-D04 | Electromagnetics | Two long parallel wires with opposite currents; field lines as contours of ln(r₂/r₁) at equal steps | The wire whose current comes towards the eye |
| P-D05 | Materials Science | Polycrystal grains: Voronoi cells from a fixed seed, relaxed twice, hatched along each grain's own direction | One grain |
| P-D06 | Multiphysics Systems | A thick-walled tube with a hot bore in cross flow: potential flow outside; in the wall the exact conduction solution for a surface colder on the upstream side (T = T̄ + ε cos θ), so the isotherms are closed rings shifted downstream, with heat-flow ticks square to them | The bore; the isotherms in gold-soft |

### 9.7 About tiles and panels

| ID | Slot | Frame | Blender recipe | Alt |
|---|---|---|---|---|
| AB-W01 | Who We Are: "Artificial intelligence" | 4:5, 1200×1500 (loop optional) | Five dark glass planes stacked (as Home's Technology stack); a faint banded light rises through the layers, each catching more detail | "Illustration: layered glass planes picking up a faint pattern." |
| AB-W02 | "Computational physics" | 4:5 | An airfoil section with a fine generic mesh drawn round it (thin lines, gold-soft at the wall, fading out) and faint flow lines through it; not the real RAE 2822 mesh | "Illustration: a computational mesh and flow lines around a wing section." |
| AB-W03 | "Engineering" | 4:5 | The hero's turbine blade row in studio light, slow turntable (one pitch per loop) or a still | "Illustration: a turbine blade row in studio light." |
| AB-V01 | Vision strip: "Understand" | 3:4, 1200×1600 still | Flow lines drawing themselves round the wing section from the left, caught half-formed; a few points glowing at the leading edge | "Illustration: a flow field taking shape around a wing section." |
| AB-V03 | Vision strip: "Shape" | 3:4 still | A-09's wind turbine at dusk (same scene, still); AI if A-09 goes to AI | "Illustration: a wind turbine turning at dusk." |

Keep W01–W03 and V01, V03 in one grade so they read as one set.

### 9.8 PA-M01…M04 — Partners collaboration cards

Common: 16:9, 1600×900 still (loop optional); one grade for the four; caption "Illustration".

| ID | Card | Blender recipe |
|---|---|---|
| PA-M01 | Academic and Research | A generic half-wing model on its sting in a dark wind-tunnel test section; a faint mesh drawn on its surface. No equations: no text on screen (07 B7) |
| PA-M02 | Industry | A generic turbine casing cut open; blades visible; faint flow lines threading the stages |
| PA-M03 | Technology | A shaft sliding into a precision coupling and seating; one soft gold glint at contact |
| PA-M04 | Joint R&D | One part in four states on a dark bench, left to right: raw block → sections with measurement points → refined shape → finished part in light |

---

## 10. Waiting for your files, optional, done, in code

### 10.1 Waiting for your CAD or real geometry (8)

All kind B: real geometry only; flow only if it is your real, labelled result; privacy review before use.

| ID | What | Needs | How |
|---|---|---|---|
| D-02, X-C02 | Wing, pylon and store: 3/4 view, slow turntable | 07 X1 | Blender, one 3840×2160 master, two crops (06 §7.2) |
| D-03, X-C03 | Propeller blade set, slow rotation | 07 X2 | Same |
| D-04, X-C04 | Fixed-wing eVTOL UAV, slow orbit | 07 X3 | Same |
| R-P02 | Research card: the study's real blade geometry | The propeller study's blade | Blender still, 2:1 |
| ON-H03 | eVTOL page hero and related cards | 07 ON3 | Blender still, 16:10 |

### 10.2 Optional, later (4)

| ID | What | How |
|---|---|---|
| P-H01 | Platform hero: model modules rising onto one foundation slab (the code version stands in) | Blender |
| X-H01 | Demonstrations hero: geometry → mesh → field for all four demos | Blender, after 10.1 |
| R-H01 | Research hero: RAE 2822 geometry → points → predicted Mach field (real assets) | Blender, privacy review |
| TA-H02 | Transonic Airfoil hero film from the same real assets | Blender, privacy review |

### 10.3 Done (41)

"Review" = the owner's privacy review before launch (07 B3).

| Page | Items | Count | Review |
|---|---|---:|---|
| Home | C-01 design wall; D-01 GeoTransolver Mach still | 2 | D-01 |
| Platform | P-R01…R04 renders; P-O01 Mach still | 5 | P-O01 |
| Demonstrations | X-R01 RAE 2822 render; X-C01 Mach still | 2 | Both |
| About | AB-V02 design wall | 1 | — |
| Partners | PA-H01 glass discs (live in code) | 1 | — |
| Industries | IN-01…IN-09 sector stills | 9 | — |
| Research | R-M01…M05 step panels | 5 | Yes |
| Resources | RS-H01 three layers; RS-C01…C03 explainer stills | 4 | RS-C01…C03 |
| Transonic Airfoil | TA-H01, TA-P01…P03, TA-M01…M03, TA-D01, TA-D02 | 9 | Yes |
| Ongoing pages | ON-H01 wing-store render, ON-H02 propeller render | 2 | — |
| 404 | NF-H01 live flow | 1 | — |

### 10.4 Made in code (13)

| Item | Page | Prompt |
|---|---|---|
| Flow-line illustration (the hero's fallback) | Home | V3 |
| Design wall reveal; word reveals; glass-layer stack | Home | V3 |
| Applications stage stills (until A-01…A-09) | Home | V3 |
| Live flow with the "404" particles | 404 | V3 |
| Stacking demonstration cards | Demonstrations | V4 |
| Sector stills in turn (until IN-H01) | Industries | V4 |
| Sticky sector pictures | Industries | V4 |
| Three airfoil layers coming apart | Resources | V5 |
| Statement words lighting up; sticky step panel | Research | V5 |
| Glass discs sliding together | Partners | V6 |
| Mach field sweeping in | Transonic Airfoil | V8 |
| Open Graph pictures (S-01) | All | V10 |
| The six physics-domain drawings, P-D01…D06 (§9.6) | Platform | 14 Dec 2026 |

---

## 11. Order of work (after the site is built, G-V10)

| Phase | Work | Model · effort | Gate |
|---|---|---|---|
| M0 Set-up | Blender and ffmpeg on the Mac; `ERWIQ_media` repo; the kit (§5); one "look frame" still in the studio | Standard model · high | **G-M0:** you approve the look frame |
| M1 Hero | Three 4 s directions → your pick → full 16 s desktop and phone → final | Strongest model · high | **G-M1:** you, plus a craft review side by side with scale.com and PhysicsX |
| M2 Films and studio loops | IN-H01, AB-H01, V-01, A-02…A-06, A-08 | Standard model · high | G-M2: you |
| M3 Stills | AB-W01…W03, AB-V01, PA-M01…M04 | Standard model · medium | G-M3: you |
| M4 Outdoor shots | A-01, A-07, A-09, AB-V03: Blender first, free AI tests, a paid month only if needed | Standard model · high | G-M4: you pick Blender or AI per shot |
| M5 Post | `erwiq.cube` on everything; encodes, phone versions, posters, sizes (§8) | Standard model · medium | Sizes within §8 |
| M6 Into the site | A prompt (written then) wires every file into its slot, replaces the stand-ins, records each in `src/data/media.ts`, checks budgets | Standard model · medium | Craft review (CR) of the pages with media |

The prompts for M0–M6 are written when production starts, in the same form as `PROMPTS_website_v2.md`.

---

## 12. Checks for every clip and still

| Check | Pass when |
|---|---|
| First frame | Works as a still (it is the poster and the reduced-motion view) |
| Loop | Played three times in a row, the seam can't be seen |
| Quiet area | Stays dark and plain; the text over it reads at 1440 and 390 px |
| Flashes | None; nothing brighter than the rest pulsing faster than once a second |
| Content | No text, numbers, logos, brands, real products, people or result-like colours |
| Look | Palette and light of §4; `erwiq.cube` applied |
| Image | No banding in dark gradients (phone at full brightness); thin lines don't shimmer |
| Size | Within §8 |
| Playback | iPhone Safari, Android Chrome, desktop Chrome, Safari and Firefox |
| Records | Alt text and caption set; licence and prompt logged (06 §18) |

---

## 13. Decisions for you (07 §19)

| # | Question | Default |
|---|---|---|
| B5 | The hero video (about 3 MB) is more than the 1.0 MB "before scrolling" budget of PLAN §12.5 | The poster counts in the budget; the video starts once the page is idle, and not with Save-Data on or on slow connections |
| B6 | Platform domain tiles: stills or loops | **Decided (owner, 14 Dec 2026):** stills, drawn in code from closed-form physics (§9.6); no loops |
| B7 | PA-M01 brief mentions equations, but no text may appear on screen | No equations; the objects carry the idea |
