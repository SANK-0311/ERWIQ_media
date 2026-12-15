# Home hero film H-01

Five Kling clips (Kling paid plan, physics checked) cut into one 17.6 s film. Content unchanged
apart from one paint-out (below). The ending with the headline is made in code on the site, over black.

Build: `python shots/hero/build.py` (`--masters` stops after the lossless masters, `--reuse` encodes from them).

## Sources and trims

All in `home-hero/source/`, 1916x1080, 24 fps, 5.04 s each; audio not used.

| # | Shot | Source | Used | Speed | Notes |
|---|------|--------|------|-------|-------|
| 1 | City at dusk | `h01-1-city.mp4` | 0.50–4.50 s | 1x | slow aerial drift, no morphing |
| 2 | Airliner landing | `h01-2-airliner.mp4` | 1.04–5.04 s | 1x | the end: largest, wingtips still in frame |
| 3 | Cooling towers | `h01-3-towers.mp4` | 0.50–4.50 s | 1x | |
| 4 | Dam | `h01-4-dam.mp4` | 0.50–4.50 s | 1x | |
| 5 | Offshore wind | `h01-5-wind.mp4` | 1.00–4.00 s | 0.75x | slowed to 4 s; rotors about 17 → 13 rpm |

Wind slow motion: optical-flow frame interpolation (DIS flow both ways, occlusion-weighted blend,
`shots/hero/slowmo.py`); every fourth frame is a source frame. Waves move at the same 0.75x, no
retiming of their own.

## Marks and text

Checked on every clip: the four corners at full size, frames every 0.5 s, full-size close-ups of the
airliner, city towers, plant, dam and the near turbine, and the 30-frame contact sheet of the cut.

| Shot | Found | Done |
|------|-------|------|
| Wind | dark lettering on the near turbine's nacelle | painted out on every frame, tracked with the nacelle; blades passing in front untouched (`shots/hero/clean.py`) |
| Others | none | — |

## Edit

| | Time |
|---|---|
| Fade up from black | 0.0–0.8 s |
| Crossfades | 0.6 s, linear |
| Each shot | 4.0 s on screen, crossfades included |
| Fade to black | 16.6–17.6 s |
| Length | 17.6 s (file 423 frames = 17.625 s; the last frame is black) |

Shot times for the on-screen lines: `home-hero/timing.json` (`start`/`end` = on screen at all,
`full_from`/`full_to` = fully on screen, not fading).

## Grade (one shared grade, `shots/hero/grade.py`)

| Step | Setting |
|------|---------|
| Tone | one fixed curve per shot on linear luma (PCHIP); each shot's 1/5/25/50/75/95/99.5 % luma moves to the five-shot mean (log) by 40/50/60/60/60/60/60 % |
| Colour | none: colour ratios kept (city lights warm, dawn and dusk skies as shot); no blue or teal |
| Highlights | channels over white roll toward luma, no hard clip |
| Grain | luma only, 2.2 (8-bit) in the mid-tones, less in shadows and highlights, 0.6 px; new each frame |

Effect on the medians (linear luma): city 0.069 → 0.089, airliner 0.113 → 0.108, towers 0.280 → 0.156,
dam 0.096 → 0.102, wind 0.062 → 0.086.

## Exports (`home-hero/web/`)

| File | Size | Codec | Cap |
|------|------|-------|-----|
| `home-h01-16x9-1920x1080-av1.mp4` | 3.06 MB | AV1 (10-bit, grain synthesis) | 4 MB |
| `home-h01-16x9-1920x1080.mp4` | 3.88 MB | H.264 High, 2-pass | 4 MB |
| `home-h01-16x9-1920x1080.webm` | 3.86 MB | VP9, 2-pass | 4 MB |
| `home-h01-4x5-1080x1350-av1.mp4` | 1.60 MB | AV1 (10-bit, grain synthesis) | 2 MB |
| `home-h01-4x5-1080x1350.mp4` | 1.85 MB | H.264 High, 2-pass | 2 MB |
| `home-h01-16x9-poster.avif` / `.webp` | 142 / 124 KB | first full city frame (0.83 s) | 150 KB |
| `home-h01-4x5-poster.avif` / `.webp` | 85 / 73 KB | first full city frame (0.83 s) | 150 KB |

All video only, 24 fps, 423 frames. Sizes in MB = 10^6 bytes.

## Phone 4:5 crops

864x1080 from each 1920x1080 frame, scaled to 1080x1350; centre x per shot:

| Shot | Centre x | Keeps |
|------|----------|-------|
| City | 1000 | the towers |
| Airliner | 935 | fuselage, both engines, gear; the wingtips fall outside 4:5 |
| Towers | 1250 | both towers, chimney, plant |
| Dam | 1080 | all four spillways |
| Wind | 492 | the near turbine, whole rotor |

## Check

`home-hero/check/h01-contact-sheet.jpg`: 6 frames per shot, evenly over the part fully on screen.
`home-hero/check/h01-phone-crops.jpg`: 3 frames per shot from the 4:5 film.
