# Partners page stills

| | |
|---|---|
| Source tool | ChatGPT image generation |
| Source date | 14 Dec 2026 (PA-M04 replaced the same day by `pa-m04-joint-rd-v2.png`) |
| Sources | `partners/source/pa-m0N-*.png` (1671-1672 x 941) |
| Outputs | `partners/web/pa-m0N-*.{png,avif,webp}`, 1600 x 900 (16:9) |
| Contact sheet | `partners/check/partners-contact-sheet.jpg` (620 px row, then full size) |
| Script | `shots/partners/partners.py` |

Physics and content were checked before grading and are not changed.

## The four stills

| Still | Shows | Clean-up | Crop |
|---|---|---|---|
| PA-M01 research | Water tunnel: dye streamlines pass a cylinder and roll up into a von Kármán vortex street | none needed | full frame |
| PA-M02 industry | Large machined hydro turbine runner on a stand in a factory hall | garbled label on the crane hoist block painted out | full frame |
| PA-M03 technology | A compute node half drawn out of a rack in a data hall, cool air mist | none needed | full frame |
| PA-M04 joint R&D | Laser beam split by a cube beam splitter on an optical research bench, optics on mounts along the beam path | none needed | full frame |

## Grade (same numbers for all four)

| Step | Setting |
|---|---|
| Exposure and contrast | luma percentiles 2 / 10 / 50 / 90 / 99 mapped to 0.006 / 0.026 / 0.125 / 0.40 / 0.78 (monotone curve, colour ratios kept) |
| Cast match | mid-tone Lab a*, b* moved 60 % toward (-4, -12), warm areas excluded |
| Cool key | white balance 0.94 / 1.00 / 1.07 (R / G / B) on mids and highlights |
| Navy ground | shadows below luma 0.30 take navy (0.055, 0.105, 0.200), up to 30 % |
| Gold on edges only | broad warm areas keep 45 % of their saturation; warm edges and rims keep it all |

## Web files

| Still | PNG master | AVIF | WebP |
|---|---|---|---|
| PA-M01 | 1.49 MB | 124 KB | 82 KB |
| PA-M02 | 1.57 MB | 136 KB | 94 KB |
| PA-M03 | 1.52 MB | 121 KB | 100 KB |
| PA-M04 | 1.66 MB | 151 KB | 110 KB |

AVIF and WebP at quality 86 (limit 200 KB each).
