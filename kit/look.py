"""The one look (MEDIA_PLAN §4): palette and the studio variants."""
from dataclasses import dataclass

INK = "#0A0F1A"        # background
MEDIA = "#0B1222"      # the site's media colour: slot edges fall off to it
DEEP = "#05080F"       # deep tone
NAVY = "#1D2F4E"       # deep tone
KEY = "#BFD6F5"        # cool key light
GOLD = "#D9A441"       # rim light
GOLD_SOFT = "#E9C57C"  # heat glow
CORE = "#F5F5F7"       # flow-line core
BLUE = "#8DB8F2"       # flow-line tail, points


def srgb(hex_code):
    """Hex colour -> linear RGB tuple."""
    h = hex_code.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c)


@dataclass(frozen=True)
class Look:
    name: str
    backdrop: str            # what the camera sees behind everything
    floor: str               # floor tint under the subject
    edge: str                # frame edges fall off to this colour
    vignette: float          # 0 = none, 1 = edges fully reach `edge`
    ambient: float           # how much the backdrop lights the scene
    key: float               # key light power, relative
    rim: float               # gold rim power, relative
    fill: float              # fill power, relative
    haze: float              # 0..1 depth haze towards the backdrop
    bloom: float             # glow round bright lines
    line_core: str = CORE
    line_tail: str = BLUE
    line_emission: float = 4.0
    lines_dark: bool = False  # ink lines for light backgrounds
    floor_light: str = KEY    # colour of the soft pool of light on the floor
    shadow_floor: bool = False  # floor shows only the subject's shadow on the backdrop colour
    grain: float = 0.03       # light grain so dark gradients don't band
    contrast: str = "AgX - Medium High Contrast"


# Brand stories: cinematic, dark, atmospheric.
BRAND = Look("brand", backdrop=INK, floor=DEEP, edge=MEDIA, vignette=1.0, ambient=1.0,
             key=1.0, rim=1.0, fill=0.12, haze=0.55, bloom=0.5)

# Technical explanation: brighter key, little haze, crisp edges, neutral grey studio.
TECH_GREY = Look("tech_grey", backdrop="#2E3033", floor="#3A3C40", edge="#2E3033", vignette=0.0,
                 ambient=1.0, key=1.7, rim=0.7, fill=0.45, haze=0.08, bloom=0.15,
                 floor_light="#FFFFFF", contrast="AgX - Base Contrast")

# Technical explanation, option for slots on light sections.
TECH_LIGHT = Look("tech_light", backdrop="#E4E7EC", floor="#ECEEF2", edge="#E4E7EC", vignette=0.0,
                  ambient=0.3, key=1.3, rim=0.8, fill=0.4, haze=0.0, bloom=0.0,
                  line_core=NAVY, line_tail=BLUE, lines_dark=True, floor_light="#FFFFFF",
                  shadow_floor=True, grain=0.015,
                  contrast="AgX - Base Contrast")

LOOKS = {look.name: look for look in (BRAND, TECH_GREY, TECH_LIGHT)}
