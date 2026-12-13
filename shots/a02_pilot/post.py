"""Post steps for the A-02 pilot stills, outside Blender: reading and writing 16-bit masters,
the brand grade for outside images, the framed physics panel, the 4:3 centre-crop check, WebP
copies and the "Illustration" caption chip for previews (the site draws its own MediaCaption,
so the chip is never baked into a master or a web file).

No text or numbers go into any image except that one caption word on preview copies."""
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = (1600, 1100)
INK = np.array([0x0A, 0x0F, 0x1A]) / 255.0
MEDIA = np.array([0x0B, 0x12, 0x22]) / 255.0
FONT = "/usr/share/fonts/opentype/inter/Inter-Medium.otf"


# files ---------------------------------------------------------------------------------
def read(path):
    """Image as float RGB(A) in 0..1, from an 8- or 16-bit file."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    img = img.astype(np.float64) / scale
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    order = [2, 1, 0, 3] if img.shape[2] == 4 else [2, 1, 0]
    return img[..., order]


def write_png16(path, rgb):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = np.clip(rgb[..., :3], 0.0, 1.0)
    cv2.imwrite(path, (out[..., ::-1] * 65535.0 + 0.5).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 6])


def to8(rgb, dither=True):
    x = np.clip(rgb[..., :3], 0.0, 1.0) * 255.0
    if dither:                                    # so dark gradients don't band in 8 bits
        x = x + np.random.default_rng(3).uniform(-0.5, 0.5, x.shape)
    return np.clip(x + 0.5, 0, 255).astype(np.uint8)


def write_webp(path, rgb, quality=88):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(to8(rgb)).save(path, "WEBP", quality=quality, method=6)


# framing -------------------------------------------------------------------------------
def crop_16_11(img, centre_x=None, top=None, height=None):
    """Largest 16:11 crop (or one `height` tall), centred on `centre_x`, resized to 1600x1100."""
    h, w = img.shape[:2]
    ch = height or min(h, int(w * 11 / 16))
    cw = int(round(ch * 16 / 11))
    cx = w / 2 if centre_x is None else centre_x
    x0 = int(round(np.clip(cx - cw / 2, 0, w - cw)))
    y0 = int(round((h - ch) / 2 if top is None else top))
    part = img[y0:y0 + ch, x0:x0 + cw]
    return cv2.resize(part, SIZE, interpolation=cv2.INTER_AREA), (x0, y0, cw, ch)


def centre_4_3(img):
    """The centre 4:3 crop that Industries uses (MEDIA_PLAN §9.2)."""
    h, w = img.shape[:2]
    cw = int(round(h * 4 / 3))
    x0 = (w - cw) // 2
    return img[:, x0:x0 + cw]


# grade ---------------------------------------------------------------------------------
def luma(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def brand_grade(rgb, saturation=0.8, cool=0.06, depth=1.12):
    """Grade an outside image (display sRGB, 0..1) towards the brand dark look (MEDIA_PLAN §4):
    quieter colour, cooler mid tones, a touch deeper, and blacks that rest on ink rather
    than pure black. A colour grade only: nothing is added to the picture."""
    x = rgb[..., :3]
    y = luma(x)[..., None]
    x = y + (x - y) * saturation
    mids = 1.0 - np.abs(2.0 * y - 1.0)
    x = x * (1.0 + np.array([-cool, -0.15 * cool, cool]) * mids)
    x = np.clip(x, 0.0, 1.0) ** depth
    return np.clip(x + INK * (1.0 - x), 0.0, 1.0)


# the physics panel -------------------------------------------------------------------------
def over(base, layer, alpha):
    a = np.clip(alpha, 0.0, 1.0)[..., None]
    return base * (1.0 - a) + layer * a


def frame_mask(shape, rect):
    """Mask of the panel's inside, rect = (x0, y0, x1, y1) in pixels."""
    m = np.zeros(shape[:2])
    x0, y0, x1, y1 = rect
    m[y0:y1, x0:x1] = 1.0
    return m


def draw_frame(rgb, rect, colour=(1.0, 1.0, 1.0), opacity=0.9):
    """A thin white 1 px frame, like an inspection window."""
    out = rgb.copy()
    x0, y0, x1, y1 = rect
    c = np.array(colour)
    for sl in ((slice(y0, y0 + 1), slice(x0, x1)), (slice(y1 - 1, y1), slice(x0, x1)),
               (slice(y0, y1), slice(x0, x0 + 1)), (slice(y0, y1), slice(x1 - 1, x1))):
        out[sl] = out[sl] * (1.0 - opacity) + c * opacity
    return out


# caption chip (previews only) ---------------------------------------------------------------
def caption_chip(rgb8, word="Illustration", scale=1.0):
    """The site's caption, drawn for review only: a small dark pill bottom-left."""
    img = Image.fromarray(rgb8).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    size = int(round(15 * scale))
    font = ImageFont.truetype(FONT, size)
    tw = d.textlength(word, font=font)
    pad_x, pad_y, margin = int(10 * scale), int(5 * scale), int(16 * scale)
    h = size + 2 * pad_y
    x0, y1 = margin, img.size[1] - margin
    d.rounded_rectangle((x0, y1 - h, x0 + tw + 2 * pad_x, y1), radius=h // 2, fill=(10, 15, 26, 170),
                        outline=(255, 255, 255, 40))
    d.text((x0 + pad_x, y1 - h / 2), word, font=font, fill=(245, 245, 247, 230), anchor="lm")
    return np.array(Image.alpha_composite(img, layer).convert("RGB"))
