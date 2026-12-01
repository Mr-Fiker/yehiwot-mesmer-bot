import os
import math
from PIL import Image, ImageDraw, ImageFont, ImageFilter

OUTPUT_PP = "yehiwot_mesmer_pp_final.jpg"
FONT_FILE = "NotoSansEthiopic-Bold.ttf"


def get_amharic_font(size):
    if os.path.exists(FONT_FILE):
        return ImageFont.truetype(FONT_FILE, size)
    for fallback in [
        "C:\\Windows\\Fonts\\ebrima.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansEthiopic-Bold.ttf",
    ]:
        if os.path.exists(fallback):
            return ImageFont.truetype(fallback, size)
    return ImageFont.load_default()


def _smooth_line(draw, pts, fill, width):
    if len(pts) >= 2:
        draw.line(pts, fill=fill, width=width, joint="curve")


def build_modern_profile_picture(size=1400):
    """Generates a bold, soulful, high-contrast 1:1 profile picture for Facebook and TikTok."""
    img = Image.new("RGBA", (size, size), (6, 7, 10, 255))
    cx, cy = size // 2, size // 2

    # 1. Warm golden radial spotlight + soft upper-left light beam
    ambient = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    adraw = ImageDraw.Draw(ambient)
    for r in range(560, 30, -18):
        alpha = max(3, int(42 * ((1.0 - r / 560.0) ** 1.35)))
        adraw.ellipse([(cx - r, cy - r - 45), (cx + r, cy + r - 45)], fill=(251, 191, 36, alpha))

    adraw.polygon(
        [(int(size * 0.14), 0), (int(size * 0.42), 0), (int(size * 0.80), size), (int(size * 0.40), size)],
        fill=(251, 191, 36, 16),
    )
    ambient = ambient.filter(ImageFilter.GaussianBlur(radius=30))
    img = Image.alpha_composite(img, ambient)

    # 2. Crisp double gold halo ring + orbital sparkles
    ring_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    rdraw = ImageDraw.Draw(ring_layer)
    outer_r = int(size * 0.42)
    inner_r = int(size * 0.402)
    rdraw.ellipse([(cx - outer_r, cy - outer_r), (cx + outer_r, cy + outer_r)], outline=(251, 191, 36, 235), width=7)
    rdraw.ellipse([(cx - inner_r, cy - inner_r), (cx + inner_r, cy + inner_r)], outline=(254, 240, 138, 110), width=2)

    for ang_deg, sz in [(-35, 11), (28, 9), (150, 8)]:
        ang = math.radians(ang_deg)
        sx = cx + int(math.cos(ang) * outer_r)
        sy = cy + int(math.sin(ang) * outer_r)
        rdraw.ellipse([(sx - sz, sy - sz), (sx + sz, sy + sz)], fill=(254, 249, 195, 255))

    ring_glow = ring_layer.filter(ImageFilter.GaussianBlur(radius=10))
    img = Image.alpha_composite(Image.alpha_composite(img, ring_glow), ring_layer)

    draw = ImageDraw.Draw(img)

    # Clean golden horizon arc/line
    horizon_y = cy + 250
    draw.line([(cx - 410, horizon_y), (cx + 410, horizon_y)], fill=(251, 191, 36, 175), width=5)

    # 3. Bold, soulful minimalist 2D character
    px = cx - 105
    head_cy = cy - 125
    hr = 144
    lw = 10

    # Head + smooth curved hair tuft
    draw.ellipse([(px - hr, head_cy - hr), (px + hr, head_cy + hr)], fill=(8, 9, 12, 255), outline=(255, 255, 255, 255), width=lw)
    _smooth_line(
        draw,
        [(px - 22, head_cy - hr + 6), (px - 2, head_cy - hr - 38), (px + 34, head_cy - hr - 24), (px + 14, head_cy - hr + 8)],
        fill=(255, 255, 255, 255),
        width=7,
    )

    # Expressive eyes with warm catchlights
    draw.ellipse([(px - 82, head_cy - 36), (px - 10, head_cy + 36)], fill=(255, 255, 255, 255))
    draw.ellipse([(px + 14, head_cy - 36), (px + 86, head_cy + 36)], fill=(255, 255, 255, 255))
    draw.ellipse([(px - 52, head_cy - 14), (px - 22, head_cy + 16)], fill=(7, 8, 10, 255))
    draw.ellipse([(px + 42, head_cy - 14), (px + 72, head_cy + 16)], fill=(7, 8, 10, 255))
    draw.ellipse([(px - 48, head_cy - 12), (px - 39, head_cy - 3)], fill=(255, 255, 255, 255))
    draw.ellipse([(px + 46, head_cy - 12), (px + 55, head_cy - 3)], fill=(255, 255, 255, 255))

    # Gentle, thoughtful eyebrows (calm rather than stern)
    _smooth_line(draw, [(px - 78, head_cy - 54), (px - 46, head_cy - 60), (px - 14, head_cy - 54)], fill=(255, 255, 255, 255), width=6)
    _smooth_line(draw, [(px + 16, head_cy - 54), (px + 48, head_cy - 60), (px + 82, head_cy - 52)], fill=(255, 255, 255, 255), width=6)

    # Soft, calm expression line
    _smooth_line(draw, [(px - 18, head_cy + 84), (px + 4, head_cy + 80), (px + 24, head_cy + 85)], fill=(235, 235, 240, 255), width=5)

    # Coat shoulders, lapels & gold accent
    sh_y = head_cy + hr + 16
    draw.polygon(
        [(px - 96, sh_y), (px + 96, sh_y), (px + 136, horizon_y), (px - 136, horizon_y)],
        fill=(8, 9, 12, 255),
        outline=(255, 255, 255, 255),
        width=lw,
    )
    _smooth_line(draw, [(px - 28, sh_y + 4), (px, sh_y + 92), (px + 28, sh_y + 4)], fill=(251, 191, 36, 240), width=5)

    # Glowing Ethiopian gold reaching hand
    arm_y = sh_y + 56
    _smooth_line(
        draw,
        [(px + 96, arm_y), (px + 172, arm_y + 20), (px + 252, arm_y + 8)],
        fill=(251, 191, 36, 255),
        width=12,
    )
    draw.ellipse([(px + 240, arm_y - 10), (px + 282, arm_y + 32)], fill=(251, 191, 36, 255), outline=(255, 248, 210, 255), width=4)

    # 4. Ethiopian Jebena & Finjal on a small low table
    tb_x, tb_y = cx + 125, horizon_y - 106
    draw.rounded_rectangle([(tb_x - 26, tb_y - 8), (tb_x + 178, tb_y + 8)], radius=6, fill=(250, 250, 252, 255))
    draw.line([(tb_x + 10, tb_y + 8), (tb_x - 6, horizon_y)], fill=(230, 230, 238, 255), width=6)
    draw.line([(tb_x + 144, tb_y + 8), (tb_x + 160, horizon_y)], fill=(230, 230, 238, 255), width=6)

    # Finjal cup
    draw.pieslice([(tb_x + 4, tb_y - 38), (tb_x + 50, tb_y - 6)], start=0, end=180, fill=(255, 255, 255, 255))

    # Jebena pot + neck + spout + handle
    draw.ellipse([(tb_x + 70, tb_y - 102), (tb_x + 140, tb_y - 8)], fill=(10, 11, 14, 255), outline=(251, 191, 36, 255), width=6)
    draw.polygon(
        [(tb_x + 93, tb_y - 100), (tb_x + 117, tb_y - 100), (tb_x + 124, tb_y - 154), (tb_x + 86, tb_y - 154)],
        fill=(10, 11, 14, 255),
        outline=(251, 191, 36, 255),
        width=5,
    )
    _smooth_line(draw, [(tb_x + 88, tb_y - 66), (tb_x + 52, tb_y - 84)], fill=(251, 191, 36, 255), width=6)
    _smooth_line(draw, [(tb_x + 138, tb_y - 74), (tb_x + 170, tb_y - 96), (tb_x + 140, tb_y - 46)], fill=(251, 191, 36, 255), width=6)

    # Rising golden steam
    _smooth_line(draw, [(tb_x + 105, tb_y - 166), (tb_x + 92, tb_y - 196), (tb_x + 112, tb_y - 226)], fill=(251, 191, 36, 235), width=4)

    # 5. Title Badge
    title_text = "የሕይወት መስመር"
    tfont = get_amharic_font(70)
    bbox = draw.textbbox((0, 0), title_text, font=tfont)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    pad_x, pad_y = 48, 18
    pill_w = tw + pad_x * 2
    pill_h = th + pad_y * 2 + 12
    pill_x0 = cx - pill_w // 2
    pill_y0 = cy + 276
    pill_x1 = pill_x0 + pill_w
    pill_y1 = pill_y0 + pill_h

    badge_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(badge_layer)
    bdraw.rounded_rectangle(
        [(pill_x0, pill_y0), (pill_x1, pill_y1)],
        radius=pill_h // 2,
        fill=(14, 15, 20, 240),
        outline=(251, 191, 36, 255),
        width=6,
    )
    bdraw.text(
        (cx - tw // 2, pill_y0 + pad_y - 4),
        title_text,
        font=tfont,
        fill=(251, 191, 36, 255),
    )

    out_img = Image.alpha_composite(img, badge_layer).convert("RGB")
    out_img.save(OUTPUT_PP, quality=97)
    print(f"Saved polished profile picture to: {os.path.abspath(OUTPUT_PP)}")


if __name__ == "__main__":
    build_modern_profile_picture()