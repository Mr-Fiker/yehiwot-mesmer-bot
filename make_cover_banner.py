import os
from PIL import Image, ImageDraw, ImageFont, ImageFilter

OUTPUT_IMAGE = "yehiwot_mesmer_cover_final.jpg"
FONT_FILE = "NotoSansEthiopic-Bold.ttf"
EXPLICIT_INPUTS = ["cover_blank.jpg", "cover_blank.png", "cover_blank.jpeg", "c6365c12.jpeg"]


def get_font(size):
    if os.path.exists(FONT_FILE):
        return ImageFont.truetype(FONT_FILE, size)
    for fallback in [
        "C:\\Windows\\Fonts\\ebrima.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansEthiopic-Bold.ttf",
    ]:
        if os.path.exists(fallback):
            return ImageFont.truetype(fallback, size)
    return ImageFont.load_default()


def build_yehiwot_base_banner(w=2100, h=900):
    """Builds a clean pitch-black & gold YeHiwot Mesmer 2D banner with room for crisp Amharic text."""
    img = Image.new("RGBA", (w, h), (8, 9, 11, 255))
    draw = ImageDraw.Draw(img)

    # Left side: Warm gold aura + minimalist character & Ethiopian jebena coffee table
    lx, ly = int(w * 0.17), int(h * 0.54)
    for r in range(250, 15, -15):
        alpha = max(3, int(26 * (1 - r / 250)))
        draw.ellipse([(lx - r, ly - r), (lx + r, ly + r)], fill=(251, 191, 36, alpha))

    # Streetlamp post & light cone on the left
    lamp_x = lx - 110
    draw.line([(lamp_x, h - 70), (lamp_x, 90), (lamp_x + 150, 90)], fill=(190, 195, 205, 220), width=7)
    draw.ellipse([(lamp_x + 125, 80), (lamp_x + 185, 104)], fill=(251, 191, 36, 240))

    # Character head, hair tuft & expressive eyes
    hc_x, hc_y = lx - 20, ly - 95
    draw.ellipse([(hc_x - 62, hc_y - 62), (hc_x + 62, hc_y + 62)], fill=(10, 11, 13, 255), outline=(250, 250, 250, 255), width=6)
    draw.arc([(hc_x - 16, hc_y - 82), (hc_x + 22, hc_y - 50)], start=190, end=350, fill=(250, 250, 250, 255), width=5)
    draw.ellipse([(hc_x - 34, hc_y - 16), (hc_x - 6, hc_y + 14)], fill=(252, 252, 252, 255))
    draw.ellipse([(hc_x + 8, hc_y - 16), (hc_x + 36, hc_y + 14)], fill=(252, 252, 252, 255))
    draw.ellipse([(hc_x - 24, hc_y - 6), (hc_x - 12, hc_y + 6)], fill=(8, 9, 11, 255))
    draw.ellipse([(hc_x + 16, hc_y - 6), (hc_x + 28, hc_y + 6)], fill=(8, 9, 11, 255))

    # Character coat & legs
    draw.polygon(
        [(hc_x - 42, hc_y + 66), (hc_x + 42, hc_y + 66), (hc_x + 62, ly + 175), (hc_x - 62, ly + 175)],
        fill=(10, 11, 13, 255),
        outline=(250, 250, 250, 255),
        width=6,
    )
    draw.line([(hc_x - 22, ly + 175), (hc_x - 26, h - 70)], fill=(250, 250, 250, 255), width=6)
    draw.line([(hc_x + 22, ly + 175), (hc_x + 28, h - 70)], fill=(250, 250, 250, 255), width=6)

    # Small coffee table + jebena + finjal
    tx, ty = lx + 65, ly + 95
    draw.line([(tx - 15, ty), (tx + 125, ty)], fill=(245, 245, 245, 255), width=5)
    draw.line([(tx + 10, ty), (tx, h - 70)], fill=(235, 235, 240, 255), width=4)
    draw.line([(tx + 100, ty), (tx + 110, h - 70)], fill=(235, 235, 240, 255), width=4)
    # Finjal cup
    draw.arc([(tx + 8, ty - 24), (tx + 42, ty)], start=0, end=180, fill=(250, 250, 250, 255), width=4)
    # Jebena pot
    draw.ellipse([(tx + 56, ty - 66), (tx + 102, ty - 2)], fill=(12, 13, 15, 255), outline=(251, 191, 36, 255), width=4)
    draw.line([(tx + 74, ty - 66), (tx + 70, ty - 102), (tx + 88, ty - 102), (tx + 84, ty - 66)], fill=(251, 191, 36, 255), width=4)
    # Rising steam wisps
    draw.arc([(tx + 72, ty - 135), (tx + 92, ty - 108)], start=90, end=270, fill=(251, 191, 36, 210), width=3)

    # Right side: Gentle rain, supporting figures & rising golden sun
    rx0, rx1 = int(w * 0.75), int(w * 0.96)
    for i in range(34):
        rx = rx0 + (i * 53) % max(1, (rx1 - rx0))
        ry = 90 + (i * 79) % (h - 210)
        draw.line([(rx, ry), (rx - 12, ry + 42)], fill=(125, 130, 142, 165), width=2)

    ground_y = h - 90
    draw.line([(int(w * 0.73), ground_y), (int(w * 0.97), ground_y)], fill=(215, 215, 220, 230), width=4)

    # Figure 1 (alone) & Figure 2 (helping hand in gold)
    for fx, fscale, arm_gold in [(int(w * 0.78), 0.72, False), (int(w * 0.86), 0.74, True)]:
        r = int(42 * fscale)
        fy_head = ground_y - int(255 * fscale)
        draw.ellipse([(fx - r, fy_head - r), (fx + r, fy_head + r)], fill=(10, 11, 13, 255), outline=(245, 245, 245, 255), width=4)
        draw.polygon(
            [(fx - int(24 * fscale), fy_head + r + 4), (fx + int(24 * fscale), fy_head + r + 4),
             (fx + int(36 * fscale), ground_y - int(65 * fscale)), (fx - int(36 * fscale), ground_y - int(65 * fscale))],
            fill=(10, 11, 13, 255),
            outline=(245, 245, 245, 255),
            width=4,
        )
        draw.line([(fx - int(12 * fscale), ground_y - int(65 * fscale)), (fx - int(14 * fscale), ground_y)], fill=(245, 245, 245, 255), width=4)
        draw.line([(fx + int(12 * fscale), ground_y - int(65 * fscale)), (fx + int(14 * fscale), ground_y)], fill=(245, 245, 245, 255), width=4)
        if arm_gold:
            draw.line([(fx - int(24 * fscale), fy_head + r + 24), (fx - int(62 * fscale), fy_head + r + 32)], fill=(251, 191, 36, 255), width=5)

    # Golden rising sun at far right
    sun_x, sun_y = int(w * 0.93), ground_y
    draw.pieslice([(sun_x - 75, sun_y - 75), (sun_x + 75, sun_y + 75)], start=180, end=360, fill=(251, 191, 36, 235))

    return img


chosen_input = next((f for f in EXPLICIT_INPUTS if os.path.isfile(f)), None)
if chosen_input:
    print(f"Using explicit blank cover image: {chosen_input}")
    img = Image.open(chosen_input).convert("RGBA")
else:
    print("No explicit blank cover file found — building clean YeHiwot Mesmer base banner.")
    img = build_yehiwot_base_banner()

w, h = img.size
glow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
glow_draw = ImageDraw.Draw(glow_layer)
text_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
draw = ImageDraw.Draw(text_layer)

cx = int(w * 0.50)
title_font = get_font(int(h * 0.20))
sub_font = get_font(int(h * 0.062))

line1 = "የሕይወት"
line2 = "መስመር"
subtitle = "የሕይወትን እውነታዎች በአጭሩ"

gold = (251, 191, 36, 255)
glow_gold = (245, 158, 11, 200)
white = (245, 245, 245, 255)


def draw_centered(target_draw, text, y, font, fill):
    bbox = target_draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    target_draw.text((cx - tw // 2, y), text, font=font, fill=fill)


y1 = int(h * 0.16)
y2 = int(h * 0.40)
y_sub = int(h * 0.70)

draw_centered(glow_draw, line1, y1, title_font, glow_gold)
draw_centered(glow_draw, line2, y2, title_font, glow_gold)
glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=14))

draw_centered(draw, line1, y1, title_font, gold)
draw_centered(draw, line2, y2, title_font, gold)
draw_centered(draw, subtitle, y_sub, sub_font, white)

final = Image.alpha_composite(Image.alpha_composite(img, glow_layer), text_layer).convert("RGB")
final.save(OUTPUT_IMAGE, quality=95)
print(f"Saved clean cover banner to: {os.path.abspath(OUTPUT_IMAGE)}")