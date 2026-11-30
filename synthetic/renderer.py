import os
import cv2
import numpy as np
from PIL import Image
import config


def load_glyphs(glyph_dir="./HSRP_Glyph"):
    """Loads white-on-black PNG character masks from disk."""
    glyphs = {}
    if not os.path.isdir(glyph_dir):
        raise FileNotFoundError(f"Glyph directory not found: {glyph_dir}")

    for fname in os.listdir(glyph_dir):
        if not fname.lower().endswith(".png"):
            continue
        char = os.path.splitext(fname)[0].upper()
        path = os.path.join(glyph_dir, fname)

        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            continue

        if img.ndim == 3 and img.shape[2] == 4:
            mask = np.maximum(cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY), img[:, :, 3])
        elif img.ndim == 3:
            mask = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            mask = img

        # Tight crop so character height is consistent across all glyphs
        ys, xs = np.where(mask > 15)
        if len(xs) > 0 and len(ys) > 0:
            mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

        glyphs[char] = mask

    if not glyphs:
        raise ValueError(f"No valid PNG glyphs found in {glyph_dir}")

    return glyphs


GLYPHS = load_glyphs()


def _get_line_metrics(text, glyphs, char_height):
    """Computes scaled glyph widths and total line width for a given character height."""
    spacing = max(2, int(round(char_height * 0.14)))
    space_width = max(6, int(round(char_height * 0.36)))

    items = []
    total_w = 0

    for ch in text.upper():
        if ch == " ":
            items.append(("space", space_width, None))
            total_w += space_width
            continue
        if ch not in glyphs:
            continue

        gh, gw = glyphs[ch].shape
        scaled_w = max(1, int(round(gw * (char_height / float(gh)))))
        items.append(("glyph", scaled_w, glyphs[ch]))
        total_w += scaled_w + spacing

    if items and items[-1][0] == "glyph":
        total_w -= spacing

    return max(0, total_w), char_height, items


def _fit_line_to_box(text, glyphs, max_width, max_height):
    """Finds the largest char_height that fits within (max_width, max_height)."""
    start_h = max(8, int(max_height * 0.85))
    for h in range(start_h, 7, -1):
        w, ch_h, items = _get_line_metrics(text, glyphs, h)
        if w <= max_width and ch_h <= max_height:
            return w, ch_h, items
    return _get_line_metrics(text, glyphs, 8)


def _stamp_line_to_mask(text_mask, text, box, glyphs=GLYPHS):
    """Stamps a single centered line onto a full-plate float32 mask (0.0 to 1.0)."""
    x_min, y_min, x_max, y_max = box
    box_w = x_max - x_min
    box_h = y_max - y_min

    text_w, text_h, items = _fit_line_to_box(text, glyphs, box_w, box_h)
    cur_x = x_min + (box_w - text_w) / 2.0
    y_top = y_min + (box_h - text_h) / 2.0

    h_img, w_img = text_mask.shape[:2]

    for kind, item_w, glyph_mask in items:
        if kind == "space":
            cur_x += item_w
            continue

        gh, gw = glyph_mask.shape
        interp = cv2.INTER_AREA if text_h < gh else cv2.INTER_LINEAR
        resized = cv2.resize(glyph_mask, (item_w, text_h), interpolation=interp)

        x1 = int(round(cur_x))
        y1 = int(round(y_top))
        x2 = x1 + item_w
        y2 = y1 + text_h

        cx1 = max(0, x1)
        cy1 = max(0, y1)
        cx2 = min(w_img, x2)
        cy2 = min(h_img, y2)

        if cx1 < cx2 and cy1 < cy2:
            gx1 = cx1 - x1
            gy1 = cy1 - y1
            gx2 = gx1 + (cx2 - cx1)
            gy2 = gy1 + (cy2 - cy1)

            alpha = resized[gy1:gy2, gx1:gx2].astype(np.float32) / 255.0
            text_mask[cy1:cy2, cx1:cx2] = np.maximum(text_mask[cy1:cy2, cx1:cx2], alpha)

        cur_x += item_w + max(2, int(round(text_h * 0.14)))

    return text_h


def _shift_mask(mask, dx, dy):
    """Shifts a 2D mask by (dx, dy) pixels."""
    h, w = mask.shape
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(mask, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)


def _composite_with_emboss(canvas_rgba, text_mask, color, char_height, apply_emboss=True):
    """Composites text onto the canvas with realistic stamped-metal emboss lighting."""
    if isinstance(color, int):
        rgba_color = (color, color, color, 255)
    elif len(color) == 3:
        rgba_color = (color[0], color[1], color[2], 255)
    else:
        rgba_color = color

    rgb = canvas_rgba[:, :, :3].astype(np.float32)
    src = np.array(rgba_color[:3], dtype=np.float32)
    ink_alpha = text_mask * (rgba_color[3] / 255.0)

    if apply_emboss:
        # Scale emboss depth to character height; light always comes from above
        dy = max(1, int(round(char_height * 0.035)))
        dx = max(1, int(round(char_height * 0.025))) * np.random.choice([-1, 1])

        shadow_strength = np.random.uniform(0.30, 0.50)
        highlight_strength = np.random.uniform(0.25, 0.45)
        blur_sigma = max(0.8, dy * 0.65)

        shifted_shadow = _shift_mask(text_mask, dx, dy)
        shifted_light = _shift_mask(text_mask, -dx, -dy)

        # 1. Outer drop shadow cast onto the plate surface
        outer_shadow = cv2.GaussianBlur(shifted_shadow, (0, 0), sigmaX=blur_sigma)
        rgb *= (1.0 - outer_shadow[..., None] * shadow_strength)

        # 2. Raised metal catchlight along the lit outer rim
        outer_highlight = np.clip(shifted_light - text_mask, 0.0, 1.0)
        outer_highlight = cv2.GaussianBlur(outer_highlight, (0, 0), sigmaX=max(0.6, blur_sigma * 0.6))
        rgb += (255.0 - rgb) * outer_highlight[..., None] * highlight_strength

        # 3. Paint the character ink on top
        rgb = ink_alpha[..., None] * src + (1.0 - ink_alpha[..., None]) * rgb

        # 4. Subtle inner bevel (top highlight + bottom shading on the stamped character)
        inner_highlight = np.clip(text_mask - shifted_shadow, 0.0, 1.0)
        inner_highlight = cv2.GaussianBlur(inner_highlight, (0, 0), sigmaX=0.6)
        rgb += (255.0 - rgb) * inner_highlight[..., None] * (highlight_strength * 0.45)

        inner_shadow = np.clip(text_mask - shifted_light, 0.0, 1.0)
        inner_shadow = cv2.GaussianBlur(inner_shadow, (0, 0), sigmaX=0.6)
        rgb *= (1.0 - inner_shadow[..., None] * (shadow_strength * 0.35))
    else:
        rgb = ink_alpha[..., None] * src + (1.0 - ink_alpha[..., None]) * rgb

    canvas_rgba[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)


def render_plate(template_filename, text_data, glyphs=GLYPHS, emboss_prob=0.5):
    """Loads a template, calculates bounds, and renders the text using PNG glyphs."""
    template_path = os.path.join(config.TEMPLATE_DIR, template_filename)
    img = Image.open(template_path).convert("RGBA")
    canvas = np.array(img, dtype=np.uint8)

    x_min, y_min, x_max, y_max = config.TEMPLATE_BBOXES[template_filename]
    box_height = y_max - y_min

    color = config.get_text_color(template_filename)
    layout = config.get_layout(template_filename)

    text_mask = np.zeros(canvas.shape[:2], dtype=np.float32)

    if layout == "single":
        char_h = _stamp_line_to_mask(
            text_mask, text_data, (x_min, y_min, x_max, y_max), glyphs=glyphs
        )
    elif layout == "double":
        line1, line2 = text_data
        mid_y = y_min + (box_height / 2.0)

        h1 = _stamp_line_to_mask(text_mask, line1, (x_min, y_min, x_max, mid_y), glyphs=glyphs)
        h2 = _stamp_line_to_mask(text_mask, line2, (x_min, mid_y, x_max, y_max), glyphs=glyphs)
        char_h = max(h1, h2)
    else:
        char_h = 32

    apply_emboss = np.random.rand() < emboss_prob
    _composite_with_emboss(canvas, text_mask, color, char_h, apply_emboss=apply_emboss)

    return Image.fromarray(canvas, mode="RGBA")


if __name__ == "__main__":
    test_template_single = "narrow_yellow_1.png"
    # emboss_prob=1.0 here just to force-preview the emboss effect
    img_single = render_plate(test_template_single, "KA 68 C 3086", emboss_prob=1.0)
    img_single.show()