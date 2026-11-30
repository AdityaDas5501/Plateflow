import os
import random
from PIL import Image
from tqdm import tqdm
import config
from string_gen import generate_standard_plate
from renderer import render_plate
from augment import augment_image

# Target template colour distribution (percentages)
COLOR_WEIGHTS = {
    "white": 55,
    "yellow": 25,
    "green": 20,
}


def _build_color_buckets():
    """Groups single-line ('narrow') templates by colour."""
    buckets = {color: [] for color in COLOR_WEIGHTS}

    for fname in config.TEMPLATE_BBOXES.keys():
        if "narrow" not in fname.lower():
            continue
        low = fname.lower()
        for color in buckets:
            if color in low:
                buckets[color].append(fname)
                break

    active_colors = [c for c, files in buckets.items() if files]
    active_weights = [COLOR_WEIGHTS[c] for c in active_colors]
    return buckets, active_colors, active_weights


def generate_dataset(num_samples=1000):
    """Generates a batch of synthetic single-line license plates."""
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    buckets, active_colors, active_weights = _build_color_buckets()
    print(f"Starting generation of {num_samples} synthetic plates...")

    for i in tqdm(range(num_samples)):
        # Pick colour by target percentage, then pick a random template of that colour
        chosen_color = random.choices(active_colors, weights=active_weights, k=1)[0]
        template_filename = random.choice(buckets[chosen_color])

        text_data = generate_standard_plate()
        label_str = text_data.replace(" ", "")

        rendered_img = render_plate(template_filename, text_data)
        final_img = augment_image(rendered_img, template_filename)

        # Format: LABEL_index_template.png
        output_filename = f"{label_str}_{i:05d}_{template_filename}"
        output_path = os.path.join(config.OUTPUT_DIR, output_filename)

        # Resize to 512x64 for ConvNeXtCTC
        final_img.resize((512, 64), Image.Resampling.BILINEAR).save(output_path)


if __name__ == "__main__":
    generate_dataset(num_samples=120000)
    print("Generation complete! Check your 'output/' folder.")