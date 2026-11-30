import numpy as np
import albumentations as A
from PIL import Image
import config

# Pipeline 1: Dirt specifically targeted for the text area
dirt_pipeline = A.Compose([
    A.CoarseDropout(
        num_holes_range=(2, 12),
        hole_height_range=(8, 20),
        hole_width_range=(8, 20),
        fill_value=(95, 80, 65),
        p=0.5
    )
])

# Pipeline 2: Global camera effects (warps, blur, noise)
global_pipeline = A.Compose([
    A.Spatter(
        mode="mud",
        color=(95, 80, 65),          # Opaque mud brown
        intensity_range=(0.6, 0.95), # Visible mud splatter
        p=0.5
    ),

    # Added fit_output=True and removed manual scaling; the canvas expands dynamically now
    A.Perspective(scale=(0.02, 0.07), fit_output=True, p=0.6),
    A.Affine(shear=(-10, 10), rotate=(-5, 5), fit_output=True, p=0.4),

    # Simulates low-res distant CCTV crops
    A.Downscale(scale_min=0.4, scale_max=0.8, p=0.4),

    A.OneOf([
        A.MotionBlur(blur_limit=11, p=1.0),
        A.GaussianBlur(blur_limit=7, p=1.0),
        A.Defocus(radius=(2, 4), p=1.0)
    ], p=0.65),

    A.RandomBrightnessContrast(brightness_limit=0.4, contrast_limit=0.4, p=0.8),
    A.RandomGamma(gamma_limit=(80, 120), p=0.5),

    A.GaussNoise(var_limit=(10.0, 50.0), p=0.6),
    A.ImageCompression(quality_lower=35, quality_upper=90, p=0.7)
])

def augment_image(pil_img, template_filename):
    """Applies ROI dirt to text and dynamic global warps with fit_output=True."""
    # 1. Convert PIL to numpy (RGB)
    img_array = np.array(pil_img.convert("RGB"))

    # 2. Grab the exact text bounding box from your config
    x_min, y_min, x_max, y_max = config.TEMPLATE_BBOXES[template_filename]

    # 3. Slice out just the text area and apply the dirt pipeline
    roi = img_array[y_min:y_max, x_min:x_max]
    aug_roi = dirt_pipeline(image=roi)['image']

    # Stitch the dirty text box back into the main image
    img_array[y_min:y_max, x_min:x_max] = aug_roi

    # 4. Apply the global camera warps directly to the image array
    # The fit_output=True parameter handles all the safe padding mathematically
    final_array = global_pipeline(image=img_array)['image']

    return Image.fromarray(final_array)