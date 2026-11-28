import os
import random
from tqdm import tqdm
import config
from string_gen import generate_standard_plate, generate_two_line_plate
from renderer import render_plate
from augment import augment_image

def generate_dataset(num_samples=1000):
    """Generates a batch of synthetic license plates."""
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    # Separate templates by layout type from config
    narrow_templates = [t for t in config.TEMPLATE_BBOXES.keys() if 'narrow' in t]
    wide_templates = [t for t in config.TEMPLATE_BBOXES.keys() if 'wide' in t]
    
    print(f"Starting generation of {num_samples} synthetic plates...")
    
    for i in tqdm(range(num_samples)):
        # Generate ONLY single-line plates for the CTC OCR model
        template_filename = random.choice(narrow_templates)
        text_data = generate_standard_plate() # returns single string
        label_str = text_data.replace(" ", "")
            
        # Render the text onto the template
        rendered_img = render_plate(template_filename, text_data)

        # Apply the OpenCV/Albumentations degradation pipeline
        final_img = augment_image(rendered_img, template_filename)
        
        # Format: LABEL_index_template.png
        output_filename = f"{label_str}_{i:05d}_{template_filename}"
        output_path = os.path.join(config.OUTPUT_DIR, output_filename)
        
        # Resize to 256x64 without squashing two-line plates, since we only use narrow ones now
        final_img.resize((512, 64)).convert("RGB").save(output_path)

if __name__ == "__main__":
    generate_dataset(num_samples=10)
    print("Generation complete! Check your 'output/' folder.")