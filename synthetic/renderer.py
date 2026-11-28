import os
from PIL import Image, ImageDraw, ImageFont
import config

def get_optimal_font_size(text, font_path, max_width, max_height):
    """Dynamically scales the font size to fit within the given width and height."""
    font_size = 150  # Start large
    font = ImageFont.truetype(font_path, font_size)
    
    # Keep reducing size until it fits the bounding box
    while font_size > 10:
        # getbbox returns (left, top, right, bottom)
        bbox = font.getbbox(text)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        if text_width <= max_width and text_height <= max_height:
            break
            
        font_size -= 2
        font = ImageFont.truetype(font_path, font_size)
        
    return font

def draw_text_centered(draw, text, font, box, color):
    """Draws text perfectly centered inside a specific box coordinate tuple (x_min, y_min, x_max, y_max)."""
    x_min, y_min, x_max, y_max = box
    
    bbox = font.getbbox(text)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    # Calculate exact center coordinates
    x = x_min + ((x_max - x_min) - text_width) / 2
    y = y_min + ((y_max - y_min) - text_height) / 2
    
    # Pillow's text coordinate anchor is top-left by default for basic drawing
    draw.text((x, y), text, font=font, fill=color)

def render_plate(template_filename, text_data):
    """Loads a template, calculates bounds, and renders the text."""
    template_path = os.path.join(config.TEMPLATE_DIR, template_filename)
    img = Image.open(template_path).convert("RGBA")
    draw = ImageDraw.Draw(img)
    
    # Pull settings from config
    x_min, y_min, x_max, y_max = config.TEMPLATE_BBOXES[template_filename]
    box_width = x_max - x_min
    box_height = y_max - y_min
    
    color = config.get_text_color(template_filename)
    layout = config.get_layout(template_filename)
    
    if layout == 'single':
        # Text data is a string
        font = get_optimal_font_size(text_data, config.FONT_PATH, box_width, box_height)
        draw_text_centered(draw, text_data, font, (x_min, y_min, x_max, y_max), color)
        
    elif layout == 'double':
        # Text data is a tuple: (line1, line2)
        line1, line2 = text_data
        
        # Split the drawable area perfectly in half horizontally
        mid_y = y_min + (box_height / 2)
        
        box_top = (x_min, y_min, x_max, mid_y)
        box_bottom = (x_min, mid_y, x_max, y_max)
        
        # Calculate fonts independently so both lines maximize their available space
        font1 = get_optimal_font_size(line1, config.FONT_PATH, box_width, box_height / 2)
        font2 = get_optimal_font_size(line2, config.FONT_PATH, box_width, box_height / 2)
        
        draw_text_centered(draw, line1, font1, box_top, color)
        draw_text_centered(draw, line2, font2, box_bottom, color)
        
    return img

# Quick test
if __name__ == "__main__":
    # Make sure you have at least one narrow and one wide filename in your config.py mapping
    # to run this test properly without throwing a KeyError.
    
    test_template_single = 'narrow_yellow_1.png' # Change to an actual filename in your folder
    img_single = render_plate(test_template_single, "KA 68 C 3086")
    img_single.show()
    
    # test_template_double = 'wide_yellow_2.png'  # Change to an actual filename in your folder
    # img_double = render_plate(test_template_double, ("DL 8C", "AA 1111"))
    # img_double.show()