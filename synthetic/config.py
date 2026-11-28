import os

# Directory Setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, 'templates')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
FONT_PATH = os.path.join(BASE_DIR, 'fonts', 'Mandatory.otf')

# Helper to automatically assign text color based on filename
def get_text_color(filename):
    if 'green' in filename.lower():
        return (255, 255, 255)  # White text for EV plates
    return (0, 0, 0)          # Black text for Private/Commercial plates

# Helper to automatically assign layout based on filename
def get_layout(filename):
    if 'wide' in filename.lower():
        return 'double'
    return 'single'

# The Template Dictionary
# Format: 'filename.png': (x_min, y_min, x_max, y_max)
# These coordinates define the rectangular box where text is allowed to be drawn.
TEMPLATE_BBOXES = {
    # NARROW PLATES (Single Line)
    'narrow_green_4.png': (111, 34, 928, 219),
    'narrow_green_5.png': (119, 35, 952, 200),
    'narrow_white_3.png': (129, 39, 972, 215),
    'narrow_white_6.png': (145, 33, 938, 192),
    'narrow_white_7.png': (150, 40, 955, 200),
    'narrow_yellow_1.png': (113, 37, 950, 203),
    'narrow_yellow_2.png': (125, 36, 943, 196),
    
    # WIDE PLATES (Double Line)
    'wide_green_3.png': (136, 39, 637, 293),
    'wide_green_4.png': (168, 43, 739, 334),
    'wide_white_1.png': (229, 82, 914, 487),
    'wide_white_5.png': (155, 30, 567, 263),
    'wide_yellow_2.png': (100, 40, 530, 300),
}