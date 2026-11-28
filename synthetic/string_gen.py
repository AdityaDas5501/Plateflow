import random

STATE_CODES = [
    'AP', 'AR', 'AS', 'BR', 'CG', 'GA', 'GJ', 'HR', 'HP', 'JH', 
    'KA', 'KL', 'MP', 'MH', 'MN', 'ML', 'MZ', 'NL', 'OD', 'PB', 
    'RJ', 'SK', 'TN', 'TG', 'TR', 'UP', 'UK', 'WB', 'DL', 'CH'
]

ALLOWED_LETTERS = 'ABCDEFGHJKLMNPQRSTUVWXYZ'

def generate_standard_plate():
    state = random.choice(STATE_CODES)
    rto = f"{random.randint(1, 99):02d}"
    
    num_letters = random.choices([1, 2, 3], weights=[40, 50, 10], k=1)[0]
    series = ''.join(random.choices(ALLOWED_LETTERS, k=num_letters))
    
    number = f"{random.randint(1, 9999):04d}"
    
    return f"{state} {rto} {series} {number}"

def generate_two_line_plate():
    state = random.choice(STATE_CODES)
    rto = f"{random.randint(1, 99):02d}"
    
    num_letters = random.choices([1, 2], weights=[50, 50], k=1)[0]
    series = ''.join(random.choices(ALLOWED_LETTERS, k=num_letters))
    number = f"{random.randint(1, 9999):04d}"
    
    # If the series has 2 letters, we randomly choose to do a 5+5 visual split
    if len(series) == 2 and random.choice([True, False]):
        # 5+5 Split (e.g., Line 1: "MH 12 A", Line 2: "B 1234")
        line1 = f"{state} {rto} {series[0]}"
        line2 = f"{series[1]} {number}"
    else:
        # Standard Split (e.g., Line 1: "MH 12", Line 2: "AB 1234")
        line1 = f"{state} {rto}"
        line2 = f"{series} {number}"
    
    return (line1, line2)

if __name__ == "__main__":
    print("Single Line:", generate_standard_plate())
    print("Two Line:", generate_two_line_plate())