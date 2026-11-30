import random

STATE_WEIGHTS = {
    "WB": 15, "MH": 12, "DL": 11, "KA": 10, "TN": 9, "UP": 9, "GJ": 8, "RJ": 6,
    "TS": 5, "AP": 4, "KL": 4, "HR": 4, "PB": 4, "MP": 4, "BR": 3, "OD": 3,
    "CG": 2, "JH": 2, "UK": 2, "AS": 2, "CH": 2, "GA": 1, "HP": 1, "SK": 1,
    "TR": 1, "ML": 1, "MN": 1, "NL": 1, "MZ": 1, "AR": 1,
}

STATES = list(STATE_WEIGHTS.keys())
STATE_PROBS = list(STATE_WEIGHTS.values())

# Excludes O, I, and Q; gives rare series letters like X a lower weight
LETTER_WEIGHTS = {
    "A": 6.0, "B": 6.0, "C": 6.0, "D": 6.0, "E": 5.0, "F": 5.0,
    "G": 6.0, "H": 6.0, "J": 5.0, "K": 6.0, "L": 6.0, "M": 6.0,
    "N": 5.0, "P": 6.0, "R": 6.0, "S": 6.0, "T": 6.0, "U": 5.0,
    "V": 4.0, "W": 4.0, "X": 1.5, "Y": 4.0, "Z": 3.0,
}

LETTERS = list(LETTER_WEIGHTS.keys())
LETTER_PROBS = list(LETTER_WEIGHTS.values())


def _sample_state():
    return random.choices(STATES, weights=STATE_PROBS, k=1)[0]


def _sample_rto():
    return f"{random.randint(1, 99):02d}"


def _sample_series(num_letters):
    return "".join(random.choices(LETTERS, weights=LETTER_PROBS, k=num_letters))


def _sample_number():
    return f"{random.randint(1, 9999):04d}"


def generate_standard_plate():
    state = _sample_state()
    rto = _sample_rto()

    num_letters = random.choices([1, 2, 3], weights=[40, 50, 10], k=1)[0]
    series = _sample_series(num_letters)

    number = _sample_number()
    return f"{state} {rto} {series} {number}"


def generate_two_line_plate():
    state = _sample_state()
    rto = _sample_rto()

    num_letters = random.choices([1, 2], weights=[50, 50], k=1)[0]
    series = _sample_series(num_letters)

    number = _sample_number()

    # If the series has 2 letters, randomly choose a 5+5 visual split
    if len(series) == 2 and random.choice([True, False]):
        line1 = f"{state} {rto} {series[0]}"
        line2 = f"{series[1]} {number}"
    else:
        line1 = f"{state} {rto}"
        line2 = f"{series} {number}"

    return (line1, line2)


if __name__ == "__main__":
    print("Single Line:", generate_standard_plate())
    print("Two Line:", generate_two_line_plate())