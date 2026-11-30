import argparse
import os
import re
from collections import defaultdict
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

from model import ConvNeXtCTC

# --- CONFIG ---
YOLO_WEIGHTS = "weights/yolo11n_plate_best.pt"
OCR_WEIGHTS  = "weights/best_lpr_finetuned_v2.pth"
VIDEOS_DIR   = "videos"

YOLO_CONF        = 0.25   # lower threshold catches wide 2-line plates
YOLO_IMGSZ       = 960    # higher resolution improves 2-line & angled recall
PAD_X_RATIO      = 0.06
PAD_Y_RATIO      = 0.05
MIN_CROP_W       = 65     # skip distant unreadable crops
MIN_SHARPNESS    = 55.0   # Laplacian variance cutoff to reject motion blur
MIN_OCR_CONF     = 0.55   # ignore low-confidence single-frame guesses
MIN_VALID_FRAMES = 10     # minimum valid readings required to log a vehicle

CHARACTERS  = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ "
CHAR_TO_NUM = {c: i + 1 for i, c in enumerate(CHARACTERS)}
NUM_TO_CHAR = {i + 1: c for i, c in enumerate(CHARACTERS)}
VOCAB_SIZE  = len(CHARACTERS) + 1
IMG_HEIGHT, IMG_WIDTH = 64, 512

VALID_STATE_CODES = [
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
    "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
    "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY",
    "RJ", "SK", "TG", "TN", "TR", "TS", "UA", "UK", "UP", "WB",
]
VALID_STATE_SET = set(VALID_STATE_CODES)
DIGIT_IDXS  = [CHAR_TO_NUM[c] for c in "0123456789"]
LETTER_IDXS = [CHAR_TO_NUM[c] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
SPACE_IDX   = CHAR_TO_NUM[" "]

STD_PLATE_RE = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$")
BH_PLATE_RE  = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")


def is_valid_indian_plate(text):
    if BH_PLATE_RE.match(text):
        return True
    if STD_PLATE_RE.match(text) and text[:2] in VALID_STATE_SET:
        return True
    return False


def deskew_and_tighten_plate(crop_bgr):
    """Rotates tilted plates horizontal and trims excess background before 2-line splitting."""
    h, w = crop_bgr.shape[:2]
    if h < 20 or w < 30:
        return crop_bgr

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Close small gaps so dark text touching the border doesn't break the plate rectangle
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return crop_bgr

    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 0.20 * (w * h):
        return crop_bgr

    (cx, cy), (rw, rh), angle = cv2.minAreaRect(cnt)
    if rw < rh:
        rw, rh = rh, rw
        angle -= 90.0

    # Only deskew realistic tilts (2° to 25°); never rotate a boxy plate 90°
    if abs(angle) < 2.0 or abs(angle) > 25.0:
        return crop_bgr

    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rotated = cv2.warpAffine(
        crop_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )

    pad_w, pad_h = int(rw * 0.04), int(rh * 0.04)
    x1 = max(0, int(cx - rw / 2) - pad_w)
    y1 = max(0, int(cy - rh / 2) - pad_h)
    x2 = min(w, int(cx + rw / 2) + pad_w)
    y2 = min(h, int(cy + rh / 2) + pad_h)

    tight = rotated[y1:y2, x1:x2]
    return tight if (tight.shape[0] >= 16 and tight.shape[1] >= 24) else rotated


def split_and_stitch_if_2line(crop_bgr):
    """
    Detects both square (bike) and wide (car/auto) 2-line plates up to w/h < 3.0
    using vertical-edge horizontal projection, splits at the inter-line valley,
    and stitches top + bottom side-by-side.
    """
    h, w = crop_bgr.shape[:2]
    ar = w / max(h, 1)

    if ar >= 3.0 or h < 20:
        return crop_bgr, False

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))

    # Ignore outer 8% left/right borders (screws, frame, IND strip)
    x0, x1 = int(w * 0.08), max(int(w * 0.92), int(w * 0.08) + 1)
    row_energy = sobel_x[:, x0:x1].mean(axis=1)

    k = max(3, h // 15)
    smooth = np.convolve(row_energy, np.ones(k, dtype=np.float32) / k, mode="same")

    y_start, y_end = int(h * 0.30), int(h * 0.70)
    if y_end <= y_start:
        return crop_bgr, False

    split_y = y_start + int(np.argmin(smooth[y_start:y_end]))
    valley_val = float(smooth[split_y])
    top_peak = float(smooth[int(h * 0.10):split_y].max()) if split_y > int(h * 0.10) else 0.0
    bot_peak = float(smooth[split_y:int(h * 0.90)].max()) if int(h * 0.90) > split_y else 0.0
    min_peak = min(top_peak, bot_peak)

    has_two_rows = (min_peak > 5.0) and (valley_val < 0.65 * min_peak)

    # Force split on boxy plates (< 1.85), or wide plates (1.85..3.0) with a clear 2-row valley
    if ar >= 1.85 and not has_two_rows:
        return crop_bgr, False

    if not has_two_rows:
        split_y = h // 2

    pad = max(1, int(h * 0.03))
    top = crop_bgr[:min(h, split_y + pad), :]
    bot = crop_bgr[max(0, split_y - pad):, :]
    if top.size == 0 or bot.size == 0:
        return crop_bgr, False

    top_w = max(1, int(round(top.shape[1] * (IMG_HEIGHT / top.shape[0]))))
    bot_w = max(1, int(round(bot.shape[1] * (IMG_HEIGHT / bot.shape[0]))))
    top_r = cv2.resize(top, (top_w, IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
    bot_r = cv2.resize(bot, (bot_w, IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)

    bg_color = np.median(crop_bgr.reshape(-1, 3), axis=0).astype(np.uint8)
    spacer = np.full((IMG_HEIGHT, 10, 3), bg_color, dtype=np.uint8)
    stitched = cv2.hconcat([top_r, spacer, bot_r])
    return stitched, True


def preprocess_plate(crop_bgr):
    crop_bgr = deskew_and_tighten_plate(crop_bgr)
    stitched_bgr, is_2line = split_and_stitch_if_2line(crop_bgr)
    resized = cv2.resize(stitched_bgr, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
    return tensor, resized, is_2line


def logit_indian_decode_with_conf(logits, constrain_syntax=True):
    """Returns (decoded_plate, mean_char_confidence) for a single-plate batch."""
    lp = F.log_softmax(logits.float(), dim=2)[:, 0, :].cpu()
    preds = lp.argmax(dim=-1).tolist()

    runs, prev = [], 0
    for t, idx in enumerate(preds):
        if idx != 0:
            if idx == prev:
                runs[-1][1].append(t)
            else:
                runs.append((idx, [t]))
        prev = idx

    runs = [(idx, ts) for idx, ts in runs if idx != SPACE_IDX]
    if not runs:
        return "", 0.0

    chars = [NUM_TO_CHAR[idx] for idx, _ in runs]
    slot_lps = [lp[ts].mean(dim=0) for _, ts in runs]
    is_bh = (len(chars) == 10 and chars[2] == "B" and chars[3] == "H")

    if len(chars) >= 9 and not is_bh and not chars[1].isdigit():
        if (chars[0] + chars[1]) not in VALID_STATE_SET:
            best_state = max(
                VALID_STATE_CODES,
                key=lambda st: (
                    slot_lps[0][CHAR_TO_NUM[st[0]]].item()
                    + slot_lps[1][CHAR_TO_NUM[st[1]]].item()
                ),
            )
            chars[0], chars[1] = best_state[0], best_state[1]

    if constrain_syntax and not is_bh:
        is_dl = (len(chars) >= 2 and chars[0] == "D" and chars[1] == "L")
        if len(chars) == 10:
            digit_slots = (2, 6, 7, 8, 9) if is_dl else (2, 3, 6, 7, 8, 9)
            for i in (4, 5):
                chars[i] = NUM_TO_CHAR[max(LETTER_IDXS, key=lambda k: slot_lps[i][k].item())]
            for i in digit_slots:
                chars[i] = NUM_TO_CHAR[max(DIGIT_IDXS, key=lambda k: slot_lps[i][k].item())]
        elif len(chars) == 9:
            digit_slots = (2, 5, 6, 7, 8) if is_dl else (2, 3, 5, 6, 7, 8)
            chars[4] = NUM_TO_CHAR[max(LETTER_IDXS, key=lambda k: slot_lps[4][k].item())]
            for i in digit_slots:
                chars[i] = NUM_TO_CHAR[max(DIGIT_IDXS, key=lambda k: slot_lps[i][k].item())]

    confs = [slot_lps[i][CHAR_TO_NUM[c]].exp().item() for i, c in enumerate(chars)]
    return "".join(chars), float(np.mean(confs))


class MultiFrameVoter:
    """Quality-weighted multi-frame voting with regex validation and deduplication."""
    def __init__(self, min_frames=MIN_VALID_FRAMES):
        self.min_frames = min_frames
        self.scores = defaultdict(lambda: defaultdict(float))
        self.counts = defaultdict(int)

    def update(self, track_id, text, conf, box_w, sharpness):
        if conf < MIN_OCR_CONF or not is_valid_indian_plate(text):
            return
        weight = conf * (box_w / 100.0) * min(sharpness / 150.0, 2.0)
        self.scores[track_id][text] += weight
        self.counts[track_id] += 1

    def get_best(self, track_id):
        if track_id not in self.scores or not self.scores[track_id]:
            return ""
        return max(self.scores[track_id].items(), key=lambda kv: kv[1])[0]

    def get_final_vehicles(self):
        """Filters out ghost tracks and merges duplicate plates from ID switches."""
        merged = {}
        for tid in sorted(self.scores.keys()):
            if self.counts[tid] < self.min_frames:
                continue
            plate = self.get_best(tid)
            if not plate:
                continue
            if plate not in merged or self.counts[tid] > merged[plate][1]:
                merged[plate] = (tid, self.counts[tid])
        return sorted(
            [(tid, cnt, plate) for plate, (tid, cnt) in merged.items()],
            key=lambda x: x[0],
        )


def resolve_paths(video_arg):
    if video_arg == "0":
        return 0, "output_webcam.mp4"

    video_in = video_arg if os.path.isfile(video_arg) else os.path.join(VIDEOS_DIR, video_arg)
    if not os.path.isfile(video_in):
        raise FileNotFoundError(f"Video not found: {video_in}")

    stem = os.path.splitext(os.path.basename(video_in))[0]
    return video_in, f"output_{stem}.mp4"


def run_video_lpr(video_in, video_out, show_preview=True, debug_crops=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")
    print(f"Input: {video_in} -> Output: {video_out}")

    if debug_crops:
        os.makedirs("debug_crops", exist_ok=True)
    saved_debug = set()

    detector = YOLO(YOLO_WEIGHTS)
    ocr = ConvNeXtCTC(num_classes=VOCAB_SIZE, backbone_name="convnext_nano", pretrained=False).to(device)
    ocr.load_state_dict(torch.load(OCR_WEIGHTS, map_location=device, weights_only=True))
    ocr.eval()

    cap = cv2.VideoCapture(video_in)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_in}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fw  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(video_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (fw, fh))

    voter = MultiFrameVoter(min_frames=MIN_VALID_FRAMES)

    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = detector.track(
                frame,
                conf=YOLO_CONF,
                imgsz=YOLO_IMGSZ,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False,
            )[0]

            if results.boxes is not None and len(results.boxes) > 0:
                boxes = results.boxes.xyxy.cpu().numpy()
                ids = (
                    results.boxes.id.int().cpu().tolist()
                    if results.boxes.id is not None
                    else list(range(len(boxes)))
                )

                for (x1, y1, x2, y2), tid in zip(boxes, ids):
                    bw, bh = x2 - x1, y2 - y1
                    if bw < MIN_CROP_W:
                        continue

                    px, py = int(bw * PAD_X_RATIO), int(bh * PAD_Y_RATIO)
                    cx1, cy1 = max(0, int(x1) - px), max(0, int(y1) - py)
                    cx2, cy2 = min(fw, int(x2) + px), min(fh, int(y2) + py)
                    crop = frame[cy1:cy2, cx1:cx2]
                    if crop.size == 0:
                        continue

                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    if sharpness < MIN_SHARPNESS:
                        continue

                    img_tensor, ocr_vis, is_2line = preprocess_plate(crop)
                    logits = ocr(img_tensor.to(device))
                    text, conf = logit_indian_decode_with_conf(logits)
                    voter.update(tid, text, conf, bw, sharpness)

                    if debug_crops and tid not in saved_debug and voter.counts[tid] >= 3:
                        cv2.imwrite(f"debug_crops/tid_{tid:03d}_{'2L' if is_2line else '1L'}_{text}.jpg", ocr_vis)
                        saved_debug.add(tid)

                    best_plate = voter.get_best(tid)
                    tag = "[2L] " if is_2line else ""
                    label = f"ID:{tid} {tag}{best_plate}" if best_plate else f"ID:{tid} {tag}..."

                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(
                        frame, label, (int(x1), max(25, int(y1) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                    )

            out.write(frame)
            if show_preview:
                cv2.imshow("Indian LPR (press Q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    cap.release()
    out.release()
    if show_preview:
        cv2.destroyAllWindows()

    print("\n--- Final Detected Vehicles (Filtered & Voted) ---")
    for tid, cnt, plate in voter.get_final_vehicles():
        print(f"  Track {tid:03d} ({cnt:3d} valid frames) -> {plate}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Indian LPR on a video from the videos/ folder.")
    parser.add_argument("video", help="Video filename inside videos/ (e.g., car.mp4), or 0 for webcam")
    parser.add_argument("--no-show", action="store_true", help="Disable live preview window")
    parser.add_argument("--debug-crops", action="store_true", help="Save stitched OCR crops to debug_crops/")
    args = parser.parse_args()

    video_in, video_out = resolve_paths(args.video)
    run_video_lpr(video_in, video_out, show_preview=not args.no_show, debug_crops=args.debug_crops)