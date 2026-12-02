"""
Check README.md
"""

import os
import time
import datetime

import cv2
import requests
from google import genai
from google.genai import types, errors

# ---------------- CONFIG ----------------
MODE = "vision"                   # "vision" or "ocr"
CAMERA_INDEX = 0 #You may need to change this if using a USB or otherwise external camera
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "#enter your topic here")

# Tried in order; if one is busy (503) or rate-limited (429), the next is used.
# Model IDs change every now and then. Check aistudio.google.com if you get "not found" or similar.
# If you're paying for an API, change these models to the paid version. Large performance increases when paying have been observed.
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash"]

MOTION_THRESHOLD = 0.05     # frame-to-frame change that counts as "camera/page is moving"
NEW_SCENE_THRESHOLD = 0.15  # change vs. last sent frame that counts as "something new on screen"
STABLE_SECONDS = 3.0        # scene must hold still this long before sending

# ---- SEND SCHEDULE: comment lines in or out to choose one or both----
# Option 1: Send when the display changes and then holds still:
# SEND_ON_CHANGE = True
SEND_ON_CHANGE = False

# Option 2: DEFAULT. Send on a fixed timer, whether display changes or not:
SEND_EVERY_SECONDS = None          # timer off
# SEND_EVERY_SECONDS = 300         # every 5 minutes
# SEND_EVERY_SECONDS = 3600        # every hour

MIN_SECONDS_BETWEEN_SENDS = 60     # rate limit for change sends (protects your API quota)
# -----------------------------------------------------------
LOOP_DELAY = 0.2            # seconds between frames
SEND_WIDTH = 1600           # resize photos to this width before upload (saves tokens)

SAVE_CAPTURES = True        # keep each sent photo in captures/ (handy for debugging + checking your send width)

# Privacy: pixelate faces before anything is saved, OCR'd or sent to Gemini.
FACE_BLUR = True
FACE_SCORE = 0.6            # detection confidence; lower = catches more, more false hits
FACE_DETECT_WIDTH = 960     # detect on a downscaled copy for speed
FACE_PAD = 0.25             # grow each face box by 25% so hair/edges are covered
FACE_MODEL_PATH = "models/face_detection_yunet_2023mar.onnx"
FACE_MODEL_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
                  "models/face_detection_yunet/face_detection_yunet_2023mar.onnx")

TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"   # ocr mode only

PROMPT = (
    "This is a camera photo of a monitoring dashboard or device display. "
    "Ignore glare, reflections and anything outside the display. "
    "Report the overall status in one line (OK / WARNING / CRITICAL), then list any "
    "alerts, failed checks or values that look abnormal, with their names and readings. "
    "Use plain text (no markdown symbols). Keep it under 100 words."
)
# ----------------------------------------

client = genai.Client()  # reads GEMINI_API_KEY from your env variables


# ---------- change detection (local, free) ----------
def thumb(frame):
    """Tiny, blurred, brightness-normalized grayscale version of the frame.
    Normalizing cancels the camera's auto-exposure drift and screen flicker,
    which otherwise look like 'changes' even when nothing moved."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    return cv2.normalize(small, None, 0, 255, cv2.NORM_MINMAX)


def diff(a, b):
    """Fraction of thumbnail pixels that changed by a lot (ignores small noise)."""
    return (cv2.absdiff(a, b) > 40).mean()


# ---------- face blurring (local, before anything leaves the machine) ----------
# YuNet face detector (OpenCV Zoo, MIT license). Downloaded once to models/.
# Fails closed: if the detector can't load, nothing is sent while FACE_BLUR is on.
_face_detector = None


def _load_face_detector():
    global _face_detector
    if _face_detector is None:
        if not os.path.exists(FACE_MODEL_PATH):
            print(f"Downloading face model to {FACE_MODEL_PATH}...")
            os.makedirs(os.path.dirname(FACE_MODEL_PATH), exist_ok=True)
            r = requests.get(FACE_MODEL_URL, timeout=30)
            r.raise_for_status()
            with open(FACE_MODEL_PATH, "wb") as f:
                f.write(r.content)
        _face_detector = cv2.FaceDetectorYN.create(FACE_MODEL_PATH, "", (320, 320),
                                                   score_threshold=FACE_SCORE)
    return _face_detector


def blur_faces(frame):
    """Return (copy of frame with faces pixelated, number of faces found).
    Pixelating to a tiny grid is effectively irreversible, unlike a light blur."""
    if not FACE_BLUR:
        return frame, 0

    h, w = frame.shape[:2]
    scale = min(1.0, FACE_DETECT_WIDTH / w)
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame

    det = _load_face_detector()
    det.setInputSize((small.shape[1], small.shape[0]))
    _, faces = det.detect(small)
    faces = [] if faces is None else faces

    out = frame.copy()
    for face in faces:
        x, y, bw, bh = (int(v / scale) for v in face[:4])
        pad = int(FACE_PAD * max(bw, bh))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
        if x1 <= x0 or y1 <= y0:
            continue
        tiny = cv2.resize(out[y0:y1, x0:x1], (8, 8), interpolation=cv2.INTER_AREA)
        out[y0:y1, x0:x1] = cv2.resize(tiny, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    return out, len(faces)


# ---------- building the request ----------
def image_part(frame):
    h, w = frame.shape[:2]
    if w > SEND_WIDTH:
        frame = cv2.resize(frame, (SEND_WIDTH, int(h * SEND_WIDTH / w)))
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return types.Part.from_bytes(data=jpg.tobytes(), mime_type="image/jpeg")


def ocr_text(frame):
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 31, 10)
    return " ".join(pytesseract.image_to_string(gray).split())


def build_contents(frame):
    if MODE == "vision":
        return [image_part(frame), PROMPT]
    text = ocr_text(frame)
    print(f"OCR text: {text[:300]}{'...' if len(text) > 300 else ''}")
    return [PROMPT.replace("camera photo of", "noisy OCR transcription of") + "\n\n" + text]


# ---------- calling Gemini with retry + fallback ----------
def ask(contents):
    for model in MODELS:
        for attempt in range(3):
            try:
                r = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(max_output_tokens=2048),
                )
                return (r.text or "(empty response)").strip(), model
            except errors.APIError as e:
                if e.code in (429, 500, 503):
                    wait = 2 * (2 ** attempt)          # 2s, 4s, 8s
                    print(f"  {model} busy ({e.code}), retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    raise
        print(f"  {model} still busy, trying next model...")
    raise RuntimeError("All models busy — try again in a minute.")


# ---------- output ----------
def push_to_phone(message, title="New output"):
    try:
        requests.post(f"https://ntfy.sh/{NTFY_TOPIC}", data=message.encode("utf-8"),
                      headers={"Title": title}, timeout=10)
    except requests.RequestException as e:
        print(f"  ntfy failed: {e}")


def save_capture(frame):
    try:
        os.makedirs("captures", exist_ok=True)
        name = datetime.datetime.now().strftime("captures/%Y%m%d_%H%M%S.jpg")
        cv2.imwrite(name, frame)
    except OSError as e:
        print(f"  couldn't save capture: {e}")


# ---------- main loop ----------
def main():
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(CAMERA_INDEX, backend)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Couldn't read from camera. Try a different CAMERA_INDEX.")
    if not SEND_ON_CHANGE and SEND_EVERY_SECONDS is None:
        raise SystemExit("Nothing to do: turn on SEND_ON_CHANGE or set SEND_EVERY_SECONDS.")
    if FACE_BLUR:
        _load_face_detector()   # download/load now so problems show up at startup
    print(f"Camera {frame.shape[1]}x{frame.shape[0]} | mode: {MODE} | Ctrl+C to stop")

    prev = thumb(frame)
    last_sent = None
    still_since = time.time()
    last_send_time = float("-inf")   # allow the first send right away
    waiting_msg_shown = False

    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(LOOP_DELAY)
            continue

        t = thumb(frame)
        if diff(t, prev) > MOTION_THRESHOLD:
            still_since = time.time()          # something moved; restart the stillness timer
        prev = t

        steady = time.time() - still_since >= STABLE_SECONDS
        change = 1.0 if last_sent is None else diff(t, last_sent)

        elapsed = time.time() - last_send_time
        changed = SEND_ON_CHANGE and steady and change > NEW_SCENE_THRESHOLD
        change_due = changed and elapsed >= MIN_SECONDS_BETWEEN_SENDS
        timer_due = SEND_EVERY_SECONDS is not None and elapsed >= SEND_EVERY_SECONDS

        if changed and not change_due and not waiting_msg_shown:
            print(f"Change detected ({change:.0%}), sending in {MIN_SECONDS_BETWEEN_SENDS - elapsed:.0f}s")
            waiting_msg_shown = True

        if change_due or timer_due:
            waiting_msg_shown = False
            last_send_time = time.time()   # counts failed attempts too, so errors can't spam
            reason = "change" if change_due else "timer"
            print(f"\nSending ({reason}, {change:.0%} different from last send)...")
            try:
                # Everything below uses the blurred copy. If blurring fails, the
                # exception skips the send entirely (fail closed).
                safe, n_faces = blur_faces(frame)
                if n_faces:
                    print(f"  blurred {n_faces} face(s)")
                if SAVE_CAPTURES:
                    save_capture(safe)
                answer, model = ask(build_contents(safe))
                print(f"--- {model} ---\n{answer}\n")
                push_to_phone(answer)
                last_sent = t              # only mark as done once it succeeded
            except Exception as e:
                print(f"Error: {e}")
                push_to_phone(str(e), title="Screen reader error")

        time.sleep(LOOP_DELAY)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
