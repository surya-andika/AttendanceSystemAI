"""
Offline CPU benchmark for the Vision AI recognition pipeline stages.

Runs entirely against a static local image — no camera, no live Flask
server, no database writes beyond an in-memory SQLite instance created for
the import. This lets pipeline stage costs (and the old-vs-new alignment
comparison) be measured on this machine without a webcam.

Usage:
    python scripts/benchmark_offline.py [path/to/face.jpg] [--iterations N]

If no image path is given, the first .jpg found under dataset_wajah/ is
used. The image's pixel content is never printed, copied, or logged —
only timing numbers are reported. Run this locally with your own test
image; do not commit or publish any face image used here.
"""
import argparse
import glob
import os
import statistics
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

# Import app.py safely: disable background threads (no camera thread, no
# TTS thread), point it at a throwaway in-memory DB, and suppress the
# credential-bootstrap warning noise. This does not touch the real
# instance/attendance_modern.db.
os.environ.setdefault("VISION_AI_DISABLE_BACKGROUND_THREADS", "1")
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("FLASK_SECRET_KEY", "benchmark-only")
os.environ.setdefault("ADMIN_PASSWORD", "benchmark-only-unused")

import cv2  # noqa: E402
import face_recognition  # noqa: E402
import app as vision_app  # noqa: E402


def _percentile(sorted_vals, pct):
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f, c = int(k), min(int(k) + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def summarize(name, samples_ms):
    if not samples_ms:
        print(f"{name:<28} no samples")
        return None
    s = sorted(samples_ms)
    avg = sum(s) / len(s)
    median = statistics.median(s)
    p95 = _percentile(s, 95)
    print(f"{name:<28} avg={avg:8.1f}ms  median={median:8.1f}ms  p95={p95:8.1f}ms  n={len(s)}")
    return avg


def find_local_images():
    """All local .jpg files under dataset_wajah/ — used as CNN-vs-HOG
    benchmark inputs. Filenames/content are never printed or copied
    anywhere; only aggregate timing/detection numbers are reported."""
    return sorted(glob.glob(os.path.join(REPO_ROOT, "dataset_wajah", "*.jpg")))


def find_default_image():
    images = find_local_images()
    return images[0] if images else None


def benchmark_detector_backend(image_paths, model, iterations):
    """Run face detection with the given dlib/face_recognition model
    ('cnn' or 'hog') against every given local image, `iterations` times
    each. Returns (timing samples in ms, detected count, total attempts)."""
    samples = []
    detected = 0
    total = 0
    for path in image_paths:
        frame = cv2.imread(path)
        if frame is None:
            continue
        small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        for _ in range(iterations):
            total += 1
            t0 = time.perf_counter()
            locs = face_recognition.face_locations(rgb_small, model=model)
            samples.append((time.perf_counter() - t0) * 1000.0)
            if locs:
                detected += 1
    return samples, detected, total


def compare_detector_backends(image_paths, iterations):
    """Section 3 of the V2 Step 2 report: CNN vs HOG, on whatever local
    images are actually available. Reports speed and detection-success
    counts only — a single (or few) local photo(s) is not a basis for an
    accuracy claim, so none is made here."""
    print(f"\n=== CNN vs HOG detector comparison ({len(image_paths)} local image(s), "
          f"{iterations} iterations each) ===\n")
    if not image_paths:
        print("No local images found under dataset_wajah/ — skipping.")
        return

    for model in ("cnn", "hog"):
        samples, detected, total = benchmark_detector_backend(image_paths, model, iterations)
        print(f"--- model=\"{model}\" ---")
        summarize(f"face_detection ({model})", samples)
        print(f"{'detection rate':<28} {detected}/{total} attempts found >=1 face")
        # Encoding success: can face_recognition produce an embedding for
        # what was detected? (Uses the first detected box per image.)
        encode_ok = 0
        encode_total = 0
        for path in image_paths:
            frame = cv2.imread(path)
            if frame is None:
                continue
            small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            locs = face_recognition.face_locations(rgb_small, model=model)
            if not locs:
                continue
            encode_total += 1
            try:
                encodings = face_recognition.face_encodings(rgb_small, [locs[0]])
                if encodings:
                    encode_ok += 1
            except Exception:
                pass
        print(f"{'encoding success':<28} {encode_ok}/{encode_total} detections yielded an embedding\n")

    print("Limitations: this compares speed and detection/encoding success on "
          "whatever local test image(s) are available - currently very few. It is "
          "NOT a statement about which detector is 'more accurate' in general; that "
          "would need a real labeled multi-identity, multi-condition test set (see "
          "VISION_AI_V2_STEP2_REPORT.md, Threshold Calibration section, for the same "
          "caveat applied to distance calibration).")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", nargs="?", default=None, help="path to a local face image")
    parser.add_argument("--iterations", type=int, default=15)
    args = parser.parse_args()

    image_path = args.image or find_default_image()
    if not image_path or not os.path.exists(image_path):
        print("No test image found. Pass a path explicitly, e.g.:")
        print("  python scripts/benchmark_offline.py path/to/face.jpg")
        sys.exit(1)

    frame = cv2.imread(image_path)
    if frame is None:
        print("Failed to read image.")
        sys.exit(1)

    print(f"Using local test image: {os.path.basename(image_path)} ({frame.shape[1]}x{frame.shape[0]})")
    print(f"Iterations: {args.iterations}\n")

    resize_samples, detect_samples, landmark_samples = [], [], []
    old_align_samples, new_align_samples = [], []
    faces_found = 0

    for i in range(args.iterations):
        t0 = time.perf_counter()
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        resize_samples.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        face_locations = face_recognition.face_locations(rgb_small, model="cnn")
        detect_samples.append((time.perf_counter() - t0) * 1000.0)

        if not face_locations:
            continue

        t0 = time.perf_counter()
        face_landmarks_list = face_recognition.face_landmarks(rgb_small, face_locations)
        landmark_samples.append((time.perf_counter() - t0) * 1000.0)

        box = face_locations[0]
        landmarks = face_landmarks_list[0]
        if 'left_eye' not in landmarks or 'right_eye' not in landmarks:
            continue
        faces_found += 1

        # OLD path (default production behavior): align_and_encode_face
        # re-detects via a second full CNN pass on the rotated image.
        vision_app.FAST_ALIGN_ENABLED = False
        t0 = time.perf_counter()
        vision_app.align_and_encode_face(rgb_small, landmarks, face_location=box)
        old_align_samples.append((time.perf_counter() - t0) * 1000.0)

        # NEW path (opt-in, VISION_AI_FAST_ALIGN=1): transforms the known
        # box through the rotation matrix instead of re-detecting.
        vision_app.FAST_ALIGN_ENABLED = True
        t0 = time.perf_counter()
        vision_app.align_and_encode_face(rgb_small, landmarks, face_location=box)
        new_align_samples.append((time.perf_counter() - t0) * 1000.0)

    print(f"Frames with a usable face: {faces_found}/{args.iterations}\n")
    print("--- shared pipeline stages ---")
    summarize("resize_preprocess", resize_samples)
    summarize("face_detection (CNN)", detect_samples)
    summarize("landmark_extraction", landmark_samples)
    print()
    print("--- align_and_encode_face: OLD (redetect via CNN, current default) ---")
    old_avg = summarize("align_and_encode (old)", old_align_samples)
    print()
    print("--- align_and_encode_face: NEW (transform known box, VISION_AI_FAST_ALIGN=1) ---")
    new_avg = summarize("align_and_encode (new)", new_align_samples)
    print()

    if old_avg is not None and new_avg is not None and old_avg > 0:
        saved = old_avg - new_avg
        pct = saved / old_avg * 100.0
        print(f"Saved per matched face: {saved:.1f}ms ({pct:.0f}% of the old alignment step)")
        print("\nNOTE: measured on a single static local image, on this machine's CPU,")
        print("with no live camera involved. See VISION_AI_V2_BASELINE_REPORT.md for")
        print("hardware details and why this is not a substitute for a live-camera check.")

    compare_detector_backends(find_local_images(), args.iterations)


if __name__ == "__main__":
    main()
