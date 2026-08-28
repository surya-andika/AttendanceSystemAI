# Vision AI

Face Recognition Attendance with Guided Multi-Sample Enrollment and
Hybrid Liveness Detection

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0-black)](https://flask.palletsprojects.com/)
[![Dlib](https://img.shields.io/badge/Dlib-19.24-orange)](http://dlib.net/)

A web-based attendance system that replaces manual/RFID/PIN check-in with
face recognition, combined with a two-layer liveness check (a random active
challenge plus passive texture analysis) to resist photo- and screen-replay
"buddy punching."

Built as a course project for **Image Processing**, Informatics, Faculty of
Information Technology, Universitas Andalas (2026).

## Demo

🎥 Video walkthrough: [youtu.be/XK_2x4oag0o](https://youtu.be/XK_2x4oag0o)

Screenshots/GIFs are not yet included in this repository.

## Why This Project

Attendance systems based on a card, PIN, or RFID badge verify possession of
a token, not identity — anyone holding the token can check in on someone
else's behalf ("titip absen"). Vision AI verifies the person directly: a
camera match against a registered face, gated behind a liveness check so a
printed photo or a phone screen held up to the camera cannot pass.

This is an academic prototype, not a hardened enterprise product — see
[Known Limitations](#known-limitations) for what that means in practice.

## V2 Highlights

The original single-photo prototype has been reworked around two real
weaknesses found during testing: inconsistent recognition from a single
reference photo, and unnecessarily heavy CPU/GPU usage in the detection
pipeline.

- **Guided multi-sample enrollment** — up to 9 reference embeddings per
  person (3 center, 3 slight-left, 3 slight-right) instead of one photo,
  captured automatically over a few seconds with live on-screen guidance.
- **Multi-reference matching** — a registered identity is compared against
  *all* of its reference embeddings, using the minimum distance, not an
  average.
- **Centralized, selectable face detector** — `cnn` (default) or `hog`,
  chosen in exactly one place so recognition and enrollment can never
  drift apart.
- **`FAST_ALIGN`** — an opt-in fix for a duplicate CNN detection pass that
  used to run inside face alignment (see [Performance
  Engineering](#performance-engineering)).
- **Backward compatible** — pre-V2 single-embedding users keep working
  with no database migration; the storage format transparently supports
  both.
- **Real instrumentation, not marketing numbers** — opt-in pipeline timing
  (`benchmark.py`) and a face-distance CSV logger + FAR/FRR/EER
  calibration tool (`calibration.py`), so future accuracy claims can
  actually be reproduced from this repository instead of only cited.

## How It Works

```mermaid
flowchart LR
    A[Camera Frame] --> B[0.25x Resize]
    B --> C[Face Detection<br/>CNN or HOG]
    C --> D[Passive Texture Check<br/>Laplacian Variance]
    D -- pixel-flat / spoof --> R1[Rejected]
    D -- passes --> E[Face Alignment + Encoding<br/>128-d embedding]
    E --> F[Multi-Reference Identity Match<br/>min distance per identity]
    F -- no match --> R2[Unknown]
    F -- match --> G[Active Liveness Challenge<br/>blink / mouth / head turn]
    G -- already checked in today --> R3[Skip]
    G -- challenge passed --> H[Record Attendance in SQLite]
```

Every 2nd captured frame is processed. A matched, live face still has to
clear a randomly-ordered 3-step challenge (blink, open mouth, turn head)
before an attendance row is written — this is what stops a static photo or
a recording from checking someone in.

## Enrollment Flow

Registration is a guided capture session, not a single photo:

```
Admin clicks "Register" → enters a name
        ↓
CENTER phase: look straight — 3 accepted samples
        ↓
LEFT phase: turn slightly left — 3 accepted samples
        ↓
RIGHT phase: turn slightly right — 3 accepted samples
        ↓
Save (ideal: 9 embeddings) or, on timeout, save the partial
result IF every phase reached >=2 (>=6 total) — otherwise nothing
is saved at all
```

Each candidate frame passes a **quality gate** before it's even considered
(exactly one face, eye landmarks present, a minimum face-to-frame size
ratio, and the same Laplacian-sharpness check used for passive spoof
rejection) and a **non-blocking cooldown** (~250ms) between accepted
samples so three near-identical consecutive frames don't count as three
distinct references. The expensive 128-d embedding is only computed for a
frame that has already passed detection, quality, and pose-phase checks —
a frame that's the wrong pose or still in cooldown is skipped before that
cost is paid.

Live progress (current phase, per-phase counts, and calm feedback like
"face not detected yet" or "keep only one face in frame") is shown in the
registration modal, polling a small `GET /enrollment_status` endpoint
that exposes only phase labels, counts, and status text — never
embeddings, photos, or raw landmark data. An enrollment can be cancelled
at any point, which discards the in-progress session without creating or
updating any user.

## Face Recognition

Face detection and encoding use the `face_recognition` Python package's
selectable CNN or HOG detector (`VISION_AI_FACE_DETECTOR`, default `cnn`)
and its pre-trained dlib ResNet-based 128-d embedding model — no custom
model is trained in this project. This is **single-shot enrollment using a
pre-trained embedding model** in the sense that matters technically (no
model weights are ever updated), not one-shot *learning*.

Before encoding, a captured face is rotated so the eye line is horizontal
(affine transform from the eye landmarks). Each registered identity stores
one *or more* reference embeddings — legacy single-embedding rows and new
multi-sample rows are both read transparently, no migration required.
Identity matching computes the Euclidean distance from a live face to
*every* reference embedding a candidate identity has and keeps the
**minimum** (not an average — the closest reference to the current pose
should represent the identity, not a blend across all captured poses),
then compares that minimum against `FACE_MATCH_TOLERANCE`.

## Hybrid Liveness

**Passive** — a Laplacian-variance texture check on the face region. Flat,
low-frequency textures (typical of a printed photo or a phone screen) are
rejected before recognition runs. This is a **lightweight texture/
sharpness heuristic**, explicitly not a trained presentation-attack model
and not a claim of production-grade anti-spoofing — treat it as a basic
deterrent, not a security guarantee.

**Active** — once a face is recognized, the user must complete a random
sequence of 3 challenges (blink, open mouth, turn head) measured via Eye
Aspect Ratio, Mouth Aspect Ratio, and a landmark-distance head-turn ratio.
The head-turn check is a simple 2D landmark-ratio heuristic, not full 3D
head pose estimation. This challenge selection and its thresholds were not
changed by the V2 rework.

## Performance Engineering

Two CPU/GPU-cost issues were found and addressed with **opt-in** fixes
(off by default until confirmed on a live camera on your own hardware):

- **Duplicate detection inside alignment**: `align_and_encode_face()` used
  to run a full second CNN detection pass on the rotated frame, after the
  main loop had already detected the face once. `VISION_AI_FAST_ALIGN=1`
  transforms the already-known face box through the same rotation matrix
  instead of re-detecting — measured at roughly a 60-70% reduction in
  that step's cost on the development machine (see [Known
  Limitations](#known-limitations) for why that number isn't universal).
  Left off by default because it has not yet been verified against a live
  camera on this hardware; the fallback (`VISION_AI_FAST_ALIGN=0`, the
  default) preserves the original, already-verified behavior.
- **Full-resolution detection during enrollment**: enrollment used to run
  face detection on the full captured frame while normal recognition
  already used a 0.25x-resized frame; measured at roughly 5x the cost.
  Enrollment now shares recognition's 0.25x detection strategy — this one
  *is* the current default, since it doesn't change matching behavior,
  only which frame size detection runs on.

`benchmark.py` provides opt-in, zero-overhead-when-disabled pipeline
timing (`VISION_AI_BENCHMARK_MODE=1`) reporting rolling avg/median/p95 per
stage and an **analysis throughput** figure — deliberately not called
"camera FPS" or "recognition FPS", since it excludes `cap.read()` blocking
time and measures only the per-frame analysis cost.
`scripts/benchmark_offline.py` runs the same measurements against a static
local image with no camera required, including a CNN-vs-HOG comparison.

## Evaluation

The application computes a small amount of **live operational telemetry**
on the dashboard — an average similarity score and average inference time,
accumulated since the process started. These reset on every restart,
reflect only the current session's traffic, and are **not** a measured
accuracy figure — see [Why the similarity score isn't
"accuracy"](#why-the-similarity-score-isnt-accuracy) below.

This repository includes real tooling for measuring recognition quality
from actual data — a face-distance CSV logger
(`VISION_AI_DISTANCE_LOG=1`) and a calibration script
(`scripts/calibrate_threshold.py`) that computes genuine/impostor
distance distributions, FAR, FRR, balanced accuracy, and an approximate
EER from whatever has actually been logged. **As of this pass, there is
not yet enough labeled genuine/impostor data collected to calibrate
`FACE_MATCH_TOLERANCE`** — the tool reports `THRESHOLD CALIBRATION
PENDING DATA COLLECTION` rather than inventing a number, and
`FACE_MATCH_TOLERANCE` remains at its original value, **0.40**, unchanged.

Separately, the following figures are **reported academic evaluation
results** documented in the accompanying course report, not figures this
codebase can currently reproduce — they came from black-box testing
across 200 scenarios described in that report, whose methodology and raw
results are not included in this repository:

| Metric | Reported Value |
|---|---|
| Overall Accuracy | 95.3% |
| Precision (Face Recognition) | 94.8% |
| Recall (Face Recognition) | 96.1% |
| F1-Score | 95.44% |
| Passive Anti-Spoofing Accuracy | 97.5% |
| Active Liveness Accuracy | 96.8% |
| False Acceptance Rate (FAR) | 1.2% |
| False Rejection Rate (FRR) | 3.5% |
| Avg. Inference Time / Frame | 248 ms |
| Throughput | ~4 fps |

These two sets of numbers — the course report's historical figures above,
and this repository's own (currently pending) calibration tooling — are
kept deliberately separate and should not be conflated as one metric.

### Why the similarity score isn't "accuracy"

The on-screen match indicator and the dashboard's average are both
computed as `(1 - face_distance) * 100`. `face_distance` is a raw
Euclidean distance between two 128-d face embeddings — smaller means more
similar. Converting that to a percentage does **not** make it a calibrated
probability of correct identity, and averaging it across scans does
**not** make it a measured accuracy rate: accuracy requires comparing
predictions against labeled ground truth, which this running average never
does. The application does not call this figure "accuracy" or "confidence"
anywhere; the live scanner instead emphasizes plain outcomes — identity
verified, liveness verified, attendance recorded — and surfaces the raw
distance only in `VISION_AI_BENCHMARK_MODE=1` (diagnostic/debug output),
never as a headline percentage in normal use.

## Testing

```bash
pip install -r requirements-dev.txt
pytest tests/
```

The suite (128 tests at time of writing) runs against a temporary SQLite
file with the camera/TTS background threads disabled
(`VISION_AI_DISABLE_BACKGROUND_THREADS=1`) — it never touches
`instance/attendance_modern.db` and never requires a webcam. It covers
authentication/authorization, duplicate-attendance prevention, the
credential-bootstrap gating, the enrollment session state machine
(quality gate, cooldown, minimum-sample requirements, outcome
classification), backward-compatible embedding storage and multi-reference
matching, the detector-backend selection, and the FAR/FRR/EER calibration
math — the last of these against small synthetic distance values chosen to
make the arithmetic checkable by hand, never as a claim about this
application's real-world accuracy.

## Known Limitations

- **Webcam-bound**: the pipeline calls `cv2.VideoCapture(0)` on the host
  running Flask. It expects a physical camera on that machine — it does
  not capture a remote visitor's webcam through the browser. A server-hosted
  deployment (e.g. Vercel, a generic cloud VM without a camera) cannot
  provide a live camera feed this way; see the deployment note below.
- **CNN face detector is compute-heavy on CPU-only hardware**: `model="cnn"`
  is more accurate but slower than HOG-based detection on a CPU-only
  machine. On a CUDA-capable development machine, dlib's CNN detector
  silently uses the GPU and can end up *faster* than HOG there — so any
  timing numbers in this repository (including the `FAST_ALIGN` figures
  above) are specific to the hardware they were measured on and are not a
  universal claim; re-run `scripts/benchmark_offline.py` on your own
  target machine before relying on them.
- **`VISION_AI_FAST_ALIGN` is off by default**: benchmarked as a real
  improvement offline, but not yet confirmed against a live camera on
  varied real poses, so it stays opt-in rather than becoming the default.
  `VISION_AI_FAST_ALIGN=0` (the default) is kept as an explicit fallback
  for this reason — don't remove it without a live-camera comparison.
- **`FACE_MATCH_TOLERANCE` (0.40) is uncalibrated**: no labeled genuine/
  impostor dataset large enough to calibrate it exists yet (see
  Evaluation above). The calibration tooling is ready; the data isn't.
- **Passive anti-spoofing is a heuristic**: Laplacian variance thresholding
  is lightweight but sensitive to lighting/focus and not a trained
  presentation-attack classifier.
- **Head-turn detection is a 2D heuristic**: it compares landmark distances,
  not a full 3D head-pose estimate.
- **Single-camera, single-process demo architecture**: no multi-camera or
  horizontal-scaling support.
- **SQLite**: appropriate for local/demo scale, not concurrent multi-writer
  production load.
- **Dependency pin may not resolve on newer Python**: `requirements.txt`
  pins `dlib==19.24.2`; on newer Python environments, `pip install` may
  resolve a different `dlib` release instead if no prebuilt wheel matches
  the pin. Verify the install on your target Python version.
- **Face data is sensitive**: registered photos and embeddings are personal
  biometric-derived data. `dataset_wajah/`, `instance/`, and
  `benchmark_logs/` are all gitignored, so no new biometric data is tracked
  going forward — see [Privacy](#privacy) for what that does and doesn't
  cover.
- **No CSRF protection** on mutating admin routes beyond the session
  cookie itself — acceptable for a local academic demo, not for a public
  deployment.
- **Deployment claim**: a Vercel "homepage" link may be associated with
  this GitHub repository, but no Vercel/serverless deployment configuration
  (`vercel.json`, an `api/` entrypoint, etc.) exists in this codebase, and
  the architecture (a persistent background capture thread + local
  `cv2.VideoCapture`) is not compatible with Vercel's serverless model — it
  cannot receive a visitor's browser camera. Don't advertise that link as a
  working version of this system; the [video demo](#demo) is the accurate
  way to show it running.

## Future Improvements

- Lighter face detector (e.g. MediaPipe Face Mesh) to raise throughput
  further, once validated against real CPU-only hardware.
- Browser-based camera acquisition (WebRTC) so recognition can work against
  a visitor's own device camera instead of the host machine's.
- A trained presentation-attack-detection model in place of the Laplacian
  heuristic.
- PostgreSQL/cloud persistence for concurrent multi-writer use.
- Collecting real labeled genuine/impostor distance data (multiple test
  identities, varied conditions) to actually calibrate
  `FACE_MATCH_TOLERANCE` using the tooling already in this repository.

## Local Setup

**Prerequisites**

- Python 3.10+
- A webcam (built-in or external)
- CMake and a C++ compiler (required to build `dlib` from source on some platforms)

```bash
# 1. Clone
git clone https://github.com/SuryaAndika3005/AttendanceSystemAI.git
cd AttendanceSystemAI

# 2. Virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run (VISION_AI_DEMO_MODE bootstraps demo admin/hrd accounts on a fresh DB — see Configuration)
# Linux/Mac:
VISION_AI_DEMO_MODE=true python app.py
# Windows (PowerShell):
$env:VISION_AI_DEMO_MODE = "true"; python app.py
```

The app runs at `http://127.0.0.1:5000`. Without `VISION_AI_DEMO_MODE=true`
(or explicit `ADMIN_PASSWORD`/`HRD_PASSWORD`), a fresh database has no admin
account and you won't be able to log in — see [Configuration](#configuration).

## Configuration

See [`.env.example`](.env.example) for the full list:

| Variable | Purpose | Default if unset |
|---|---|---|
| `FLASK_SECRET_KEY` | Flask session signing key | random key generated per process start |
| `VISION_AI_DEMO_MODE` | Opt in to demo admin/hrd accounts when no explicit password is set | `false` — no demo account is created |
| `ADMIN_USERNAME` / `ADMIN_PASSWORD` | Superadmin bootstrap account | no account created unless set, or `VISION_AI_DEMO_MODE=true` (then `admin` / `admin123`) |
| `HRD_USERNAME` / `HRD_PASSWORD` | HRD bootstrap account | no account created unless set, or `VISION_AI_DEMO_MODE=true` (then `hrd` / `hrd123`) |
| `DATABASE_URL` | SQLAlchemy database URI | `sqlite:///attendance_modern.db` |
| `VISION_AI_BENCHMARK_MODE` | Print rolling avg/median/p95 pipeline-stage timings (and surface raw match distance in diagnostics) | `false` — no timing overhead, no extra output |
| `VISION_AI_DISTANCE_LOG` | Log every face-distance comparison to a local CSV (labels + numeric distance only — no images/embeddings) | `false` |
| `VISION_AI_DISTANCE_LOG_PATH` | Where that CSV is written | `benchmark_logs/distance_log.csv` |
| `VISION_AI_DISTANCE_LOG_EXPECTED` | Ground-truth identity label to tag logged rows with during a manual test | empty |
| `VISION_AI_FAST_ALIGN` | Skip the second CNN detector pass in `align_and_encode_face` by transforming the already-known face box instead of re-detecting | `false` (i.e. `VISION_AI_FAST_ALIGN=0`) — kept as the verified fallback; see Performance Engineering |
| `VISION_AI_FACE_DETECTOR` | Face detector backend: `cnn` or `hog` (same dlib/face_recognition stack, no new dependency) | `cnn` — invalid values fall back to `cnn` with a warning |
| `VISION_AI_REJECT_THRESHOLD` | Enables a 3rd "UNCERTAIN" recognition state between `FACE_MATCH_TOLERANCE` (accept) and this value (reject) | unset — recognition stays binary ACCEPT/REJECT until real calibration data justifies a value |

**No admin account is created by default.** To get a working login, either:

- set `ADMIN_PASSWORD` (and optionally `HRD_PASSWORD`) explicitly, or
- set `VISION_AI_DEMO_MODE=true` for a local demo run, which bootstraps
  `admin` / `admin123` and `hrd` / `hrd123` only when the corresponding
  password env var isn't already set.

Once an account exists in the database, it persists across restarts
regardless of these settings — the gate only controls whether a *new*
account gets created on an empty database. Never enable
`VISION_AI_DEMO_MODE` on anything reachable outside your own machine.

## Privacy

Registered face photos and embeddings are personal, biometric-derived
data. This repository handles that as follows:

- `dataset_wajah/` (reference photos), `instance/` (the SQLite database,
  which stores face embeddings and attendance history), and
  `benchmark_logs/` (opt-in distance-comparison CSVs) are all gitignored —
  none of this is tracked going forward.
- The distance-comparison CSV logger records only a sample id, identity
  labels, a numeric distance, and an accept/reject decision — never an
  image or an embedding vector.
- The live enrollment-status endpoint used by the registration UI exposes
  only phase labels, integer counts, and status text — never embeddings,
  photos, or raw landmark data.
- **Known gap**: earlier in this project's history, before the current
  `.gitignore` rules existed, a database snapshot containing a real
  registered face and reference photos were committed to this
  repository's git history. They are no longer present in the current
  `HEAD`, but remain technically recoverable from historical commits on
  the public remote until that history is deliberately rewritten (a
  separate, explicit operation from normal development — not performed as
  part of routine commits).

If you clone this repository to experiment, use dummy/test identities for
any face you register rather than your own, and keep `benchmark_logs/`
and `instance/` local.

## Academic Context

This is a course project ("Tugas Besar") for Image Processing, Informatics,
Faculty of Information Technology, Universitas Andalas (2026). It was
built to demonstrate applied computer vision (face detection, alignment,
recognition, liveness) end-to-end in a working web application, not to be
an enterprise attendance platform. Development proceeded in stages — an
initial working prototype, followed by a V2 pass focused specifically on
CPU/GPU efficiency and recognition reliability once real usage exposed
those as the prototype's actual weak points, rather than adding new
detection models.

## Author

**Surya Andika**
NIM 2311533005 · Informatics, Faculty of Information Technology, Universitas Andalas
[GitHub @SuryaAndika3005](https://github.com/SuryaAndika3005)

Full report: *Vision AI: Sistem Presensi Cerdas Berbasis Web Menggunakan
Face Recognition dan Hybrid Liveness Detection* (2026)

## Tech Stack

| Component | Technology | Version |
|---|---|---|
| Language | Python | 3.10+ |
| Web Framework | Flask | 3.0.0 |
| ORM | Flask-SQLAlchemy | 3.1.1 |
| Computer Vision | OpenCV (headless) | 4.8.1 |
| Face Detection & Landmarks | Dlib | 19.24.2 (pinned; see [Known Limitations](#known-limitations)) |
| Face Recognition Wrapper | face_recognition | 1.3.0 |
| Database | SQLite | — |
| Frontend | HTML5, Bootstrap | 5.3.0 |
| Charts | Chart.js | latest via CDN (unpinned) |
| Text-to-Speech | pyttsx3 | 2.90 |
| WSGI server (listed, not wired up) | Gunicorn | 21.2.0 |

## Project Structure

```
AttendanceSystemAI/
├── app.py                      # Flask app: routes, DB models, CV/liveness pipeline
├── benchmark.py                 # Opt-in pipeline timing + distance-calibration CSV logger
├── enrollment.py                 # Multi-sample enrollment: storage codec, matching, quality gate, session state machine
├── calibration.py                # Threshold-calibration analysis (FAR/FRR/EER) over the distance-log CSV
├── requirements.txt             # Runtime dependencies
├── requirements-dev.txt         # + pytest, for running the test suite
├── .env.example                  # Documented optional environment variables
├── .gitignore
├── dataset_wajah/               # Registered face photos (gitignored, created at runtime)
├── instance/
│   └── attendance_modern.db     # SQLite DB (gitignored; see Privacy)
├── benchmark_logs/               # Gitignored: distance-log CSV output (VISION_AI_DISTANCE_LOG=1)
├── scripts/
│   ├── benchmark_offline.py     # Offline (no-camera) pipeline stage + CNN-vs-HOG benchmark
│   ├── calibrate_threshold.py   # CLI: FAR/FRR/EER report from the distance-log CSV
│   └── reset_test_state.py      # Safe, dry-run-by-default test-data reset (test-prefixed users/attendance only)
├── templates/
│   ├── index.html               # Landing page
│   ├── scanner.html             # Live scanner (attendance capture)
│   ├── dashboard.html           # Admin analytics dashboard + guided enrollment UI
│   └── login.html               # Admin login
└── tests/
    ├── conftest.py
    ├── test_app.py                     # Auth, authorization, and attendance-logic tests
    ├── test_bootstrap_modes.py         # Credential-bootstrap gating tests
    ├── test_detector_config.py         # VISION_AI_FACE_DETECTOR selection/fallback tests
    ├── test_backward_compat.py         # Legacy vs V2 embedding storage, matched together
    ├── test_benchmark.py               # benchmark.py unit tests
    ├── test_calibration.py             # calibration.py (FAR/FRR/EER math) unit tests
    ├── test_enrollment.py              # enrollment.py (storage, matching, quality gate, session) unit tests
    ├── test_enrollment_status.py       # Live status/cancel endpoint tests
    ├── test_enrollment_finalize.py     # Save/no-save decision tests (minimum-sample rule)
    └── test_alignment_transform.py     # Fast-align coordinate-transform math tests
```

## License

Built for academic coursework. Please attribute if you reference or reuse
this project. No formal open-source license file is currently attached to
this repository.
