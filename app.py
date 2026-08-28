from flask import Flask, render_template, Response, jsonify, request, session, redirect, url_for, make_response, send_from_directory
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from functools import wraps
from datetime import datetime, timedelta
import cv2
import face_recognition
import numpy as np
import os
import secrets
import threading
import math
import pyttsx3
import time
import queue
import csv
from io import StringIO
import random
import platform
import json

from benchmark import PipelineBenchmark, DistanceLogger
from calibration import classify_match
from enrollment import (
    EnrollmentSession, PHASE_PROMPTS, PHASE_LABELS,
    parse_stored_embeddings, serialize_embeddings,
    identify_best_match, evaluate_frame_quality,
    OUTCOME_COMPLETED, OUTCOME_TIMEOUT_PARTIAL, OUTCOME_TIMEOUT_FAILED,
)

app = Flask(__name__)

# Secret key: use FLASK_SECRET_KEY from the environment when provided. If not
# set (e.g. local/academic demo use), generate a random key at startup so no
# static secret ever ships in source control. This invalidates sessions on
# every restart when no env var is set, which is fine for this use case.
app.secret_key = os.environ.get('FLASK_SECRET_KEY') or secrets.token_hex(32)

# ==========================================
# KONFIGURASI DATABASE MODERN (RDBMS ORM)
# ==========================================
app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DATABASE_URL', 'sqlite:///attendance_modern.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

DATASET_DIR = "dataset_wajah"
if not os.path.exists(DATASET_DIR): os.makedirs(DATASET_DIR)

# ==========================================
# STRUKTUR TABEL (MODELS) 
# ==========================================
class User(db.Model):
    __tablename__ = 'users'
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    nama = db.Column(db.String(100), unique=True, nullable=False)
    waktu_daftar = db.Column(db.DateTime, default=datetime.utcnow)
    encoding = db.Column(db.Text, nullable=True)

class Attendance(db.Model):
    __tablename__ = 'attendance'
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    nama = db.Column(db.String(100), nullable=False)
    tanggal = db.Column(db.String(20), nullable=False)
    waktu = db.Column(db.String(20), nullable=False)
    status = db.Column(db.String(20), nullable=False)

class Admin(db.Model):
    __tablename__ = 'admins'
    username = db.Column(db.String(50), primary_key=True)
    password = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False, default='hrd')

class Setting(db.Model):
    __tablename__ = 'settings'
    id = db.Column(db.Integer, primary_key=True)
    key = db.Column(db.String(50), unique=True, nullable=False)
    value = db.Column(db.String(100), nullable=False)

app_settings = {}

def load_settings():
    global app_settings
    with app.app_context():
        settings = Setting.query.all()
        for s in settings: app_settings[s.key] = s.value

# Bootstrap credentials for the initial admin accounts.
#
# - If ADMIN_PASSWORD / HRD_PASSWORD are set explicitly, those are always
#   used to create the account (this is a deliberate choice by whoever is
#   running the app, demo mode or not).
# - Otherwise, predictable admin/admin123 + hrd/hrd123 accounts are ONLY
#   bootstrapped when VISION_AI_DEMO_MODE is explicitly enabled. Without
#   demo mode and without explicit passwords, no default account is
#   created at all — the runtime will not silently expose predictable
#   credentials.
DEMO_MODE = os.environ.get('VISION_AI_DEMO_MODE', '').strip().lower() in ('1', 'true', 'yes')

ADMIN_USERNAME = os.environ.get('ADMIN_USERNAME', 'admin')
ADMIN_PASSWORD = os.environ.get('ADMIN_PASSWORD')
HRD_USERNAME = os.environ.get('HRD_USERNAME', 'hrd')
HRD_PASSWORD = os.environ.get('HRD_PASSWORD')

if not ADMIN_PASSWORD and DEMO_MODE:
    ADMIN_PASSWORD = 'admin123'
    print(f"[DEMO MODE] ADMIN_PASSWORD not set. Bootstrapping demo account "
          f"'{ADMIN_USERNAME}' with the default password 'admin123'. "
          f"Do not enable VISION_AI_DEMO_MODE outside a local/academic demo.")
if not HRD_PASSWORD and DEMO_MODE:
    HRD_PASSWORD = 'hrd123'
    print(f"[DEMO MODE] HRD_PASSWORD not set. Bootstrapping demo account "
          f"'{HRD_USERNAME}' with the default password 'hrd123'. "
          f"Do not enable VISION_AI_DEMO_MODE outside a local/academic demo.")

with app.app_context():
    db.create_all()
    if ADMIN_PASSWORD:
        if not Admin.query.filter_by(username=ADMIN_USERNAME).first():
            db.session.add(Admin(username=ADMIN_USERNAME, password=generate_password_hash(ADMIN_PASSWORD), role='superadmin'))
    elif not Admin.query.filter_by(role='superadmin').first():
        print("[WARNING] No superadmin account exists and none was bootstrapped: "
              "set ADMIN_PASSWORD, or set VISION_AI_DEMO_MODE=true for a local demo account.")

    if HRD_PASSWORD:
        if not Admin.query.filter_by(username=HRD_USERNAME).first():
            db.session.add(Admin(username=HRD_USERNAME, password=generate_password_hash(HRD_PASSWORD), role='hrd'))
    elif not Admin.query.filter_by(role='hrd').first():
        print("[WARNING] No HRD account exists and none was bootstrapped: "
              "set HRD_PASSWORD, or set VISION_AI_DEMO_MODE=true for a local demo account.")

    default_settings = {
        'batas_waktu': '08:30:00',
        'ear_threshold': '0.20',
        'mar_threshold': '0.45',
        'spoof_threshold': '50.0'
    }
    for k, v in default_settings.items():
        if not Setting.query.filter_by(key=k).first():
            db.session.add(Setting(key=k, value=v))
    db.session.commit()
    
load_settings()

# ==========================================
# VARIABEL GLOBAL STATISTIK (DASHBOARD & AI)
# ==========================================
# known_face_encodings[i] is a LIST of one or more 128-d reference
# embeddings for known_face_names[i] (legacy single-embedding users have a
# one-element list) — see enrollment.py's identify_best_match(), which
# matches against the minimum distance across an identity's references.
known_face_encodings, known_face_names = [], []
wajah_sudah_absen = {}
tanggal_terakhir_absen = datetime.now().date()
FACE_MATCH_TOLERANCE = 0.40

# `dist` here is a raw Euclidean face-embedding distance, and the
# percentage the UI/dashboard derive from it (see `match_score` below) is a
# similarity indicator computed as (1 - dist) * 100 — NOT a calibrated
# probability or a measured recognition-accuracy figure. No probability
# calibration has been performed for this project; see
# VISION_AI_V2_BASELINE_REPORT.md for the full explanation and what would
# be required to calibrate it (labeled genuine/impostor distance data).

# Opt-in instrumentation (both no-ops unless their env vars are set — see
# benchmark.py). VISION_AI_FAST_ALIGN is a separate, off-by-default flag
# for the experimental alignment optimization evaluated in the V2 baseline
# report; it has been benchmarked offline but not verified against a live
# camera, so it defaults to the original (slower, already-verified)
# behavior.
_bench = PipelineBenchmark()
_distance_logger = DistanceLogger()
FAST_ALIGN_ENABLED = os.environ.get('VISION_AI_FAST_ALIGN', '').strip().lower() in ('1', 'true', 'yes')

# Selectable face-detector backend. 'cnn' (default) is the previously
# verified behavior; 'hog' is a CPU-friendlier alternative from the same
# dlib/face_recognition stack (no new dependency). Read once at startup —
# not per frame — and used everywhere via detect_faces() below, so
# registration and recognition can never accidentally use different
# detector modes. See VISION_AI_V2_STEP2_REPORT.md for the CNN-vs-HOG
# benchmark.
_VALID_DETECTORS = ('cnn', 'hog')
FACE_DETECTOR_MODEL = os.environ.get('VISION_AI_FACE_DETECTOR', 'cnn').strip().lower()
if FACE_DETECTOR_MODEL not in _VALID_DETECTORS:
    print(f"[WARNING] Unknown VISION_AI_FACE_DETECTOR='{FACE_DETECTOR_MODEL}', falling back to 'cnn'.")
    FACE_DETECTOR_MODEL = 'cnn'

def detect_faces(rgb_frame):
    """Centralized face-location detection — the single place that reads
    FACE_DETECTOR_MODEL, so every caller (registration, recognition,
    alignment's internal re-detect) uses the same backend."""
    return face_recognition.face_locations(rgb_frame, model=FACE_DETECTOR_MODEL)

# Optional three-state ACCEPT/UNCERTAIN/REJECT zone (calibration.classify_match).
# Left unset (None) by default, which makes classify_match collapse to the
# existing binary ACCEPT/REJECT behavior driven by FACE_MATCH_TOLERANCE —
# see calibration.py. Only set this once real calibration data (via
# VISION_AI_DISTANCE_LOG=1 + scripts/calibrate_threshold.py) justifies a
# real reject threshold; no value is invented here.
_reject_threshold_raw = os.environ.get('VISION_AI_REJECT_THRESHOLD')
REJECT_THRESHOLD = float(_reject_threshold_raw) if _reject_threshold_raw else None

# Variabel Pelacak Statistik Global
total_scans = 0
total_match_score = 0.0
total_inference_time = 0.0

output_frame = None
frame_lock = threading.Lock()
latest_scan_event = {}

registration_request = None
registration_response = None
enrollment_session = None  # active EnrollmentSession, or None between sessions
# Set by /cancel_enrollment (a different thread than camera_worker); a
# plain bool write/read is safe under the GIL, so camera_worker only ever
# reads this at the top of its own enrollment handling — no lock needed,
# and no risk of camera_worker being handed a half-mutated session object.
enrollment_cancel_requested = False
audio_queue = queue.Queue()

def audio_worker():
    try:
        engine = pyttsx3.init()
        voices = engine.getProperty('voices')
        for voice in voices:
            if 'indonesia' in voice.name.lower() or 'id' in voice.id.lower():
                engine.setProperty('voice', voice.id)
                break
        engine.setProperty('rate', 150)
        while True:
            teks = audio_queue.get()
            if teks is None: break
            try: engine.say(teks); engine.runAndWait()
            except: pass
            audio_queue.task_done()
    except: pass

# Background worker threads (camera capture, TTS) can be disabled for
# automated tests / CI where no webcam or audio device is available.
BACKGROUND_THREADS_ENABLED = os.environ.get('VISION_AI_DISABLE_BACKGROUND_THREADS') != '1'

if BACKGROUND_THREADS_ENABLED:
    threading.Thread(target=audio_worker, daemon=True).start()
def ucapkan_pesan(teks): audio_queue.put(teks)

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'logged_in' not in session: return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def superadmin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'logged_in' not in session: return redirect(url_for('login'))
        if session.get('role') != 'superadmin': 
            return jsonify({"status": "error", "message": "Akses Ditolak!"}), 403
        return f(*args, **kwargs)
    return decorated_function

def _face_laplacian_variance(frame_bgr, top, right, bottom, left):
    """Laplacian variance of the face ROI — the same lightweight
    texture/sharpness heuristic used for passive spoof rejection AND for
    the enrollment quality gate (see enrollment.evaluate_frame_quality).
    Not a trained presentation-attack model; document it as such."""
    h, w = frame_bgr.shape[:2]
    t, b = max(0, top - 20), min(h, bottom + 20)
    l, r = max(0, left - 20), min(w, right + 20)
    face_roi = frame_bgr[t:b, l:r]
    if face_roi.size == 0: return 0.0
    gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def is_spoof_texture(frame_bgr, top, right, bottom, left):
    laplacian_var = _face_laplacian_variance(frame_bgr, top, right, bottom, left)
    threshold = float(app_settings.get('spoof_threshold', 50.0))
    return laplacian_var < threshold

def _transform_box(box, M, frame_shape):
    """Map a (top, right, bottom, left) box through affine matrix M, returning
    the enclosing axis-aligned box in the transformed image, clipped to
    frame bounds. Returns None if the result is degenerate (zero-area)."""
    top, right, bottom, left = box
    corners = np.array([[left, top], [right, top], [right, bottom], [left, bottom]], dtype=np.float64)
    homogeneous = np.hstack([corners, np.ones((4, 1))])
    transformed = homogeneous @ M.T
    xs, ys = transformed[:, 0], transformed[:, 1]
    h, w = frame_shape[:2]
    new_left, new_right = max(0, int(np.floor(xs.min()))), min(w, int(np.ceil(xs.max())))
    new_top, new_bottom = max(0, int(np.floor(ys.min()))), min(h, int(np.ceil(ys.max())))
    if new_right <= new_left or new_bottom <= new_top: return None
    return (new_top, new_right, new_bottom, new_left)

def align_and_encode_face(rgb_frame, landmarks, face_location=None):
    """Rotate the frame so the eye line is horizontal, then encode the face.

    By default (VISION_AI_FAST_ALIGN unset), this re-detects the face on the
    rotated image via a second full CNN detector pass, exactly as before —
    behavior is unchanged from the previously-shipped version.

    If VISION_AI_FAST_ALIGN=1 and the caller supplies the already-known
    `face_location` (top, right, bottom, left) from the detection that ran
    before alignment, that box is instead transformed through the same
    rotation matrix, skipping the second CNN pass entirely. This has been
    benchmarked offline (see scripts/benchmark_offline.py and
    VISION_AI_V2_BASELINE_REPORT.md) but NOT verified against a live camera,
    so it is opt-in rather than the default.
    """
    if 'left_eye' not in landmarks or 'right_eye' not in landmarks: return None
    left_center = np.array(landmarks['left_eye']).mean(axis=0).astype(int)
    right_center = np.array(landmarks['right_eye']).mean(axis=0).astype(int)
    angle = np.degrees(np.arctan2(right_center[1] - left_center[1], right_center[0] - left_center[0]))
    eyes_center = (int((left_center[0] + right_center[0]) / 2), int((left_center[1] + right_center[1]) / 2))
    M = cv2.getRotationMatrix2D(eyes_center, angle, 1.0)
    aligned_face = cv2.warpAffine(rgb_frame, M, (rgb_frame.shape[1], rgb_frame.shape[0]), flags=cv2.INTER_CUBIC)

    if FAST_ALIGN_ENABLED and face_location is not None:
        _t = time.perf_counter()
        transformed_box = _transform_box(face_location, M, aligned_face.shape)
        _bench.record('align_box_transform', (time.perf_counter() - _t) * 1000.0)
        if transformed_box is None: return None
        _t = time.perf_counter()
        encodings = face_recognition.face_encodings(aligned_face, [transformed_box])
        _bench.record('align_encode', (time.perf_counter() - _t) * 1000.0)
        return encodings[0] if encodings else None

    _t = time.perf_counter()
    aligned_locs = detect_faces(aligned_face)
    _bench.record('align_redetect_cnn', (time.perf_counter() - _t) * 1000.0)
    if aligned_locs:
        _t = time.perf_counter()
        encoding = face_recognition.face_encodings(aligned_face, aligned_locs)[0]
        _bench.record('align_encode', (time.perf_counter() - _t) * 1000.0)
        return encoding
    return None

def load_registered_faces():
    global known_face_encodings, known_face_names
    known_face_encodings.clear()
    known_face_names.clear()
    with app.app_context():
        users = User.query.filter(User.encoding.isnot(None)).all()
        for u in users:
            try:
                # Accepts both the legacy single-embedding form and the V2
                # multi-embedding form transparently — see enrollment.py.
                embeddings = parse_stored_embeddings(u.encoding)
                if not embeddings: continue
                known_face_encodings.append(embeddings)
                known_face_names.append(u.nama)
            except: pass

def muat_absensi_hari_ini():
    global wajah_sudah_absen, tanggal_terakhir_absen
    wajah_sudah_absen.clear()
    tanggal_terakhir_absen = datetime.now().date()
    with app.app_context():
        logs = Attendance.query.filter_by(tanggal=tanggal_terakhir_absen.strftime("%Y-%m-%d")).all()
        for log in logs: wajah_sudah_absen[log.nama] = log.waktu

load_registered_faces()
muat_absensi_hari_ini()

def hitung_jarak(p1, p2): return math.hypot(p2[0] - p1[0], p2[1] - p1[1])
def eye_aspect_ratio(eye):
    A, B, C = hitung_jarak(eye[1], eye[5]), hitung_jarak(eye[2], eye[4]), hitung_jarak(eye[0], eye[3])
    return (A + B) / (2.0 * C) if C != 0 else 0
def mouth_aspect_ratio(top_lip, bottom_lip):
    w = hitung_jarak(top_lip[0], top_lip[6])
    h_avg = (hitung_jarak(top_lip[2], bottom_lip[4]) + hitung_jarak(top_lip[3], bottom_lip[3]) + hitung_jarak(top_lip[4], bottom_lip[2])) / 3.0
    return h_avg / w if w != 0 else 0
def detect_head_pose(face_landmarks):
    try:
        chin, nose = face_landmarks.get('chin'), face_landmarks.get('nose_bridge')
        if not chin or not nose: return "TENGAH"
        ratio = hitung_jarak(chin[0], nose[-1]) / hitung_jarak(chin[-1], nose[-1])
        if ratio < 0.75: return "KANAN"
        elif ratio > 1.35: return "KIRI"
        return "TENGAH"
    except: return "TENGAH"

def catat_kehadiran_db(nama):
    try:
        with app.app_context():
            now = datetime.now()
            tanggal, jam = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")
            if Attendance.query.filter_by(nama=nama, tanggal=tanggal).first(): return None, None
            
            batas = app_settings.get('batas_waktu', '08:30:00')
            batas_waktu = datetime.strptime(batas, "%H:%M:%S").time()
            status = "Tepat Waktu" if now.time() <= batas_waktu else "Terlambat"
            
            new_log = Attendance(nama=nama, tanggal=tanggal, waktu=jam, status=status)
            db.session.add(new_log)
            db.session.commit()
            return jam, status
    except: return None, None

def finalize_enrollment(enrollment_session, photo_frame):
    """Decide whether a finished EnrollmentSession should be saved, and if
    so, persist it (User row + in-memory known-faces cache + reference
    photo). Returns the dict to use as the /register_face response.

    Only OUTCOME_COMPLETED (every phase hit its ideal 3/3/3 target) or
    OUTCOME_TIMEOUT_PARTIAL (timed out, but every phase still met the >=2
    minimum fallback, >=6 total) results in a saved user.
    OUTCOME_TIMEOUT_FAILED creates/updates nothing — single-sample
    "enrollment" is no longer possible. Extracted as its own function
    (rather than inlined in camera_worker) so this decision is directly
    unit-testable without a camera.
    """
    outcome = enrollment_session.outcome()
    # Development-safe console summary: identity label, phase counts, and
    # an outcome tag only — never images or embeddings.
    print(f"[ENROLLMENT] '{enrollment_session.name}' outcome={outcome}\n{enrollment_session.summary_text()}")
    if outcome not in (OUTCOME_COMPLETED, OUTCOME_TIMEOUT_PARTIAL):
        return {
            "status": "error",
            "code": "ENROLLMENT_INCOMPLETE",
            "message": "Pendaftaran belum cukup: minimal 2 sampel diterima untuk tiap pose (tengah/kiri/kanan).",
            "missing": enrollment_session.missing_counts(),
            "phase_summary": enrollment_session.summary_text(),
        }

    encoding_json = serialize_embeddings(enrollment_session.embeddings)
    safe_filename = secure_filename(enrollment_session.name) or "unnamed"
    filepath = os.path.join(DATASET_DIR, f"{safe_filename}.jpg")
    if photo_frame is not None:
        cv2.imwrite(filepath, photo_frame)

    with app.app_context():
        new_user = User(nama=enrollment_session.name, encoding=encoding_json)
        db.session.add(new_user)
        db.session.commit()

    known_face_encodings.append(enrollment_session.embeddings)
    known_face_names.append(enrollment_session.name)
    return {
        "status": "success",
        "outcome": outcome,
        "samples_collected": enrollment_session.total_collected(),
        "samples_target": enrollment_session.total_target(),
        "phase_summary": enrollment_session.summary_text(),
    }

_ENROLLMENT_STATUS_FIELDS = (
    "active", "identity", "current_phase", "center_count", "left_count",
    "right_count", "target_per_phase", "samples_collected", "samples_target",
    "status", "message", "outcome", "phase_summary", "missing",
    "last_rejection_reason",
)

def get_enrollment_status():
    """Read-only, JSON-safe enrollment status for the /enrollment_status
    polling endpoint. Exposes only phase labels, integer counts, and
    status/outcome/message/reason-code text — NEVER face embeddings,
    photos, raw landmark arrays, or any other database internals. Every
    field this can return is one of _ENROLLMENT_STATUS_FIELDS (see the
    test that asserts this). `last_rejection_reason` is one of a fixed
    small set of diagnostic codes (enrollment.REJECTION_REASONS, e.g.
    "wrong_pose") or null — the frontend maps it to calm Indonesian text;
    it is cleared as soon as a frame is next accepted."""
    session = enrollment_session
    if session is not None:
        phase = session.current_phase
        counts = session.counts
        return {
            "active": True,
            "identity": session.name,
            "current_phase": PHASE_LABELS.get(phase, phase),
            "center_count": counts.get("TENGAH", 0),
            "left_count": counts.get("KIRI", 0),
            "right_count": counts.get("KANAN", 0),
            "target_per_phase": session.samples_per_phase,
            "samples_collected": session.total_collected(),
            "samples_target": session.total_target(),
            "status": "in_progress",
            "message": PHASE_PROMPTS.get(phase, ""),
            "outcome": None,
            "phase_summary": session.summary_text(),
            "missing": None,
            "last_rejection_reason": session.last_rejection_reason,
        }

    resp = registration_response
    if resp is not None:
        return {
            "active": False,
            "identity": None,
            "current_phase": None,
            "center_count": None,
            "left_count": None,
            "right_count": None,
            "target_per_phase": None,
            "samples_collected": resp.get("samples_collected"),
            "samples_target": resp.get("samples_target"),
            "status": resp.get("status", "error"),
            "message": resp.get("message", ""),
            "outcome": resp.get("outcome") or resp.get("code"),
            "phase_summary": resp.get("phase_summary"),
            "missing": resp.get("missing"),
            "last_rejection_reason": None,
        }

    return {
        "active": False, "identity": None, "current_phase": None,
        "center_count": None, "left_count": None, "right_count": None,
        "target_per_phase": None, "samples_collected": None, "samples_target": None,
        "status": "idle", "message": "", "outcome": None,
        "phase_summary": None, "missing": None, "last_rejection_reason": None,
    }

def camera_worker():
    global output_frame, wajah_sudah_absen, tanggal_terakhir_absen, latest_scan_event
    global registration_request, registration_response, enrollment_session
    global enrollment_cancel_requested
    global total_scans, total_match_score, total_inference_time

    if platform.system() == 'Windows':
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(0)

    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    else:
        print("PERINGATAN: Tidak ada kamera fisik terdeteksi (Mode Cloud Berjalan).")

    frame_counter = 0
    cached_face_locations, cached_colors, cached_display_texts, cached_metrics = [], [], [], []
    active_challenges = {}
    available_actions = ["KEDIPKAN MATA", "BUKA MULUT", "TOLEH KIRI", "TOLEH KANAN"]
    enrollment_photo_frame = None  # last accepted frame of the current session, for the reference photo

    while True:
        try:
            _t = time.perf_counter()
            success, frame = cap.read()
            _bench.record('capture', (time.perf_counter() - _t) * 1000.0)
            if not success or frame is None:
                time.sleep(0.05); continue
            frame = cv2.flip(frame, 1)

            raw_frame = frame.copy()
            frame_counter += 1

            # Guided multi-sample enrollment. This — like the old one-shot
            # registration path it replaces — fully bypasses the recognition
            # / active-liveness / attendance block below via `continue`, so
            # enrollment and attendance verification remain separate state
            # flows: no attendance liveness challenge can be triggered while
            # a session is active.
            if registration_request is not None and enrollment_session is None:
                enrollment_session = EnrollmentSession(registration_request)
                enrollment_photo_frame = None
                ucapkan_pesan(PHASE_PROMPTS.get(enrollment_session.current_phase, "Mulai pendaftaran wajah"))
                registration_request = None

            if enrollment_session is not None and enrollment_cancel_requested:
                # Discard cleanly: no finalize_enrollment() call means no
                # User is ever created/updated and no partial embeddings
                # are ever serialized/saved — the session object (and its
                # in-memory embeddings list) is simply dropped.
                registration_response = {"status": "error", "code": "CANCELLED", "message": "Pendaftaran dibatalkan."}
                enrollment_session = None
                enrollment_photo_frame = None
                enrollment_cancel_requested = False
                continue

            if enrollment_session is not None:
                try:
                    enrollment_session.note_frame_seen()

                    # Detect on the SAME 0.25x-resized frame normal recognition
                    # uses (not the full 1280x720 raw frame) — full-res CNN
                    # detection benchmarked at ~5-10x the cost of detection on
                    # the resized frame with no measured enrollment-quality
                    # benefit (see VISION_AI_V2_STEP2_1_ENROLLMENT_REPORT.md).
                    # The Laplacian sharpness/spoof check still reads the
                    # full-res raw_frame (coordinates scaled x4), matching how
                    # the recognition loop already balances this tradeoff.
                    small_frame = cv2.resize(raw_frame, (0, 0), fx=0.25, fy=0.25)
                    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                    locs = detect_faces(rgb_small_frame)

                    if len(locs) == 0:
                        enrollment_session.note_rejection("face_not_found")
                    elif len(locs) > 1:
                        enrollment_session.note_rejection("multiple_faces")
                    else:
                        box = locs[0]
                        top, right, bottom, left = box
                        orig_top, orig_right, orig_bottom, orig_left = top*4, right*4, bottom*4, left*4
                        try: landmarks_list = face_recognition.face_landmarks(rgb_small_frame, locs)
                        except: landmarks_list = []
                        landmarks = landmarks_list[0] if landmarks_list else {}
                        has_eyes = 'left_eye' in landmarks and 'right_eye' in landmarks
                        lap_var = _face_laplacian_variance(raw_frame, orig_top, orig_right, orig_bottom, orig_left)
                        spoof_thresh = float(app_settings.get('spoof_threshold', 50.0))
                        quality_ok, _reason = evaluate_frame_quality(
                            num_faces=len(locs), face_width_px=(right - left),
                            frame_width_px=rgb_small_frame.shape[1], laplacian_var=lap_var,
                            spoof_threshold=spoof_thresh, has_eye_landmarks=has_eyes,
                        )

                        if not quality_ok:
                            enrollment_session.note_rejection("quality_rejected")
                        else:
                            pose = detect_head_pose(landmarks)
                            # Detection + landmarks + quality gate + target-pose
                            # validation ALL happen before this point. Only a
                            # frame that would actually be accepted (right
                            # phase, not in cooldown, session still open) pays
                            # for the expensive 128-d embedding below — this is
                            # the fix for the ~55 wasted encode calls measured
                            # in the real 12s live session (see the report).
                            if enrollment_session.would_accept(pose):
                                embedding = align_and_encode_face(rgb_small_frame, landmarks, face_location=box)
                                if embedding is None: embedding = face_recognition.face_encodings(rgb_small_frame, [box])[0]
                                if embedding is None:
                                    enrollment_session.note_rejection("encoding_failed")
                                else:
                                    prev_phase = enrollment_session.current_phase
                                    if enrollment_session.offer_frame(embedding, pose, quality_ok=True):
                                        enrollment_photo_frame = raw_frame
                                        if enrollment_session.current_phase != prev_phase and not enrollment_session.is_complete():
                                            ucapkan_pesan(PHASE_PROMPTS.get(enrollment_session.current_phase, ""))
                            elif pose != enrollment_session.current_phase:
                                enrollment_session.note_rejection("wrong_pose")
                            else:
                                enrollment_session.note_rejection("throttled")

                    if enrollment_session.should_stop():
                        registration_response = finalize_enrollment(
                            enrollment_session,
                            enrollment_photo_frame if enrollment_photo_frame is not None else raw_frame,
                        )
                        if registration_response.get("status") == "success":
                            ucapkan_pesan(f"Pendaftaran {enrollment_session.name} selesai.")
                        else:
                            ucapkan_pesan("Pendaftaran belum lengkap, silakan coba lagi.")
                        enrollment_session = None
                        enrollment_photo_frame = None
                except Exception as e:
                    registration_response = {"status": "error", "message": str(e)}
                    enrollment_session = None
                    enrollment_photo_frame = None
                continue

            tgl_sekarang = datetime.now().date()
            if tgl_sekarang > tanggal_terakhir_absen:
                wajah_sudah_absen.clear()
                tanggal_terakhir_absen = tgl_sekarang

            if frame_counter % 2 == 0:
                pipeline_t0 = time.perf_counter() # Awal siklus pipeline (untuk benchmark)
                start_time = time.time() # Mulai Pencatatan Waktu Inferensi

                _t = time.perf_counter()
                small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                _bench.record('resize_preprocess', (time.perf_counter() - _t) * 1000.0)

                _t = time.perf_counter()
                face_locations = detect_faces(rgb_small_frame)
                _bench.record('face_detection', (time.perf_counter() - _t) * 1000.0)

                _t = time.perf_counter()
                if len(face_locations) > 0:
                    try: face_landmarks_list = face_recognition.face_landmarks(rgb_small_frame, face_locations)
                    except: face_landmarks_list = [{}] * len(face_locations)
                else: face_landmarks_list = []
                _bench.record('landmark_extraction', (time.perf_counter() - _t) * 1000.0)

                inference_time_ms = round((time.time() - start_time) * 1000) # Kalkulasi Waktu Inferensi Akhir

                cached_face_locations, cached_colors, cached_display_texts, cached_metrics = face_locations, [], [], []

                for (top, right, bottom, left), face_landmarks in zip(face_locations, face_landmarks_list):
                    name, color, display_text = "Unknown", (0, 0, 255), "Wajah Tidak Dikenali"
                    metric_text = f"Memproses AI: {inference_time_ms} ms" # Status Default
                    match_score = 0.0

                    orig_top, orig_right, orig_bottom, orig_left = top*4, right*4, bottom*4, left*4
                    _t = time.perf_counter()
                    spoof_detected = is_spoof_texture(raw_frame, orig_top, orig_right, orig_bottom, orig_left)
                    _bench.record('passive_spoof', (time.perf_counter() - _t) * 1000.0)
                    if spoof_detected:
                        color, display_text = (0, 0, 255), "SPOOF TERDETEKSI (Tekstur!)"
                        if name in active_challenges: del active_challenges[name]
                    else:
                        _t = time.perf_counter()
                        face_encoding = align_and_encode_face(rgb_small_frame, face_landmarks, face_location=(top, right, bottom, left))
                        if face_encoding is None: face_encoding = face_recognition.face_encodings(rgb_small_frame, [(top, right, bottom, left)])[0]
                        _bench.record('alignment_encoding', (time.perf_counter() - _t) * 1000.0)

                        _t = time.perf_counter()
                        ear, mar, pose = 1.0, 0.0, "TENGAH"
                        if 'left_eye' in face_landmarks and 'right_eye' in face_landmarks:
                            ear = (eye_aspect_ratio(face_landmarks['left_eye']) + eye_aspect_ratio(face_landmarks['right_eye'])) / 2.0
                        if 'top_lip' in face_landmarks and 'bottom_lip' in face_landmarks:
                            mar = mouth_aspect_ratio(face_landmarks['top_lip'], face_landmarks['bottom_lip'])
                        pose = detect_head_pose(face_landmarks)
                        _bench.record('liveness_processing', (time.perf_counter() - _t) * 1000.0)

                        if known_face_encodings:
                            # identify_best_match compares against every
                            # reference embedding an identity has (a legacy
                            # user has 1, a V2-enrolled user has up to 9) and
                            # takes the MINIMUM distance per identity — the
                            # reference closest to the current pose, not an
                            # average across poses. O(identities x refs)
                            # distance computations; negligible at today's
                            # scale (see VISION_AI_V2_BASELINE_REPORT.md).
                            _t = time.perf_counter()
                            matched_name, dist = identify_best_match(known_face_names, known_face_encodings, face_encoding)
                            _bench.record('distance_matching', (time.perf_counter() - _t) * 1000.0)
                            if matched_name is not None:
                                # ACCEPT/REJECT today (REJECT_THRESHOLD unset by
                                # default -> classify_match is exactly the old
                                # binary FACE_MATCH_TOLERANCE check). UNCERTAIN
                                # only becomes reachable once real calibration
                                # data justifies setting VISION_AI_REJECT_THRESHOLD
                                # — see calibration.py.
                                decision_state = classify_match(dist, FACE_MATCH_TOLERANCE, REJECT_THRESHOLD)

                                # Dev-only, opt-in (VISION_AI_DISTANCE_LOG=1): logs only a
                                # sample id, identity labels, and this numeric distance —
                                # never an image or embedding. See benchmark.py.
                                _distance_logger.log(
                                    "unknown" if decision_state == "REJECT" else matched_name,
                                    float(dist),
                                    decision_state.lower(),
                                )

                                if decision_state == "UNCERTAIN":
                                    color, display_text = (0, 165, 255), "Perlu Verifikasi Ulang"

                                if decision_state == "ACCEPT":
                                    name = matched_name
                                    # `match_score` is a similarity indicator derived
                                    # from face distance, NOT a calibrated probability
                                    # or a measured accuracy figure — see the
                                    # module-level note near FACE_MATCH_TOLERANCE. The
                                    # live overlay deliberately does not show it as a
                                    # hero percentage (see VISION_AI_V2_STEP2_REPORT.md);
                                    # the raw distance is only surfaced in benchmark/debug
                                    # mode (VISION_AI_BENCHMARK_MODE=1).
                                    match_score = round((1.0 - dist) * 100, 1)
                                    metric_text = f"Inferensi: {inference_time_ms} ms"
                                    if _bench.enabled: metric_text += f" | jarak: {dist:.3f}"

                                    # Akumulasi Data untuk Dashboard Statistik
                                    total_scans += 1
                                    total_match_score += match_score
                                    total_inference_time += inference_time_ms

                                    if name in wajah_sudah_absen:
                                        color, display_text = (255, 255, 0), f"{name} (Selesai)"
                                        if name in active_challenges: del active_challenges[name]
                                    else:
                                        if name not in active_challenges:
                                            active_challenges[name] = {"sequence": random.sample(available_actions, 3), "current_step": 0, "sukses_frames": 0, "tutup_sebelumnya": False, "cooldown": 0 }
                                        
                                        ch = active_challenges[name]
                                        step = ch["current_step"]
                                        
                                        if ch["cooldown"] > 0:
                                            ch["cooldown"] -= 1
                                            color, display_text = (0, 255, 0), f"{name} | Lanjut..."
                                        else:
                                            tantangan = ch["sequence"][step]
                                            color, display_text = (0, 255, 255), f"{name} | {step + 1}/3: {tantangan}!"
                                            passed = False
                                            
                                            ear_thresh = float(app_settings.get('ear_threshold', 0.20))
                                            mar_thresh = float(app_settings.get('mar_threshold', 0.45))

                                            if tantangan == "KEDIPKAN MATA":
                                                if ear < ear_thresh: ch["sukses_frames"] += 1; ch["tutup_sebelumnya"] = ch["sukses_frames"] >= 2
                                                elif ch["tutup_sebelumnya"] and ear > ear_thresh + 0.02: passed = True; ch["sukses_frames"] = 0
                                            elif tantangan == "BUKA MULUT" and mar > mar_thresh:
                                                ch["sukses_frames"] += 1; passed = ch["sukses_frames"] >= 3
                                            elif tantangan == "TOLEH KANAN" and pose == "KANAN":
                                                ch["sukses_frames"] += 1; passed = ch["sukses_frames"] >= 2
                                            elif tantangan == "TOLEH KIRI" and pose == "KIRI":
                                                ch["sukses_frames"] += 1; passed = ch["sukses_frames"] >= 2

                                            if passed:
                                                ch["current_step"] += 1
                                                ch["sukses_frames"], ch["tutup_sebelumnya"], ch["cooldown"] = 0, False, 10
                                                ucapkan_pesan("Bagus")
                                                
                                                if ch["current_step"] >= len(ch["sequence"]):
                                                    color, display_text = (0, 255, 0), f"{name} Diverifikasi"
                                                    jam_masuk, status = catat_kehadiran_db(name)
                                                    if jam_masuk: 
                                                        wajah_sudah_absen[name] = jam_masuk
                                                        ucapkan_pesan(f"Presensi {name}, direkam.")
                                                        with frame_lock:
                                                            latest_scan_event = {"nama": name, "waktu": jam_masuk, "status": status, "timestamp": time.time()}
                                                    del active_challenges[name]
                    
                    cached_colors.append(color)
                    cached_display_texts.append(display_text)
                    cached_metrics.append(metric_text)

                _bench.finish_cycle((time.perf_counter() - pipeline_t0) * 1000.0)

            for (top, right, bottom, left), color, display_text, metric in zip(cached_face_locations, cached_colors, cached_display_texts, cached_metrics):
                top *= 4; right *= 4; bottom *= 4; left *= 4
                cv2.rectangle(frame, (left, top), (right, bottom), color, 4)
                cv2.rectangle(frame, (left, bottom), (right, bottom + 75), color, cv2.FILLED)
                cv2.putText(frame, display_text, (left + 10, bottom + 30), cv2.FONT_HERSHEY_DUPLEX, 0.85, (0, 0, 0) if color == (0, 255, 255) else (255, 255, 255), 2)
                cv2.putText(frame, metric, (left + 10, bottom + 60), cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 0, 0) if color == (0, 255, 255) else (220, 220, 220), 1)

            with frame_lock: output_frame = frame.copy()
        except: time.sleep(0.1)

if BACKGROUND_THREADS_ENABLED:
    t = threading.Thread(target=camera_worker, daemon=True)
    t.start()

def generate_web_stream():
    global output_frame
    while True:
        frame_copy = None
        with frame_lock:
            if output_frame is not None: frame_copy = output_frame.copy()
            
        if frame_copy is None: 
            # Jika tidak ada kamera, buat gambar hitam berisi teks informasi
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(blank, "MODE CLOUD SERVER", (150, 220), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(blank, "(Kamera hanya aktif di perangkat lokal)", (80, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
            ret, buffer = cv2.imencode('.jpg', blank)
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(1) # Refresh lambat agar server cloud tidak berat
            continue
            
        ret, buffer = cv2.imencode('.jpg', frame_copy, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ret: continue
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.03)

@app.route('/')
def index(): return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        admin = Admin.query.filter_by(username=request.form.get('username')).first()
        if admin and check_password_hash(admin.password, request.form.get('password')):
            session['logged_in'] = True
            session['username'] = admin.username
            session['role'] = admin.role
            return jsonify({"status": "success"})
        return jsonify({"status": "error", "message": "Kredensial salah!"})
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear(); return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    logs = Attendance.query.order_by(Attendance.id.desc()).all()
    users = User.query.order_by(User.id.desc()).all()
    tgl_hari_ini = datetime.now().strftime("%Y-%m-%d")
    hadir = Attendance.query.filter_by(tanggal=tgl_hari_ini).count()
    tepat = Attendance.query.filter_by(tanggal=tgl_hari_ini, status='Tepat Waktu').count()
    telat = Attendance.query.filter_by(tanggal=tgl_hari_ini, status='Terlambat').count()
    data_render = [(l.id, l.nama, l.tanggal, l.waktu, l.status) for l in logs]
    
    employee_status = []
    for u in users:
        if u.nama in wajah_sudah_absen: employee_status.append({"nama": u.nama, "status": "Hadir", "waktu": wajah_sudah_absen[u.nama]})
        else: employee_status.append({"nama": u.nama, "status": "Belum Hadir", "waktu": "-"})
        
    users_render = [(u.nama, u.waktu_daftar) for u in users]
    
    # Skor kemiripan rata-rata (BUKAN akurasi model / probabilitas terkalibrasi
    # — lihat catatan pada FACE_MATCH_TOLERANCE di atas dan VISION_AI_V2_BASELINE_REPORT.md).
    avg_match_score = f"{(total_match_score / total_scans):.1f}%" if total_scans > 0 else "0.0%"
    avg_time = f"{(total_inference_time / total_scans):.0f} ms" if total_scans > 0 else "0 ms"

    return render_template('dashboard.html', data=data_render, users=users_render, hadir=hadir, tepat=tepat, telat=telat, employees=employee_status, settings=app_settings, avg_match_score=avg_match_score, avg_time=avg_time)

@app.route('/api/chart_data')
@login_required
def chart_data():
    dates = [(datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(6, -1, -1)]
    hadir_per_day = [Attendance.query.filter_by(tanggal=d).count() for d in dates]
    tgl_hari_ini = datetime.now().strftime("%Y-%m-%d")
    tepat = Attendance.query.filter_by(tanggal=tgl_hari_ini, status='Tepat Waktu').count()
    telat = Attendance.query.filter_by(tanggal=tgl_hari_ini, status='Terlambat').count()
    total_users = User.query.count()
    belum_hadir = total_users - (tepat + telat)
    if belum_hadir < 0: belum_hadir = 0

    return jsonify({
        "bar_labels": dates,
        "bar_data": hadir_per_day,
        "pie_data": [tepat, telat, belum_hadir]
    })

@app.route('/update_settings', methods=['POST'])
@superadmin_required
def update_settings():
    try:
        keys = ['batas_waktu', 'ear_threshold', 'mar_threshold', 'spoof_threshold']
        for k in keys:
            val = request.form.get(k)
            if val:
                setting = Setting.query.filter_by(key=k).first()
                if setting: setting.value = val
        db.session.commit()
        load_settings() 
        return jsonify({"status": "success", "message": "Pengaturan berhasil diperbarui!"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route('/export_csv')
@login_required
def export_csv():
    logs = Attendance.query.order_by(Attendance.id.desc()).all()
    si = StringIO()
    cw = csv.writer(si)
    cw.writerow(['ID', 'Nama Entitas', 'Tanggal', 'Jam Masuk', 'Status Kehadiran'])
    for l in logs: cw.writerow([l.id, l.nama, l.tanggal, l.waktu, l.status])
    output = make_response(si.getvalue())
    output.headers["Content-Disposition"] = f"attachment; filename=Laporan_Kehadiran_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    output.headers["Content-type"] = "text/csv"
    return output

@app.route('/scanner')
def scanner(): return render_template('scanner.html')
@app.route('/video_feed')
def video_feed(): return Response(generate_web_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stream_attendance')
def stream_attendance():
    def event_stream():
        last_sent_time = 0
        while True:
            with frame_lock: current_event = latest_scan_event.copy() if latest_scan_event else None
            if current_event and current_event.get("timestamp", 0) > last_sent_time:
                last_sent_time = current_event["timestamp"]
                yield f"data: {json.dumps(current_event)}\n\n"
            time.sleep(0.5)
    return Response(event_stream(), mimetype="text/event-stream")

@app.route('/dataset/<path:filename>')
def serve_dataset(filename): return send_from_directory(DATASET_DIR, filename)

@app.route('/current_frame')
@login_required
def current_frame():
    global output_frame
    frame_copy = None
    with frame_lock:
        if output_frame is not None: frame_copy = output_frame.copy()
    if frame_copy is None: return "", 204
    ret, buffer = cv2.imencode('.jpg', frame_copy)
    if not ret: return "", 204
    return Response(buffer.tobytes(), mimetype='image/jpeg')

@app.route('/register_face', methods=['POST'])
@superadmin_required
def register_face():
    global registration_request, registration_response
    name = request.form.get('name')
    if not name: return jsonify({"status": "error", "message": "Nama tidak boleh kosong!"})
    if User.query.filter_by(nama=name).first(): return jsonify({"status": "error", "message": f"Wajah atas nama '{name}' sudah ada!"})
    if enrollment_session is not None or registration_request is not None:
        return jsonify({"status": "error", "message": "Sesi pendaftaran lain sedang berlangsung."})

    # Non-blocking: this only triggers camera_worker to start a guided
    # multi-sample EnrollmentSession (see enrollment.py). Progress and the
    # final result are read via GET /enrollment_status polling, not this
    # request — a ~12s guided capture is a poor fit for one long-held HTTP
    # request (proxies/browsers can time those out, and it makes a live
    # progress UI impossible on a single-threaded response). This route
    # itself does not touch the camera or any recognition/enrollment logic.
    registration_response = None
    registration_request = name
    return jsonify({"status": "started"})

@app.route('/enrollment_status')
@superadmin_required
def enrollment_status_route():
    return jsonify(get_enrollment_status())

@app.route('/cancel_enrollment', methods=['POST'])
@superadmin_required
def cancel_enrollment_route():
    global registration_request, enrollment_cancel_requested
    registration_request = None  # in case camera_worker hasn't picked it up yet
    if enrollment_session is not None:
        enrollment_cancel_requested = True
    return jsonify({"status": "success", "message": "Pembatalan diproses."})

@app.route('/delete_face', methods=['POST'])
@superadmin_required 
def delete_face():
    global known_face_encodings, known_face_names
    name = request.form.get('name')
    safe_filename = secure_filename(name or "")
    filepath = os.path.join(DATASET_DIR, f"{safe_filename}.jpg") if safe_filename else None
    if filepath and os.path.exists(filepath): os.remove(filepath)
    user = User.query.filter_by(nama=name).first()
    if user:
        db.session.delete(user)
        db.session.commit()
    if name in known_face_names:
        idx = known_face_names.index(name)
        known_face_names.pop(idx)
        known_face_encodings.pop(idx)
    return jsonify({"status": "success", "message": f"Data '{name}' berhasil dihapus!"})

if __name__ == '__main__':
    # threaded=True: the live camera preview (/current_frame) and the
    # enrollment-status polling (/enrollment_status) both need to be
    # served WHILE an enrollment session is active elsewhere in the app —
    # the dev server's default single-threaded mode would otherwise queue
    # those requests behind whatever request is in flight. Does not affect
    # the gunicorn production path (gunicorn imports `app` directly and
    # never reaches this block; it has its own worker/thread model).
    app.run(debug=False, port=5000, threaded=True)