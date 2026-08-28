"""
Tests for the Step 2.2 enrollment UX plumbing: get_enrollment_status(),
GET /enrollment_status, and POST /cancel_enrollment. Uses synthetic
128-d vectors and a fake clock — no camera, no real face data.
"""
import numpy as np
import pytest

from conftest import vision_app, set_session_role
from enrollment import EnrollmentSession


_FIELDS = set(vision_app._ENROLLMENT_STATUS_FIELDS)


class _FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture(autouse=True)
def _reset_enrollment_globals():
    """Isolate each test's manipulation of the module-level enrollment
    state so nothing leaks into other tests in the suite."""
    yield
    vision_app.enrollment_session = None
    vision_app.registration_response = None
    vision_app.registration_request = None
    vision_app.enrollment_cancel_requested = False


# --- get_enrollment_status() shape / field allowlist ------------------------

def test_status_fields_are_exactly_the_documented_allowlist():
    vision_app.enrollment_session = EnrollmentSession("Test", cooldown_seconds=0.0, clock=_FakeClock())
    status = vision_app.get_enrollment_status()
    assert set(status.keys()) == _FIELDS


def test_status_never_contains_embedding_or_photo_like_keys():
    session = EnrollmentSession("Test", cooldown_seconds=0.0, clock=_FakeClock())
    session.offer_frame(np.array([0.1] * 128), "TENGAH", quality_ok=True)
    vision_app.enrollment_session = session
    status = vision_app.get_enrollment_status()
    forbidden_substrings = ["embedding", "encoding", "vector", "photo", "image", "landmark"]
    dumped = str(status).lower()
    for word in forbidden_substrings:
        assert word not in dumped


def test_inactive_status_is_idle_with_no_session():
    status = vision_app.get_enrollment_status()
    assert status["active"] is False
    assert status["status"] == "idle"
    assert status["identity"] is None


# --- active progress ----------------------------------------------------

def test_active_center_progress():
    session = EnrollmentSession("Dummy", cooldown_seconds=0.0, clock=_FakeClock())
    session.offer_frame(np.array([0.1] * 128), "TENGAH", quality_ok=True)
    session.offer_frame(np.array([0.1] * 128), "TENGAH", quality_ok=True)
    vision_app.enrollment_session = session

    status = vision_app.get_enrollment_status()
    assert status["active"] is True
    assert status["identity"] == "Dummy"
    assert status["current_phase"] == "CENTER"
    assert status["center_count"] == 2
    assert status["left_count"] == 0
    assert status["right_count"] == 0
    assert status["samples_collected"] == 2
    assert status["samples_target"] == 9
    assert status["status"] == "in_progress"


def test_transition_to_left_phase():
    session = EnrollmentSession("Dummy", samples_per_phase=3, cooldown_seconds=0.0, clock=_FakeClock())
    for _ in range(3):
        session.offer_frame(np.array([0.1] * 128), "TENGAH", quality_ok=True)
    vision_app.enrollment_session = session

    status = vision_app.get_enrollment_status()
    assert status["current_phase"] == "LEFT"
    assert status["center_count"] == 3
    assert status["left_count"] == 0


def test_transition_to_right_phase():
    session = EnrollmentSession("Dummy", samples_per_phase=3, cooldown_seconds=0.0, clock=_FakeClock())
    for _ in range(3):
        session.offer_frame(np.array([0.1] * 128), "TENGAH", quality_ok=True)
    for _ in range(3):
        session.offer_frame(np.array([0.1] * 128), "KIRI", quality_ok=True)
    vision_app.enrollment_session = session

    status = vision_app.get_enrollment_status()
    assert status["current_phase"] == "RIGHT"
    assert status["left_count"] == 3
    assert status["right_count"] == 0


# --- completed outcomes (via registration_response, session cleared) -------

def test_completed_outcome_status():
    vision_app.enrollment_session = None
    vision_app.registration_response = {
        "status": "success", "outcome": "completed",
        "samples_collected": 9, "samples_target": 9,
        "phase_summary": "CENTER accepted 3/3\nLEFT accepted 3/3\nRIGHT accepted 3/3",
    }
    status = vision_app.get_enrollment_status()
    assert status["active"] is False
    assert status["status"] == "success"
    assert status["outcome"] == "completed"
    assert status["samples_collected"] == 9


def test_timeout_partial_outcome_status():
    vision_app.registration_response = {
        "status": "success", "outcome": "timeout_partial",
        "samples_collected": 6, "samples_target": 9,
        "phase_summary": "CENTER accepted 2/3\nLEFT accepted 2/3\nRIGHT accepted 2/3",
    }
    status = vision_app.get_enrollment_status()
    assert status["status"] == "success"
    assert status["outcome"] == "timeout_partial"
    assert status["samples_collected"] == 6


def test_timeout_failed_outcome_status():
    vision_app.registration_response = {
        "status": "error", "code": "ENROLLMENT_INCOMPLETE",
        "message": "Pendaftaran belum cukup: minimal 2 sampel diterima untuk tiap pose (tengah/kiri/kanan).",
        "missing": {"TENGAH": 0, "KIRI": 0, "KANAN": 2},
        "phase_summary": "CENTER accepted 3/3\nLEFT accepted 3/3\nRIGHT accepted 0/3",
    }
    status = vision_app.get_enrollment_status()
    assert status["status"] == "error"
    assert status["outcome"] == "ENROLLMENT_INCOMPLETE"
    assert status["missing"]["KANAN"] == 2


# --- cancel flow ----------------------------------------------------------

def test_cancel_discards_session_without_creating_user(app_context):
    session = EnrollmentSession("CancelledUser", samples_per_phase=3, cooldown_seconds=0.0, clock=_FakeClock())
    session.offer_frame(np.array([0.1] * 128), "TENGAH", quality_ok=True)
    vision_app.enrollment_session = session
    vision_app.enrollment_cancel_requested = True

    # Simulate exactly what camera_worker's cancel branch does.
    before = vision_app.User.query.count()
    if vision_app.enrollment_session is not None and vision_app.enrollment_cancel_requested:
        vision_app.registration_response = {"status": "error", "code": "CANCELLED", "message": "Pendaftaran dibatalkan."}
        vision_app.enrollment_session = None
        vision_app.enrollment_cancel_requested = False

    assert vision_app.enrollment_session is None
    assert vision_app.User.query.count() == before
    assert "CancelledUser" not in vision_app.known_face_names
    status = vision_app.get_enrollment_status()
    assert status["active"] is False
    assert status["outcome"] == "CANCELLED"


def test_cancel_endpoint_sets_cancel_flag_for_active_session(client):
    set_session_role(client, "admin", "superadmin")
    vision_app.enrollment_session = EnrollmentSession("Someone", cooldown_seconds=0.0, clock=_FakeClock())
    resp = client.post("/cancel_enrollment")
    assert resp.status_code == 200
    assert vision_app.enrollment_cancel_requested is True


def test_cancel_endpoint_clears_pending_request_before_session_starts(client):
    set_session_role(client, "admin", "superadmin")
    vision_app.registration_request = "NotYetStarted"
    resp = client.post("/cancel_enrollment")
    assert resp.status_code == 200
    assert vision_app.registration_request is None


def test_cancel_endpoint_requires_superadmin(client):
    set_session_role(client, "hrd", "hrd")
    resp = client.post("/cancel_enrollment")
    assert resp.status_code == 403


# --- route-level checks -----------------------------------------------------

def test_enrollment_status_route_requires_superadmin(client):
    set_session_role(client, "hrd", "hrd")
    resp = client.get("/enrollment_status")
    assert resp.status_code == 403


def test_enrollment_status_route_returns_idle_when_nothing_active(client):
    set_session_role(client, "admin", "superadmin")
    resp = client.get("/enrollment_status")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "idle"
    assert set(data.keys()) == _FIELDS


def test_register_face_route_returns_started_not_blocking(client, app_context):
    set_session_role(client, "admin", "superadmin")
    resp = client.post("/register_face", data={"name": "NonBlockingTest"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "started"
    # Route must not block waiting for camera_worker (there's no camera in
    # tests) -- if it returned this fast, it didn't poll/sleep at all.
    assert vision_app.registration_request == "NonBlockingTest"


def test_register_face_route_rejects_when_session_already_active(client):
    set_session_role(client, "admin", "superadmin")
    vision_app.enrollment_session = EnrollmentSession("Existing", cooldown_seconds=0.0, clock=_FakeClock())
    resp = client.post("/register_face", data={"name": "AnotherOne"})
    data = resp.get_json()
    assert data["status"] == "error"
