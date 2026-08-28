"""
App-level integration tests for app.finalize_enrollment() — the decision
of whether a finished EnrollmentSession actually gets persisted as a User
row. Directly exercises the "no save below minimum" rule from Step 2.1 §4
without needing a camera (finalize_enrollment takes an EnrollmentSession
built with synthetic embeddings + a fake clock, not real camera frames).
"""
import numpy as np

from conftest import vision_app
from enrollment import EnrollmentSession, POSE_PHASES


class _FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def _fully_enrolled_session(name="FullUser"):
    session = EnrollmentSession(name, samples_per_phase=3, cooldown_seconds=0.0, clock=_FakeClock())
    for phase in POSE_PHASES:
        for _ in range(3):
            session.offer_frame(np.array([0.1] * 128), phase, quality_ok=True)
    return session


def _fallback_enrolled_session(name="FallbackUser"):
    clock = _FakeClock()
    session = EnrollmentSession(
        name, samples_per_phase=3, min_samples_per_phase=2,
        timeout_seconds=12.0, phase_timeout_seconds=4.0, cooldown_seconds=0.0, clock=clock,
    )
    for phase in POSE_PHASES:
        for _ in range(2):
            session.offer_frame(np.array([0.1] * 128), phase, quality_ok=True)
        clock.advance(4.1)
        session.note_frame_seen()
    return session


def test_full_3_3_3_session_is_saved(app_context):
    session = _fully_enrolled_session()
    before = vision_app.User.query.count()
    result = finalize_and_check(session)
    assert result["status"] == "success"
    assert result["outcome"] == "completed"
    assert vision_app.User.query.count() == before + 1
    assert "FullUser" in vision_app.known_face_names


def test_fallback_2_2_2_session_is_saved(app_context):
    session = _fallback_enrolled_session()
    before = vision_app.User.query.count()
    result = finalize_and_check(session)
    assert result["status"] == "success"
    assert result["outcome"] == "timeout_partial"
    assert result["samples_collected"] == 6
    assert vision_app.User.query.count() == before + 1


def test_no_save_with_only_one_sample(app_context):
    clock = _FakeClock()
    session = EnrollmentSession(
        "OneSampleUser", samples_per_phase=3, min_samples_per_phase=2,
        timeout_seconds=5.0, cooldown_seconds=0.0, clock=clock,
    )
    session.offer_frame(np.array([0.1] * 128), "TENGAH", quality_ok=True)
    clock.advance(6.0)  # force timeout
    assert session.should_stop()

    before = vision_app.User.query.count()
    result = finalize_and_check(session)
    assert result["status"] == "error"
    assert result["code"] == "ENROLLMENT_INCOMPLETE"
    assert vision_app.User.query.count() == before  # nothing created
    assert "OneSampleUser" not in vision_app.known_face_names


def test_no_save_when_one_pose_entirely_missing(app_context):
    clock = _FakeClock()
    session = EnrollmentSession(
        "MissingPoseUser", samples_per_phase=3, min_samples_per_phase=2,
        timeout_seconds=5.0, cooldown_seconds=0.0, clock=clock,
    )
    for _ in range(3):
        session.offer_frame(np.array([0.1] * 128), "TENGAH", quality_ok=True)
    for _ in range(3):
        session.offer_frame(np.array([0.1] * 128), "KIRI", quality_ok=True)
    # KANAN (right) never offered
    clock.advance(6.0)
    assert session.should_stop()

    before = vision_app.User.query.count()
    result = finalize_and_check(session)
    assert result["status"] == "error"
    assert result["code"] == "ENROLLMENT_INCOMPLETE"
    assert result["missing"]["KANAN"] == 2
    assert vision_app.User.query.count() == before


def test_saved_user_matches_legacy_user_correctly_afterward(app_context):
    """Backward compatibility: a legacy-format user saved before this
    change and a fresh V2 multi-sample user saved via finalize_enrollment
    must both be matchable afterward."""
    import json
    from enrollment import identify_best_match

    legacy_vec = [0.0] * 128
    vision_app.db.session.add(vision_app.User(nama="LegacyExisting", encoding=json.dumps(legacy_vec)))
    vision_app.db.session.commit()
    vision_app.load_registered_faces()

    session = _fully_enrolled_session(name="NewV2User")
    result = finalize_and_check(session)
    assert result["status"] == "success"

    assert "LegacyExisting" in vision_app.known_face_names
    assert "NewV2User" in vision_app.known_face_names

    name, dist = identify_best_match(
        vision_app.known_face_names, vision_app.known_face_encodings, np.array([0.0] * 128)
    )
    assert name == "LegacyExisting"


def finalize_and_check(session):
    return vision_app.finalize_enrollment(session, photo_frame=None)
