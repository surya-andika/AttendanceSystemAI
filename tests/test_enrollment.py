"""
Unit tests for enrollment.py — pure Python/numpy, no camera/CV deps.
"""
import numpy as np
import pytest

from enrollment import (
    parse_stored_embeddings,
    serialize_embeddings,
    face_distance,
    best_match_distance,
    identify_best_match,
    evaluate_frame_quality,
    EnrollmentSession,
    POSE_PHASES,
    OUTCOME_COMPLETED,
    OUTCOME_TIMEOUT_PARTIAL,
    OUTCOME_TIMEOUT_FAILED,
)


# --- storage compatibility ---------------------------------------------

def test_parses_legacy_flat_embedding():
    legacy_json = "[0.1, 0.2, 0.3]"
    result = parse_stored_embeddings(legacy_json)
    assert len(result) == 1
    assert np.allclose(result[0], [0.1, 0.2, 0.3])


def test_parses_v2_nested_embeddings():
    v2_json = "[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]"
    result = parse_stored_embeddings(v2_json)
    assert len(result) == 3
    assert np.allclose(result[1], [0.3, 0.4])


def test_parses_empty_list():
    assert parse_stored_embeddings("[]") == []


def test_serialize_then_parse_roundtrip_multi():
    embeddings = [np.array([0.1, 0.2]), np.array([0.3, 0.4]), np.array([0.5, 0.6])]
    serialized = serialize_embeddings(embeddings)
    parsed = parse_stored_embeddings(serialized)
    assert len(parsed) == 3
    for original, restored in zip(embeddings, parsed):
        assert np.allclose(original, restored)


def test_serialize_single_embedding_still_uses_nested_form():
    serialized = serialize_embeddings([np.array([0.1, 0.2, 0.3])])
    # nested form: outer list of one vector, not a bare flat vector
    assert serialized == "[[0.1, 0.2, 0.3]]"
    # and it must still parse back correctly
    parsed = parse_stored_embeddings(serialized)
    assert len(parsed) == 1
    assert np.allclose(parsed[0], [0.1, 0.2, 0.3])


# --- multi-reference distance matching ----------------------------------

def test_face_distance_empty_returns_empty_array():
    result = face_distance([], np.array([0.1, 0.2]))
    assert len(result) == 0


def test_best_match_distance_picks_minimum():
    embeddings = [np.array([0.0, 0.0]), np.array([1.0, 0.0]), np.array([0.1, 0.0])]
    query = np.array([0.0, 0.0])
    dist = best_match_distance(embeddings, query)
    assert dist == pytest.approx(0.0, abs=1e-9)


def test_best_match_distance_none_for_no_embeddings():
    assert best_match_distance([], np.array([0.0, 0.0])) is None


def test_identify_best_match_across_identities():
    names = ["Alice", "Bob"]
    embeddings_by_identity = [
        [np.array([0.0, 0.0]), np.array([0.5, 0.5])],  # Alice: closest ref at distance 0 to query
        [np.array([2.0, 2.0])],                         # Bob: far away
    ]
    query = np.array([0.0, 0.0])
    name, dist = identify_best_match(names, embeddings_by_identity, query)
    assert name == "Alice"
    assert dist == pytest.approx(0.0, abs=1e-9)


def test_identify_best_match_no_known_identities():
    name, dist = identify_best_match([], [], np.array([0.0, 0.0]))
    assert name is None and dist is None


def test_multi_reference_uses_min_not_average():
    # One identity with a very close reference and a very far one.
    # min-distance matching should still pick it up as a strong match;
    # averaging would blur it into a mediocre distance instead.
    names = ["Alice"]
    embeddings_by_identity = [[np.array([0.0, 0.0]), np.array([10.0, 10.0])]]
    query = np.array([0.01, 0.0])
    name, dist = identify_best_match(names, embeddings_by_identity, query)
    assert name == "Alice"
    assert dist < 1.0  # close to the near reference, not dragged toward the far one


# --- frame quality gate --------------------------------------------------

def test_quality_gate_accepts_good_frame():
    ok, reason = evaluate_frame_quality(
        num_faces=1, face_width_px=100, frame_width_px=320,
        laplacian_var=80.0, spoof_threshold=50.0, has_eye_landmarks=True,
    )
    assert ok is True


def test_quality_gate_rejects_multiple_faces():
    ok, reason = evaluate_frame_quality(
        num_faces=2, face_width_px=100, frame_width_px=320,
        laplacian_var=80.0, spoof_threshold=50.0, has_eye_landmarks=True,
    )
    assert ok is False
    assert "one face" in reason


def test_quality_gate_rejects_missing_landmarks():
    ok, reason = evaluate_frame_quality(
        num_faces=1, face_width_px=100, frame_width_px=320,
        laplacian_var=80.0, spoof_threshold=50.0, has_eye_landmarks=False,
    )
    assert ok is False


def test_quality_gate_rejects_small_face():
    ok, reason = evaluate_frame_quality(
        num_faces=1, face_width_px=10, frame_width_px=320,
        laplacian_var=80.0, spoof_threshold=50.0, has_eye_landmarks=True,
    )
    assert ok is False
    assert "small" in reason


def test_quality_gate_rejects_blurry_frame():
    ok, reason = evaluate_frame_quality(
        num_faces=1, face_width_px=100, frame_width_px=320,
        laplacian_var=10.0, spoof_threshold=50.0, has_eye_landmarks=True,
    )
    assert ok is False
    assert "blurry" in reason


# --- guided enrollment session -------------------------------------------

class _FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def _session(clock=None, **kwargs):
    """Session with cooldown disabled by default, so tests that aren't
    specifically about cooldown don't need to manually advance a fake
    clock between every single offer_frame() call."""
    clock = clock or _FakeClock()
    kwargs.setdefault("cooldown_seconds", 0.0)
    kwargs.setdefault("clock", clock)
    return EnrollmentSession("Test", **kwargs), clock


def test_session_starts_at_center_phase():
    session, _ = _session()
    assert session.current_phase == "TENGAH"
    assert not session.is_complete()


def test_session_advances_through_all_phases_in_order():
    session, _ = _session(samples_per_phase=3)
    phases_seen = []
    for phase in POSE_PHASES:
        for _ in range(3):
            accepted = session.offer_frame(np.array([0.1]), phase, quality_ok=True)
            assert accepted
        phases_seen.append(phase)
    assert session.is_complete()
    assert session.total_collected() == 9
    assert phases_seen == list(POSE_PHASES)
    assert session.outcome() == OUTCOME_COMPLETED


def test_session_rejects_frame_with_wrong_pose_for_current_phase():
    session, _ = _session()
    # current phase is TENGAH; offering a KIRI frame should not be accepted
    accepted = session.offer_frame(np.array([0.1]), "KIRI", quality_ok=True)
    assert not accepted
    assert session.counts["TENGAH"] == 0
    assert session.stats["TENGAH"]["wrong_pose"] == 1


def test_session_rejects_low_quality_frame_even_with_matching_pose():
    session, _ = _session()
    accepted = session.offer_frame(np.array([0.1]), "TENGAH", quality_ok=False)
    assert not accepted
    assert session.counts["TENGAH"] == 0
    assert session.stats["TENGAH"]["quality_rejected"] == 1


def test_session_does_not_overcount_a_phase():
    session, _ = _session(samples_per_phase=3)
    for _ in range(5):  # offer more than the target
        session.offer_frame(np.array([0.1]), "TENGAH", quality_ok=True)
    # phase should have advanced after 3, extra offers go to next phase (KIRI) and fail
    assert session.counts["TENGAH"] == 3
    assert session.current_phase == "KIRI"
    assert session.total_collected() == 3


def test_session_times_out():
    session, clock = _session(timeout_seconds=5.0)
    assert not session.is_timed_out()
    clock.advance(6.0)
    assert session.is_timed_out()
    assert session.should_stop()


def test_session_partial_collection_preserved_on_timeout():
    session, clock = _session(samples_per_phase=3, timeout_seconds=5.0)
    session.offer_frame(np.array([0.1]), "TENGAH", quality_ok=True)
    session.offer_frame(np.array([0.2]), "TENGAH", quality_ok=True)
    clock.advance(6.0)
    assert session.should_stop()
    assert session.total_collected() == 2  # not complete, but not discarded either


def test_session_stops_accepting_frames_after_timeout():
    session, clock = _session(timeout_seconds=5.0)
    clock.advance(6.0)
    accepted = session.offer_frame(np.array([0.1]), "TENGAH", quality_ok=True)
    assert not accepted


# --- last_rejection_reason (Step 2.2 live UI feedback) ---------------------

def test_last_rejection_reason_starts_none():
    session, _ = _session()
    assert session.last_rejection_reason is None


def test_last_rejection_reason_tracks_wrong_pose():
    session, _ = _session()
    session.offer_frame(np.array([0.1]), "KIRI", quality_ok=True)
    assert session.last_rejection_reason == "wrong_pose"


def test_last_rejection_reason_tracks_quality_rejected():
    session, _ = _session()
    session.offer_frame(np.array([0.1]), "TENGAH", quality_ok=False)
    assert session.last_rejection_reason == "quality_rejected"


def test_last_rejection_reason_cleared_on_next_accept():
    session, _ = _session()
    session.offer_frame(np.array([0.1]), "KIRI", quality_ok=True)  # rejected
    assert session.last_rejection_reason == "wrong_pose"
    session.offer_frame(np.array([0.1]), "TENGAH", quality_ok=True)  # accepted
    assert session.last_rejection_reason is None


def test_last_rejection_reason_cleared_on_phase_stall_advance():
    session, clock = _session(samples_per_phase=3, timeout_seconds=12.0, phase_timeout_seconds=4.0)
    session.offer_frame(np.array([0.1]), "KIRI", quality_ok=True)  # wrong pose while on CENTER
    assert session.last_rejection_reason == "wrong_pose"
    clock.advance(4.1)
    session.note_frame_seen()  # triggers stall-based advance to KIRI
    assert session.current_phase == "KIRI"
    assert session.last_rejection_reason is None


# --- diagnostics counters (Step 2.1 §1) -----------------------------------

def test_frames_seen_counted_per_current_phase():
    session, _ = _session()
    session.note_frame_seen()
    session.note_frame_seen()
    assert session.stats["TENGAH"]["frames_seen"] == 2
    assert session.stats["KIRI"]["frames_seen"] == 0


def test_note_rejection_records_against_current_phase():
    session, _ = _session()
    session.note_rejection("face_not_found")
    session.note_rejection("multiple_faces")
    session.note_rejection("encoding_failed")
    assert session.stats["TENGAH"]["face_not_found"] == 1
    assert session.stats["TENGAH"]["multiple_faces"] == 1
    assert session.stats["TENGAH"]["encoding_failed"] == 1


def test_note_rejection_ignores_unknown_reason_without_raising():
    session, _ = _session()
    session.note_rejection("not_a_real_reason")  # must not raise


def test_summary_text_format():
    session, _ = _session(samples_per_phase=3)
    for _ in range(3):
        session.offer_frame(np.array([0.1]), "TENGAH", quality_ok=True)
    session.offer_frame(np.array([0.1]), "KIRI", quality_ok=True)
    text = session.summary_text()
    assert "CENTER accepted 3/3" in text
    assert "LEFT accepted 1/3" in text
    assert "RIGHT accepted 0/3" in text


# --- pre-check before expensive encoding (Step 2.1 §3) ---------------------

def test_would_accept_true_for_matching_pose_no_state_change():
    session, _ = _session()
    assert session.would_accept("TENGAH") is True
    assert session.counts["TENGAH"] == 0  # would_accept must not mutate state


def test_would_accept_false_for_wrong_pose():
    session, _ = _session()
    assert session.would_accept("KIRI") is False


def test_would_accept_false_when_phase_already_complete():
    session, _ = _session(samples_per_phase=1)
    session.offer_frame(np.array([0.1]), "TENGAH", quality_ok=True)
    assert session.current_phase == "KIRI"
    assert session.would_accept("TENGAH") is False  # phase already moved on


def test_would_accept_false_when_session_timed_out():
    session, clock = _session(timeout_seconds=5.0)
    clock.advance(6.0)
    assert session.would_accept("TENGAH") is False


# --- minimum enrollment requirement (Step 2.1 §4) ---------------------------

def test_meets_minimum_with_full_3_3_3():
    session, _ = _session(samples_per_phase=3, min_samples_per_phase=2)
    for phase in POSE_PHASES:
        for _ in range(3):
            session.offer_frame(np.array([0.1]), phase, quality_ok=True)
    assert session.meets_minimum_requirement() is True
    assert session.outcome() == OUTCOME_COMPLETED


def test_meets_minimum_with_fallback_2_2_2():
    # Each phase only manages 2/3 (the ideal target), then stalls long
    # enough to trigger the per-phase time budget and yield to the next
    # phase — this is how a real "2+2+2" session actually arises: no
    # single phase ever reaches the full ideal target of 3, but the
    # per-phase stall timeout keeps the session moving instead of getting
    # stuck on the first phase forever.
    session, clock = _session(
        samples_per_phase=3, min_samples_per_phase=2,
        timeout_seconds=12.0, phase_timeout_seconds=4.0,
    )
    for phase in POSE_PHASES:
        for _ in range(2):
            session.offer_frame(np.array([0.1]), phase, quality_ok=True)
        clock.advance(4.1)  # stall this phase out so the next one gets a turn
        session.note_frame_seen()

    assert session.should_stop()
    assert session.meets_minimum_requirement() is True
    assert session.outcome() == OUTCOME_TIMEOUT_PARTIAL
    assert session.total_collected() == 6


def test_does_not_meet_minimum_with_only_one_sample():
    session, clock = _session(samples_per_phase=3, min_samples_per_phase=2, timeout_seconds=5.0)
    session.offer_frame(np.array([0.1]), "TENGAH", quality_ok=True)
    clock.advance(6.0)
    assert session.should_stop()
    assert session.meets_minimum_requirement() is False
    assert session.outcome() == OUTCOME_TIMEOUT_FAILED


def test_does_not_meet_minimum_when_one_phase_entirely_missing():
    session, clock = _session(samples_per_phase=3, min_samples_per_phase=2, timeout_seconds=5.0)
    for _ in range(3):
        session.offer_frame(np.array([0.1]), "TENGAH", quality_ok=True)
    for _ in range(3):
        session.offer_frame(np.array([0.1]), "KIRI", quality_ok=True)
    # RIGHT (KANAN) never offered at all
    clock.advance(6.0)
    assert session.should_stop()
    assert session.meets_minimum_requirement() is False
    assert session.outcome() == OUTCOME_TIMEOUT_FAILED
    missing = session.missing_counts()
    assert missing["KANAN"] == 2
    assert missing["TENGAH"] == 0
    assert missing["KIRI"] == 0


def test_missing_counts_zero_when_requirement_met():
    session, clock = _session(
        samples_per_phase=3, min_samples_per_phase=2,
        timeout_seconds=12.0, phase_timeout_seconds=4.0,
    )
    for phase in POSE_PHASES:
        for _ in range(2):
            session.offer_frame(np.array([0.1]), phase, quality_ok=True)
        clock.advance(4.1)
        session.note_frame_seen()
    missing = session.missing_counts()
    assert all(v == 0 for v in missing.values())


# --- sample cooldown / spacing (Step 2.1 §5) --------------------------------

def test_cooldown_blocks_rapid_consecutive_accepts():
    clock = _FakeClock()
    session = EnrollmentSession("Test", samples_per_phase=3, cooldown_seconds=0.3, clock=clock)
    assert session.offer_frame(np.array([0.1]), "TENGAH", quality_ok=True) is True
    # immediately offering again (no time elapsed) should be throttled
    assert session.offer_frame(np.array([0.2]), "TENGAH", quality_ok=True) is False
    assert session.counts["TENGAH"] == 1
    assert session.stats["TENGAH"]["throttled"] == 1


def test_cooldown_allows_accept_after_elapsed_time():
    clock = _FakeClock()
    session = EnrollmentSession("Test", samples_per_phase=3, cooldown_seconds=0.3, clock=clock)
    assert session.offer_frame(np.array([0.1]), "TENGAH", quality_ok=True) is True
    clock.advance(0.31)
    assert session.offer_frame(np.array([0.2]), "TENGAH", quality_ok=True) is True
    assert session.counts["TENGAH"] == 2


def test_cooldown_resets_per_phase():
    clock = _FakeClock()
    session = EnrollmentSession("Test", samples_per_phase=1, cooldown_seconds=0.3, clock=clock)
    assert session.offer_frame(np.array([0.1]), "TENGAH", quality_ok=True) is True  # advances to KIRI
    # no time elapsed, but this is a DIFFERENT phase with its own cooldown clock
    assert session.offer_frame(np.array([0.2]), "KIRI", quality_ok=True) is True


def test_would_accept_reflects_cooldown_without_mutating_state():
    clock = _FakeClock()
    session = EnrollmentSession("Test", samples_per_phase=3, cooldown_seconds=0.3, clock=clock)
    session.offer_frame(np.array([0.1]), "TENGAH", quality_ok=True)
    assert session.would_accept("TENGAH") is False
    clock.advance(0.31)
    assert session.would_accept("TENGAH") is True


# --- progress reporting (Step 2.1 §6) ---------------------------------------

def test_progress_counts_reflect_partial_collection():
    session, _ = _session(samples_per_phase=3)
    session.offer_frame(np.array([0.1]), "TENGAH", quality_ok=True)
    session.offer_frame(np.array([0.1]), "TENGAH", quality_ok=True)
    assert session.counts == {"TENGAH": 2, "KIRI": 0, "KANAN": 0}
    assert session.total_collected() == 2
    assert session.total_target() == 9
