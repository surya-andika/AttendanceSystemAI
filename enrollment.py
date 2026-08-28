"""
Multi-sample face enrollment support: backward-compatible embedding
storage, multi-reference distance matching, a lightweight frame quality
gate, and a guided pose-varied capture session state machine.

Deliberately has no cv2/dlib/face_recognition import — everything here is
pure Python + numpy so it can be unit tested fast and in isolation.
app.py supplies the actual detection/landmark/encoding values as plain
numbers/arrays. Never logs or exposes embeddings itself.
"""
import json
import time

import numpy as np


# ---------------------------------------------------------------------
# Backward-compatible embedding storage (User.encoding)
# ---------------------------------------------------------------------

def parse_stored_embeddings(encoding_json):
    """Parse a User.encoding JSON string into a list of embedding vectors.

    Accepts both the legacy single-embedding form:
        [0.01, 0.02, ...]                        -> one 128-d vector
    and the V2 multi-embedding form:
        [[0.01, 0.02, ...], [0.03, ...], ...]    -> N 128-d vectors

    Always returns a list (possibly empty) of 1-D numpy arrays.
    """
    data = json.loads(encoding_json)
    if not data:
        return []
    first = data[0]
    if isinstance(first, (list, tuple)):
        return [np.array(vec) for vec in data]
    return [np.array(data)]


def serialize_embeddings(embeddings):
    """Serialize a list of embedding vectors to the V2 nested-list JSON form.

    A single embedding is still wrapped in the nested form (not collapsed
    to the legacy flat shape) — parse_stored_embeddings() reads both, and
    this keeps the writer's output uniform going forward.
    """
    return json.dumps([np.asarray(vec).tolist() for vec in embeddings])


# ---------------------------------------------------------------------
# Multi-reference distance matching
# ---------------------------------------------------------------------

def face_distance(embeddings, query):
    """Euclidean distance from `query` to each vector in `embeddings`.

    Reimplemented rather than imported from face_recognition to keep this
    module free of the dlib dependency; identical formula.
    """
    if len(embeddings) == 0:
        return np.array([])
    return np.linalg.norm(np.array(embeddings) - query, axis=1)


def best_match_distance(embeddings, query):
    """Minimum distance from `query` to any of one identity's reference
    embeddings.

    Deliberately the min, not the average: enrollment captures pose
    variation on purpose, so the reference closest to the current pose
    should represent the identity, not a blend across poses.
    """
    distances = face_distance(embeddings, query)
    if len(distances) == 0:
        return None
    return float(np.min(distances))


def identify_best_match(known_names, known_embeddings_by_identity, query):
    """Return (best_name, best_distance) — the identity whose closest
    reference embedding is nearest to `query`. (None, None) if there are
    no known identities.

    Complexity: O(identities x reference_embeddings) distance
    computations. At today's scale (a handful of identities, ~9
    embeddings each) this is negligible — the V2 baseline report measured
    plain face_distance at well under 0.02ms even unoptimized — so a
    vector index would be premature complexity, not a real optimization.
    """
    best_name, best_distance = None, None
    for name, embeddings in zip(known_names, known_embeddings_by_identity):
        dist = best_match_distance(embeddings, query)
        if dist is None:
            continue
        if best_distance is None or dist < best_distance:
            best_name, best_distance = name, dist
    return best_name, best_distance


# ---------------------------------------------------------------------
# Frame quality gate
# ---------------------------------------------------------------------

def evaluate_frame_quality(
    num_faces,
    face_width_px,
    frame_width_px,
    laplacian_var,
    spoof_threshold,
    has_eye_landmarks,
    min_face_width_ratio=0.15,
):
    """Pure decision: should this captured frame count toward the
    enrollment sample target? Returns (ok: bool, reason: str).

    Reuses signals the app already computes elsewhere (Laplacian variance
    from the existing passive-spoof check, landmark presence) instead of
    adding a new quality model.
    """
    if num_faces != 1:
        return False, "expected exactly one face"
    if not has_eye_landmarks:
        return False, "eye landmarks not found"
    if frame_width_px <= 0 or face_width_px / frame_width_px < min_face_width_ratio:
        return False, "face too small in frame"
    if laplacian_var < spoof_threshold:
        return False, "frame too flat/blurry"
    return True, "ok"


# ---------------------------------------------------------------------
# Guided pose-varied capture session
# ---------------------------------------------------------------------

# Matches detect_head_pose()'s existing return values in app.py — reused
# directly so no separate pose-label mapping is needed.
POSE_PHASES = ("TENGAH", "KIRI", "KANAN")
PHASE_PROMPTS = {
    "TENGAH": "Lihat lurus ke kamera",
    "KIRI": "Toleh sedikit ke kiri",
    "KANAN": "Toleh sedikit ke kanan",
}
# English labels for the concise phase summary (matches the format asked
# for: "CENTER accepted 3/3"), independent of the Indonesian voice prompts.
PHASE_LABELS = {"TENGAH": "CENTER", "KIRI": "LEFT", "KANAN": "RIGHT"}

DEFAULT_SAMPLES_PER_PHASE = 3          # ideal target per phase (3+3+3 = 9)
DEFAULT_MIN_SAMPLES_PER_PHASE = 2      # minimum fallback per phase (2+2+2 = 6); below this, don't save
DEFAULT_SESSION_TIMEOUT_SECONDS = 12.0
DEFAULT_ACCEPT_COOLDOWN_SECONDS = 0.25  # min spacing between accepted samples in the same phase (~200-350ms)

# Rejection-reason counters tracked per phase. "accepted" is tracked
# alongside them for a complete per-phase tally; "frames_seen" is tracked
# separately since it counts every frame regardless of outcome.
REJECTION_REASONS = ("face_not_found", "multiple_faces", "quality_rejected",
                     "wrong_pose", "encoding_failed", "throttled")

# Session outcome classifications (section 2 / "do not silently treat
# timeout as ordinary success"):
OUTCOME_COMPLETED = "completed"            # every phase hit its ideal target (3/3/3)
OUTCOME_TIMEOUT_PARTIAL = "timeout_partial"  # timed out, but met the minimum fallback (>=2 each) - still saved
OUTCOME_TIMEOUT_FAILED = "timeout_failed"    # timed out and did NOT meet the minimum - must not be saved


class EnrollmentSession:
    """State machine for a guided multi-sample enrollment capture.

    Cheap, no-embedding-needed checks (`would_accept`) let the caller
    (camera_worker) decide whether a frame is even a *candidate* for
    acceptance — phase-complete, pose match, and accept-cooldown — before
    it bothers computing the expensive 128-d embedding. Encoding should
    only happen after `would_accept()` returns True; `offer_frame()` then
    records the already-computed embedding.

    Diagnostics (`note_frame_seen` / `note_rejection`) are development-safe
    counters only: phase name, an outcome label, and integers. Never
    images or embeddings.
    """

    def __init__(self, name, samples_per_phase=DEFAULT_SAMPLES_PER_PHASE,
                 min_samples_per_phase=DEFAULT_MIN_SAMPLES_PER_PHASE,
                 timeout_seconds=DEFAULT_SESSION_TIMEOUT_SECONDS,
                 cooldown_seconds=DEFAULT_ACCEPT_COOLDOWN_SECONDS,
                 phase_timeout_seconds=None,
                 phases=POSE_PHASES, clock=time.monotonic):
        self.name = name
        self.samples_per_phase = samples_per_phase
        self.min_samples_per_phase = min_samples_per_phase
        self.timeout_seconds = timeout_seconds
        self.cooldown_seconds = cooldown_seconds
        # Per-phase time budget: if a phase (e.g. LEFT) stalls — the user
        # can't find the pose, lighting is bad, whatever — it yields to the
        # next phase instead of consuming the whole session. Without this,
        # a stuck phase could never let a later phase collect anything, and
        # the documented "2+2+2 minimum fallback" outcome would be
        # unreachable in practice. Defaults to an equal share of the total
        # session timeout.
        self.phase_timeout_seconds = (
            phase_timeout_seconds if phase_timeout_seconds is not None
            else timeout_seconds / len(phases)
        )
        self.phases = phases
        self._clock = clock
        self.started_at = clock()
        self.phase_index = 0
        self._phase_started_at = self.started_at
        self.counts = {p: 0 for p in phases}
        self.embeddings = []
        self._last_accept_time = {p: None for p in phases}
        self.stats = {
            p: {"frames_seen": 0, "accepted": 0, **{r: 0 for r in REJECTION_REASONS}}
            for p in phases
        }
        # Most recent rejection reason, for live UI feedback (not just the
        # accumulated per-phase counters in `stats`). Cleared to None on the
        # next accepted frame so stale feedback doesn't linger on screen.
        self.last_rejection_reason = None

    def _advance_phase(self):
        self.phase_index += 1
        self._phase_started_at = self._clock()
        self.last_rejection_reason = None

    def _maybe_advance_stalled_phase(self):
        """Move on from the current phase if it's been active longer than
        its own time budget, even without reaching the ideal target."""
        if self.is_complete() or self.is_timed_out():
            return
        if (self._clock() - self._phase_started_at) > self.phase_timeout_seconds:
            self._advance_phase()

    @property
    def current_phase(self):
        if self.phase_index >= len(self.phases):
            return None
        return self.phases[self.phase_index]

    def is_complete(self):
        return self.phase_index >= len(self.phases)

    def is_timed_out(self):
        return (self._clock() - self.started_at) > self.timeout_seconds

    def should_stop(self):
        return self.is_complete() or self.is_timed_out()

    def note_frame_seen(self):
        self._maybe_advance_stalled_phase()
        phase = self.current_phase
        if phase is not None:
            self.stats[phase]["frames_seen"] += 1

    def note_rejection(self, reason):
        """Record why a frame did NOT count toward the current phase.
        `reason` must be one of REJECTION_REASONS; unknown reasons are
        ignored rather than raising, so a caller-side typo can't crash the
        camera thread."""
        phase = self.current_phase
        if phase is not None and reason in REJECTION_REASONS:
            self.stats[phase][reason] += 1
            self.last_rejection_reason = reason

    def would_accept(self, pose):
        """Cheap pre-check, no embedding required: would a frame with this
        pose currently be accepted? Lets the caller skip the expensive
        encode step entirely for frames that can't be accepted anyway
        (wrong phase, session finished, or still in the accept cooldown).
        Does not mutate state.
        """
        if self.should_stop():
            return False
        phase = self.current_phase
        if pose != phase:
            return False
        last = self._last_accept_time.get(phase)
        if last is not None and (self._clock() - last) < self.cooldown_seconds:
            return False
        return True

    def offer_frame(self, embedding, pose, quality_ok):
        """Offer one already-encoded frame to the session.

        Returns True if it was accepted and counted toward the current
        phase. Re-checks everything `would_accept` checks (safe to call
        even if the caller skipped the pre-check), plus the quality flag.
        On acceptance, updates the cooldown clock and per-phase counters.
        """
        if not quality_ok:
            self.note_rejection("quality_rejected")
            return False
        if not self.would_accept(pose):
            if self.should_stop():
                return False
            if pose != self.current_phase:
                self.note_rejection("wrong_pose")
            else:
                self.note_rejection("throttled")
            return False

        phase = self.current_phase
        self.embeddings.append(embedding)
        self.counts[phase] += 1
        self.stats[phase]["accepted"] += 1
        self._last_accept_time[phase] = self._clock()
        self.last_rejection_reason = None
        if self.counts[phase] >= self.samples_per_phase:
            self._advance_phase()
        return True

    def total_target(self):
        return self.samples_per_phase * len(self.phases)

    def total_collected(self):
        return len(self.embeddings)

    def meets_minimum_requirement(self):
        """True if every phase reached at least the minimum fallback
        count (default 2 each, 6 total) — the floor below which an
        enrollment must not be saved at all."""
        return all(self.counts[p] >= self.min_samples_per_phase for p in self.phases)

    def missing_counts(self):
        """{phase: how many more samples are needed to reach the minimum
        fallback requirement}, 0 for phases that already meet it."""
        return {p: max(0, self.min_samples_per_phase - self.counts[p]) for p in self.phases}

    def outcome(self):
        """Classify how the session ended — see OUTCOME_* constants.
        Only meaningful once should_stop() is True."""
        if self.is_complete():
            return OUTCOME_COMPLETED
        if self.meets_minimum_requirement():
            return OUTCOME_TIMEOUT_PARTIAL
        return OUTCOME_TIMEOUT_FAILED

    def progress_text(self):
        if self.is_complete():
            return "Selesai"
        phase = self.current_phase
        return f"{PHASE_PROMPTS.get(phase, phase)} ({self.counts[phase]}/{self.samples_per_phase})"

    def summary_text(self):
        """Concise per-phase summary, e.g.:
            CENTER accepted 3/3
            LEFT accepted 1/3
            RIGHT accepted 0/3
        """
        lines = []
        for p in self.phases:
            label = PHASE_LABELS.get(p, p)
            lines.append(f"{label} accepted {self.counts[p]}/{self.samples_per_phase}")
        return "\n".join(lines)
