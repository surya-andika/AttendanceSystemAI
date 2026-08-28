"""
Threshold-calibration analysis for the recognition-distance CSV produced
by benchmark.DistanceLogger (VISION_AI_DISTANCE_LOG=1).

Pure Python (csv + statistics) — no cv2/dlib dependency. Only ever
touches the numeric distances and identity labels already present in
that CSV; never images or embeddings. All candidate thresholds are
derived from the data actually passed in — nothing here invents a
threshold value.
"""
import csv
import statistics

# Below this many samples per class, any FAR/FRR/EER number would be
# noise dressed up as a result — refuse to report one.
MIN_SAMPLES_PER_CLASS = 20


def load_distance_log(path):
    """Read a distance_log.csv (sample_id,expected,predicted,distance,decision)
    into a list of dicts with typed fields."""
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({
                "sample_id": row["sample_id"],
                "expected": row["expected"],
                "predicted": row["predicted"],
                "distance": float(row["distance"]),
                "decision": row["decision"],
            })
    return rows


def split_genuine_impostor(rows):
    """A row is genuine if expected == predicted (both non-empty); impostor
    if expected is set and differs from predicted. Rows with no `expected`
    label (not run as part of a labeled test) are excluded from both —
    they can't be scored without ground truth."""
    genuine, impostor = [], []
    for r in rows:
        if not r["expected"]:
            continue
        if r["expected"] == r["predicted"]:
            genuine.append(r["distance"])
        else:
            impostor.append(r["distance"])
    return genuine, impostor


def calibration_readiness(genuine, impostor):
    if len(genuine) < MIN_SAMPLES_PER_CLASS or len(impostor) < MIN_SAMPLES_PER_CLASS:
        return False, (
            "THRESHOLD CALIBRATION PENDING DATA COLLECTION "
            f"(genuine={len(genuine)}, impostor={len(impostor)}, need >= {MIN_SAMPLES_PER_CLASS} each)"
        )
    return True, "ready"


def distribution_summary(values):
    if not values:
        return None
    s = sorted(values)
    return {
        "n": len(s),
        "min": s[0],
        "max": s[-1],
        "mean": sum(s) / len(s),
        "median": statistics.median(s),
        "stdev": statistics.pstdev(s) if len(s) > 1 else 0.0,
    }


def far_frr_at_threshold(genuine, impostor, threshold):
    """FAR = fraction of impostor comparisons accepted (dist < threshold).
    FRR = fraction of genuine comparisons rejected (dist >= threshold)."""
    far = sum(1 for d in impostor if d < threshold) / len(impostor) if impostor else None
    frr = sum(1 for d in genuine if d >= threshold) / len(genuine) if genuine else None
    return far, frr


def balanced_accuracy_at_threshold(genuine, impostor, threshold):
    far, frr = far_frr_at_threshold(genuine, impostor, threshold)
    if far is None or frr is None:
        return None
    return ((1 - frr) + (1 - far)) / 2.0


def candidate_thresholds(genuine, impostor, steps=50):
    """Candidate thresholds spanning only the observed distance range —
    never invented outside what the data actually shows."""
    all_vals = list(genuine) + list(impostor)
    if not all_vals:
        return []
    lo, hi = min(all_vals), max(all_vals)
    if lo == hi:
        return [lo]
    return [lo + (hi - lo) * i / (steps - 1) for i in range(steps)]


def approximate_eer(genuine, impostor):
    """Approximate Equal Error Rate: the candidate threshold where FAR and
    FRR are closest, and their average at that point. (None, None) if
    either class has no data."""
    if not genuine or not impostor:
        return None, None
    best_threshold, best_gap, best_eer = None, None, None
    for t in candidate_thresholds(genuine, impostor):
        far, frr = far_frr_at_threshold(genuine, impostor, t)
        if far is None or frr is None:
            continue
        gap = abs(far - frr)
        if best_gap is None or gap < best_gap:
            best_gap, best_threshold, best_eer = gap, t, (far + frr) / 2.0
    return best_threshold, best_eer


def classify_match(distance, accept_threshold, reject_threshold=None):
    """Three-state classification for a recognition distance: ACCEPT,
    UNCERTAIN, or REJECT.

    With `reject_threshold` left at its default (None) — the only mode
    currently wired into app.py by default — this collapses to exactly
    the existing binary ACCEPT/REJECT behavior driven by
    FACE_MATCH_TOLERANCE. An UNCERTAIN zone only becomes reachable once a
    real reject_threshold, wider than accept_threshold, is supplied; no
    such value is invented here — see calibration_readiness().
    """
    if reject_threshold is None or reject_threshold <= accept_threshold:
        return "ACCEPT" if distance < accept_threshold else "REJECT"
    if distance < accept_threshold:
        return "ACCEPT"
    if distance < reject_threshold:
        return "UNCERTAIN"
    return "REJECT"


def build_report(rows):
    """Full calibration report dict from loaded distance-log rows."""
    genuine, impostor = split_genuine_impostor(rows)
    ready, message = calibration_readiness(genuine, impostor)
    report = {
        "ready": ready,
        "message": message,
        "genuine": distribution_summary(genuine),
        "impostor": distribution_summary(impostor),
    }
    if ready:
        threshold, eer = approximate_eer(genuine, impostor)
        report["approx_eer_threshold"] = threshold
        report["approx_eer"] = eer
        report["candidate_thresholds"] = [
            {
                "threshold": round(t, 4),
                "far": far,
                "frr": frr,
                "balanced_accuracy": balanced_accuracy_at_threshold(genuine, impostor, t),
            }
            for t in candidate_thresholds(genuine, impostor, steps=10)
            for far, frr in [far_frr_at_threshold(genuine, impostor, t)]
        ]
    return report
