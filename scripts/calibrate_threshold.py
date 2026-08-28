"""
CLI wrapper around calibration.py — reads a distance-log CSV (produced by
VISION_AI_DISTANCE_LOG=1, see benchmark.py) and reports genuine/impostor
distance distributions, FAR/FRR at candidate thresholds, and an
approximate EER, or clearly states that there isn't enough labeled data
yet.

Usage:
    python scripts/calibrate_threshold.py [path/to/distance_log.csv]

Only numeric distances and identity labels already in the CSV are read —
never images or embeddings.
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import calibration  # noqa: E402


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO_ROOT, "benchmark_logs", "distance_log.csv")

    if not os.path.exists(path):
        print(f"No distance log found at: {path}")
        print("Run the app with VISION_AI_DISTANCE_LOG=1 and "
              "VISION_AI_DISTANCE_LOG_EXPECTED=<name> during labeled manual "
              "test sessions to produce one.")
        print("\nTHRESHOLD CALIBRATION PENDING DATA COLLECTION")
        return

    rows = calibration.load_distance_log(path)
    report = calibration.build_report(rows)

    print(f"Distance log: {path}")
    print(f"Total rows: {len(rows)}")
    print(f"Genuine comparisons: {report['genuine']['n'] if report['genuine'] else 0}")
    print(f"Impostor comparisons: {report['impostor']['n'] if report['impostor'] else 0}\n")

    if not report["ready"]:
        print(report["message"])
        print("\nTHRESHOLD CALIBRATION PENDING DATA COLLECTION")
        return

    print("--- genuine distance distribution ---")
    _print_dist(report["genuine"])
    print("\n--- impostor distance distribution ---")
    _print_dist(report["impostor"])

    print(f"\nApproximate EER threshold: {report['approx_eer_threshold']:.4f}"
          f"  (approx EER = {report['approx_eer']*100:.2f}%)")

    print("\n--- candidate thresholds (spanning observed data only) ---")
    print(f"{'threshold':>10} {'FAR':>8} {'FRR':>8} {'bal.acc':>8}")
    for c in report["candidate_thresholds"]:
        far = f"{c['far']*100:.1f}%" if c["far"] is not None else "n/a"
        frr = f"{c['frr']*100:.1f}%" if c["frr"] is not None else "n/a"
        bal = f"{c['balanced_accuracy']*100:.1f}%" if c["balanced_accuracy"] is not None else "n/a"
        print(f"{c['threshold']:>10.4f} {far:>8} {frr:>8} {bal:>8}")

    print("\nThese are candidates only. FACE_MATCH_TOLERANCE in app.py has "
          "NOT been changed by this tool.")


def _print_dist(summary):
    if not summary:
        print("  (no data)")
        return
    print(f"  n={summary['n']}  min={summary['min']:.4f}  max={summary['max']:.4f}  "
          f"mean={summary['mean']:.4f}  median={summary['median']:.4f}  stdev={summary['stdev']:.4f}")


if __name__ == "__main__":
    main()
