"""
Lightweight, opt-in instrumentation for the Vision AI recognition pipeline.

Both pieces here are no-ops unless explicitly enabled via environment
variables, so normal runs pay no meaningful overhead and print nothing
extra to the console.

- PipelineBenchmark: rolling-window per-stage timing collector. Enable
  with VISION_AI_BENCHMARK_MODE=1. Prints an avg/median/p95 summary every
  `report_every` completed recognition cycles.
- DistanceLogger: dev-only CSV logger for face-distance calibration data.
  Enable with VISION_AI_DISTANCE_LOG=1. Logs only a sample id, an expected
  identity label (from VISION_AI_DISTANCE_LOG_EXPECTED — supplied by
  whoever runs a manual test), the predicted identity (a name, already
  stored in the app's own database — not raw biometric data), the numeric
  face distance, and the accept/reject decision. Never logs images or
  embeddings.
"""
import csv
import os
import statistics
import threading
from collections import deque


def _env_flag(name, default=""):
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes")


class PipelineBenchmark:
    def __init__(self, enabled=None, window=200, report_every=50):
        self.enabled = _env_flag("VISION_AI_BENCHMARK_MODE") if enabled is None else enabled
        self.window = window
        self.report_every = report_every
        self._samples = {}
        self._cycle_count = 0
        self._lock = threading.Lock()

    def record(self, stage, elapsed_ms):
        if not self.enabled:
            return
        with self._lock:
            self._samples.setdefault(stage, deque(maxlen=self.window)).append(elapsed_ms)

    def finish_cycle(self, total_ms):
        """Call once per completed recognition pipeline cycle (one analysis frame)."""
        if not self.enabled:
            return
        self.record("total_pipeline", total_ms)
        with self._lock:
            self._cycle_count += 1
            count = self._cycle_count
        if self.report_every and count % self.report_every == 0:
            print(self.summary_text())

    @staticmethod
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

    def stats(self):
        """Return {stage: {avg, median, p95, n}}, plus '_analysis_rate' if
        total_pipeline exists. total_pipeline times only the per-frame
        analysis (detect -> ... -> match), NOT cap.read() (recorded
        separately as the 'capture' stage) — so this rate is deliberately
        never called a camera/display FPS anywhere it's surfaced."""
        with self._lock:
            snapshot = {k: list(v) for k, v in self._samples.items()}
        result = {}
        for stage, vals in snapshot.items():
            if not vals:
                continue
            s = sorted(vals)
            result[stage] = {
                "avg": sum(s) / len(s),
                "median": statistics.median(s),
                "p95": self._percentile(s, 95),
                "n": len(s),
            }
        total = result.get("total_pipeline")
        if total and total["avg"] > 0:
            result["_analysis_rate"] = 1000.0 / total["avg"]
        return result

    def summary_text(self):
        stats = self.stats()
        lines = ["[BENCHMARK] ---- pipeline stage timings (ms) ----"]
        for stage, s in stats.items():
            if stage == "_analysis_rate":
                continue
            lines.append(
                f"[BENCHMARK] {stage:<20} avg={s['avg']:7.1f}  median={s['median']:7.1f}  "
                f"p95={s['p95']:7.1f}  n={s['n']}"
            )
        if "_analysis_rate" in stats:
            # Deliberately "analysis throughput", not "FPS" -- this excludes
            # cap.read() blocking time, so it is not a camera/display frame
            # rate. See VISION_AI_STEP3A_FINAL_RELEASE_REPORT.md.
            lines.append(f"[BENCHMARK] analysis throughput: {stats['_analysis_rate']:.2f} cycles/sec")
        lines.append("[BENCHMARK] ------------------------------------------")
        return "\n".join(lines)


class DistanceLogger:
    HEADER = ["sample_id", "expected", "predicted", "distance", "decision"]

    def __init__(self, enabled=None, path=None, expected=None):
        self.enabled = _env_flag("VISION_AI_DISTANCE_LOG") if enabled is None else enabled
        self.path = path or os.environ.get(
            "VISION_AI_DISTANCE_LOG_PATH", os.path.join("benchmark_logs", "distance_log.csv")
        )
        self.expected = expected if expected is not None else os.environ.get(
            "VISION_AI_DISTANCE_LOG_EXPECTED", ""
        )
        self._counter = 0
        self._lock = threading.Lock()
        if self.enabled:
            directory = os.path.dirname(self.path)
            if directory and not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)
            if not os.path.exists(self.path):
                with open(self.path, "w", newline="") as f:
                    csv.writer(f).writerow(self.HEADER)

    def log(self, predicted, distance, decision):
        if not self.enabled:
            return
        with self._lock:
            self._counter += 1
            sample_id = self._counter
            with open(self.path, "a", newline="") as f:
                csv.writer(f).writerow([sample_id, self.expected, predicted, f"{distance:.4f}", decision])
