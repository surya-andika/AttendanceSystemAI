"""
Safe test-state reset for live V2 validation (Step 2.3 / Step 2.4).

Clears ONLY:
  - Attendance rows (all of them, or --name-prefix-filtered)
  - User rows whose `nama` starts with a given test prefix (default: TEST_)
  - Their dataset_wajah/<name>.jpg reference photos
  - benchmark_logs/distance_log.csv (the whole file, since it has no
    reliable per-user filter and is meant to be regenerated per test run)

Never touches:
  - Admin/settings rows
  - Database schema (no DROP/CREATE, only DELETE on existing rows)
  - Any User row that doesn't match --name-prefix (so real registered
    identities, e.g. from before this test session, are left alone)
  - Git history, application configuration, .env

This script makes real changes to instance/attendance_modern.db and
deletes files under dataset_wajah/ and benchmark_logs/. It DOES NOT
run automatically as part of any report-writing pass — a human must
invoke it deliberately, and it requires --yes to actually act (a dry
run without --yes only prints what it would do).

Usage:
    python scripts/reset_test_state.py --name-prefix TEST_ --dry-run
    python scripts/reset_test_state.py --name-prefix TEST_ --yes
"""
import argparse
import glob
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

os.environ.setdefault("VISION_AI_DISABLE_BACKGROUND_THREADS", "1")
os.environ.setdefault("FLASK_SECRET_KEY", "reset-script-only")
os.environ.setdefault("ADMIN_PASSWORD", "reset-script-only-unused")
# Deliberately NOT setting DATABASE_URL here -- this script is meant to
# operate on the REAL local instance/attendance_modern.db (that's the
# whole point), unlike every other script/test in this repo which points
# at a throwaway DB. Confirm you mean this before running with --yes.

import app as vision_app  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name-prefix", default="TEST_",
                         help="Only User rows whose nama starts with this prefix are deleted (default: TEST_)")
    parser.add_argument("--clear-all-attendance", action="store_true",
                         help="Also clear ALL attendance rows, not just ones for matched test users")
    parser.add_argument("--yes", action="store_true", help="Actually perform the deletion (default: dry run)")
    args = parser.parse_args()

    with vision_app.app.app_context():
        test_users = vision_app.User.query.filter(vision_app.User.nama.like(f"{args.name_prefix}%")).all()
        test_names = [u.nama for u in test_users]

        if args.clear_all_attendance:
            attendance_count = vision_app.Attendance.query.count()
        else:
            attendance_count = vision_app.Attendance.query.filter(
                vision_app.Attendance.nama.in_(test_names)
            ).count() if test_names else 0

        print(f"Would delete {len(test_users)} User row(s) matching prefix '{args.name_prefix}': {test_names}")
        print(f"Would delete {attendance_count} Attendance row(s) "
              f"({'ALL rows' if args.clear_all_attendance else 'only for matched test users'})")

        photo_paths = [os.path.join(REPO_ROOT, "dataset_wajah", f"{n}.jpg") for n in test_names]
        existing_photos = [p for p in photo_paths if os.path.exists(p)]
        print(f"Would delete {len(existing_photos)} reference photo(s) under dataset_wajah/")

        distance_log = os.path.join(REPO_ROOT, "benchmark_logs", "distance_log.csv")
        would_clear_log = os.path.exists(distance_log)
        print(f"Would clear distance log: {distance_log} ({'exists' if would_clear_log else 'not present'})")

        if not args.yes:
            print("\nDry run only -- pass --yes to actually perform these deletions.")
            return

        for u in test_users:
            vision_app.db.session.delete(u)
        if args.clear_all_attendance:
            vision_app.Attendance.query.delete()
        elif test_names:
            vision_app.Attendance.query.filter(vision_app.Attendance.nama.in_(test_names)).delete(synchronize_session=False)
        vision_app.db.session.commit()

        for p in existing_photos:
            os.remove(p)

        if would_clear_log:
            os.remove(distance_log)

        vision_app.load_registered_faces()
        vision_app.muat_absensi_hari_ini()
        print("\nDone. Admin/settings rows, schema, and non-test users were not touched.")


if __name__ == "__main__":
    main()
