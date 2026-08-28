"""
Shared pytest fixtures for the Vision AI Flask app.

Environment variables MUST be set before `app` is imported, because app.py
performs database initialization and account bootstrapping at import time.
This also points the app at a throwaway SQLite file instead of the real
instance/attendance_modern.db, so running tests never touches real
attendance or face-encoding data.
"""
import os
import sys
import tempfile

import pytest

_TEST_DB_FD, _TEST_DB_PATH = tempfile.mkstemp(suffix=".db")
os.close(_TEST_DB_FD)

os.environ["DATABASE_URL"] = f"sqlite:///{_TEST_DB_PATH}"
os.environ["VISION_AI_DISABLE_BACKGROUND_THREADS"] = "1"
os.environ.setdefault("FLASK_SECRET_KEY", "test-secret-key")
os.environ.setdefault("ADMIN_USERNAME", "admin")
os.environ.setdefault("ADMIN_PASSWORD", "test-admin-pass")
os.environ.setdefault("HRD_USERNAME", "hrd")
os.environ.setdefault("HRD_PASSWORD", "test-hrd-pass")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as vision_app  # noqa: E402  (must import after env vars are set)


@pytest.fixture
def flask_app():
    vision_app.app.config["TESTING"] = True
    return vision_app.app


@pytest.fixture
def client(flask_app):
    with flask_app.test_client() as c:
        yield c


@pytest.fixture
def app_context(flask_app):
    with flask_app.app_context():
        yield vision_app


@pytest.fixture(autouse=True)
def _clean_attendance_and_users(app_context):
    """Reset mutable tables AND the in-memory face-encoding cache between
    tests so cases don't leak into each other (load_registered_faces()
    populates known_face_encodings/known_face_names from the User table)."""
    yield
    vision_app.Attendance.query.delete()
    vision_app.User.query.delete()
    vision_app.db.session.commit()
    vision_app.wajah_sudah_absen.clear()
    vision_app.load_registered_faces()


def login_as(client, username, password):
    return client.post("/login", data={"username": username, "password": password})


def set_session_role(client, username, role):
    with client.session_transaction() as sess:
        sess["logged_in"] = True
        sess["username"] = username
        sess["role"] = role
