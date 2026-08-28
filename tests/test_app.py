"""
Deterministic tests for the Vision AI Flask app: auth, role authorization,
attendance duplicate prevention, and DB bootstrap. Intentionally excludes
anything that requires a physical webcam, GPU, or live face recognition —
that behavior is evidence/benchmark based, not unit-testable, per project
policy (see VISION_AI_PORTFOLIO_READINESS_REPORT.md).
"""
from werkzeug.security import check_password_hash

from conftest import login_as, set_session_role


# --- Database / bootstrap -------------------------------------------------

def test_default_admin_and_hrd_accounts_are_created(app_context):
    admin = app_context.Admin.query.filter_by(username="admin").first()
    hrd = app_context.Admin.query.filter_by(username="hrd").first()
    assert admin is not None and admin.role == "superadmin"
    assert hrd is not None and hrd.role == "hrd"


def test_bootstrapped_passwords_are_hashed_not_plaintext(app_context):
    admin = app_context.Admin.query.filter_by(username="admin").first()
    assert admin.password != "test-admin-pass"
    assert check_password_hash(admin.password, "test-admin-pass")


def test_default_settings_are_seeded(app_context):
    keys = {s.key for s in app_context.Setting.query.all()}
    assert {"batas_waktu", "ear_threshold", "mar_threshold", "spoof_threshold"} <= keys


# --- Login ------------------------------------------------------------------

def test_login_success_returns_role(client):
    resp = login_as(client, "admin", "test-admin-pass")
    assert resp.get_json() == {"status": "success"}
    with client.session_transaction() as sess:
        assert sess["role"] == "superadmin"


def test_login_wrong_password_fails(client):
    resp = login_as(client, "admin", "wrong-password")
    assert resp.get_json()["status"] == "error"
    with client.session_transaction() as sess:
        assert "logged_in" not in sess


def test_login_unknown_user_fails(client):
    resp = login_as(client, "nobody", "whatever")
    assert resp.get_json()["status"] == "error"


# --- Route authorization -----------------------------------------------------

def test_dashboard_requires_login_redirects_to_login(client):
    resp = client.get("/dashboard")
    assert resp.status_code == 302
    assert "/login" in resp.headers["Location"]


def test_update_settings_requires_login(client):
    resp = client.post("/update_settings", data={"batas_waktu": "09:00:00"})
    assert resp.status_code == 302


def test_update_settings_rejects_non_superadmin(client):
    set_session_role(client, "hrd", "hrd")
    resp = client.post("/update_settings", data={"batas_waktu": "09:00:00"})
    assert resp.status_code == 403
    assert resp.get_json()["status"] == "error"


def test_update_settings_allows_superadmin(client, app_context):
    set_session_role(client, "admin", "superadmin")
    resp = client.post("/update_settings", data={"batas_waktu": "09:15:00"})
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "success"
    setting = app_context.Setting.query.filter_by(key="batas_waktu").first()
    assert setting.value == "09:15:00"


def test_register_face_requires_superadmin(client):
    set_session_role(client, "hrd", "hrd")
    resp = client.post("/register_face", data={"name": "Someone"})
    assert resp.status_code == 403


def test_delete_face_requires_superadmin(client):
    set_session_role(client, "hrd", "hrd")
    resp = client.post("/delete_face", data={"name": "Someone"})
    assert resp.status_code == 403


# --- Registration input validation (fast paths, no camera involved) --------

def test_register_face_rejects_empty_name(client):
    set_session_role(client, "admin", "superadmin")
    resp = client.post("/register_face", data={"name": ""})
    assert resp.get_json()["status"] == "error"


def test_register_face_rejects_duplicate_name(client, app_context):
    app_context.db.session.add(app_context.User(nama="Budi", encoding=None))
    app_context.db.session.commit()

    set_session_role(client, "admin", "superadmin")
    resp = client.post("/register_face", data={"name": "Budi"})
    data = resp.get_json()
    assert data["status"] == "error"
    assert "sudah ada" in data["message"]


def test_delete_face_with_path_traversal_name_does_not_raise(client, app_context, tmp_path):
    """secure_filename() must neutralize a malicious name before touching disk."""
    set_session_role(client, "admin", "superadmin")
    resp = client.post("/delete_face", data={"name": "../../etc/passwd"})
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "success"


# --- Attendance duplicate prevention -----------------------------------------

def test_duplicate_attendance_is_prevented_same_day(app_context):
    jam1, status1 = app_context.catat_kehadiran_db("Citra")
    jam2, status2 = app_context.catat_kehadiran_db("Citra")

    assert jam1 is not None and status1 is not None
    assert jam2 is None and status2 is None

    count = app_context.Attendance.query.filter_by(nama="Citra").count()
    assert count == 1
