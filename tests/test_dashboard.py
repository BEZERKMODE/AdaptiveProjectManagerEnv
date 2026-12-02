"""The /dashboard page is read once at startup, not on every request (plan #73)."""

from fastapi.testclient import TestClient

from apm_env.server.app import DASHBOARD_FILE, build_app


def test_dashboard_serves_the_packaged_page():
    response = TestClient(build_app()).get("/dashboard")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.text == DASHBOARD_FILE.read_text(encoding="utf-8")


def test_dashboard_is_read_once_at_startup(tmp_path):
    page = tmp_path / "index.html"
    page.write_text("<html>first</html>", encoding="utf-8")
    client = TestClient(build_app(dashboard_file=page))

    page.write_text("<html>second</html>", encoding="utf-8")
    assert client.get("/dashboard").text == "<html>first</html>"
    page.unlink()
    assert client.get("/dashboard").text == "<html>first</html>"


def test_missing_dashboard_is_a_404(tmp_path):
    client = TestClient(build_app(dashboard_file=tmp_path / "missing.html"))
    response = client.get("/dashboard")
    assert response.status_code == 404
    assert "Dashboard not found" in response.text
