"""The clickable macOS app bundle and its icon (buildable and checkable on any OS)."""

import plistlib
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from app import macapp

REPO = Path(__file__).resolve().parents[1]


def _png(size: int) -> bytes:
    PIL = pytest.importorskip("PIL.Image")
    import io
    buf = io.BytesIO()
    PIL.new("RGBA", (size, size), (0, 200, 5, 255)).save(buf, format="PNG")
    return buf.getvalue()


def test_build_icns_layout_and_slots():
    blob = macapp.build_icns({16: _png(16), 32: _png(32), 1024: _png(1024)})
    assert macapp.read_icns_types(blob) == ["icp4", "icp5", "ic11", "ic10"]
    with pytest.raises(ValueError, match="no ICNS slot"):
        macapp.build_icns({48: _png(48)})
    with pytest.raises(ValueError, match="not PNG"):
        macapp.build_icns({16: b"GIF89a"})


def test_committed_icon_is_a_complete_icns():
    blob = macapp.ICNS.read_bytes()
    types = macapp.read_icns_types(blob)
    assert {"ic10", "ic09", "ic14", "ic07", "icp4", "icp5"} <= set(types)
    PIL = pytest.importorskip("PIL.Image")
    with PIL.open(macapp.ICNS) as im:          # independent decoder agrees
        assert im.size == (1024, 1024)


def test_app_bundle_contents(tmp_path):
    dest = macapp.create_app_bundle(tmp_path / "Portfolio Manager.app",
                                    repo=tmp_path / "my repo", python="/venv/bin/python")
    info = plistlib.loads((dest / "Contents" / "Info.plist").read_bytes())
    assert info["CFBundleExecutable"] == macapp.EXECUTABLE
    assert info["CFBundleIconFile"] == "AppIcon"
    assert info["CFBundlePackageType"] == "APPL"
    assert (dest / "Contents" / "Resources" / "AppIcon.icns").read_bytes() == \
        macapp.ICNS.read_bytes()
    launcher = dest / "Contents" / "MacOS" / macapp.EXECUTABLE
    assert launcher.stat().st_mode & stat.S_IXUSR
    script = launcher.read_text()
    assert f'REPO="{(tmp_path / "my repo").resolve()}"' in script   # spaces survive quoting
    assert 'PY="/venv/bin/python"' in script
    assert "http://localhost:8000" in script and "/api/health" in script
    assert not re.search(r"__[A-Z]+__", script)                     # every placeholder filled
    if shutil.which("bash"):
        subprocess.run(["bash", "-n", str(launcher)], check=True)


def test_rebuild_replaces_and_uninstall_removes(tmp_path):
    apps = tmp_path / "Applications"
    first = macapp.create_app_bundle(macapp.app_path(apps), repo=tmp_path / "a")
    (first / "stale-file").write_text("x")
    again = macapp.create_app_bundle(macapp.app_path(apps), repo=tmp_path / "b")
    assert not (again / "stale-file").exists()
    assert macapp.uninstall_app(apps) and not again.exists()
    assert not macapp.uninstall_app(apps)


def test_dashboard_icon_links_resolve():
    html = (REPO / "frontend" / "index.html").read_text()
    public = REPO / "frontend" / "public"
    for href in re.findall(r'href="/([^"]+)"', html):
        assert (public / href).exists(), href
