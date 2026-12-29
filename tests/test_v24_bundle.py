"""The static release contains only the frozen offline app and its HTTP headers."""

import base64
import hashlib
from pathlib import Path

import pytest

STYLE = "body { margin: 0 }"
SCRIPT = "\nconst label = 'V2.4 · test';\n"
PAGE = f"""<!doctype html>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; connect-src 'self'">
<style>{STYLE}</style>
<script type="application/json" id="payload">{{"mode":"offline"}}</script>
<script>{SCRIPT}</script>
"""


@pytest.fixture
def builder(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import bundle_v24

    monkeypatch.setattr(bundle_v24, "expected_export", lambda: PAGE)
    (tmp_path / "app.html").write_text(PAGE, encoding="utf-8")
    return bundle_v24


def test_public_files_and_csp(builder, tmp_path):
    source = tmp_path / "app.html"
    output = tmp_path / "site"
    for name in ("review.html", ".env", "decisions.json", "model.gguf"):
        (tmp_path / name).write_text("private-data", encoding="utf-8")

    builder.bundle(source, output)

    assert sorted(p.name for p in output.iterdir()) == ["_headers", "index.html"]
    assert source.read_text(encoding="utf-8") == PAGE
    page = (output / "index.html").read_text(encoding="utf-8")
    headers = (output / "_headers").read_text(encoding="utf-8")
    assert f"<script>{SCRIPT}</script>" in page
    for text in (headers, page):
        for tag, contents in (("script", SCRIPT), ("style", STYLE)):
            digest = base64.b64encode(hashlib.sha256(contents.encode()).digest()).decode()
            assert f"{tag}-src 'sha256-{digest}'" in text
        assert "connect-src 'none'" in text
        assert "unsafe-inline" not in text and "unsafe-eval" not in text
        assert "private-data" not in text and str(tmp_path) not in text
    assert "frame-ancestors 'none'" in headers and "frame-ancestors" not in page
    assert "must-revalidate" in headers and "nosniff" in headers


@pytest.mark.parametrize("edited", [PAGE.replace("offline", "server"), PAGE + "private", "<html>"])
def test_reject_edits_before_writing(builder, tmp_path, edited):
    source = tmp_path / "app.html"
    source.write_text(edited, encoding="utf-8")
    with pytest.raises(ValueError, match="offline export"):
        builder.bundle(source, tmp_path / "site")
    assert not (tmp_path / "site").exists()


def test_existing_site_is_untouched(builder, tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("existing")
    with pytest.raises(ValueError, match="new output"):
        builder.bundle(tmp_path / "app.html", site)
    assert (site / "index.html").read_text() == "existing"
    assert not (site / "_headers").exists()


def test_reject_symlink_paths(builder, tmp_path):
    source = tmp_path / "app.html"
    alias = tmp_path / "alias"
    link = tmp_path / "copy.html"
    try:
        alias.symlink_to(tmp_path, target_is_directory=True)
        link.symlink_to(source)
    except OSError as exc:
        pytest.skip(f"Filesystem does not permit symlinks: {exc}")
    for src, out in [(link, tmp_path / "site"), (source, alias / "site")]:
        with pytest.raises(ValueError, match="symlinks"):
            builder.bundle(src, out)
    assert not (tmp_path / "site").exists()


@pytest.mark.parametrize(
    "invalid", [PAGE + "<script>bad()</script>", PAGE.replace("http-equiv", "id")]
)
def test_unrecognized_template_fails_closed(builder, tmp_path, monkeypatch, invalid):
    source = tmp_path / "app.html"
    source.write_text(invalid, encoding="utf-8")
    monkeypatch.setattr(builder, "expected_export", lambda: invalid)
    with pytest.raises(ValueError, match="Expected"):
        builder.bundle(source, tmp_path / "site")
    assert not (tmp_path / "site").exists()
