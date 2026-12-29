"""Exercise offline publishing and bounded provider runs with synthetic inputs."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import app_v26
    import provider_v26
    import release_v26

    return app_v26, provider_v26, release_v26


def test_site_offline_check_and_checksum(cli, tmp_path, monkeypatch):
    _, _, release = cli
    page = '<meta http-equiv="Content-Security-Policy" content="test"><style>body {margin:0}</style><script>void 0</script>'
    monkeypatch.setattr(release, "render", lambda: page)
    site = tmp_path / "site"
    plan = release.prepare(site, False)
    assert plan["dry_run"] and plan["upload"]["key"] == "index.html"
    assert {p.name for p in site.iterdir()} == {"_headers", "index.html"}
    assert "connect-src 'none'" in (site / "index.html").read_text()
    assert plan == release.prepare(site, True)
    with pytest.raises(ValueError, match="new site"):
        release.prepare(site, False)
    (site / "_headers").write_text("unexpected")
    with pytest.raises(ValueError, match="differs"):
        release.prepare(site, True)
    (site / "secrets").write_text("unexpected")
    with pytest.raises(ValueError, match="exactly"):
        release.prepare(site, True)


def test_structured_requires_explicit_launch_and_no_export(cli, monkeypatch):
    app, _, _ = cli
    from cloudsec_rag.v26 import structured

    constructor = Mock()
    monkeypatch.setattr(structured, "StructuredQwen", constructor)
    assert app.provider_for(app.options([])) is None
    for argv in (
        ["--provider", "structured"],
        ["--enable-live", "--provider", "structured", "--export", "a.html"],
        ["--enable-live", "--provider", "structured", "--allow-remote"],
    ):
        with pytest.raises(SystemExit):
            app.options(argv)
    constructor.assert_not_called()
    args = app.options(["--enable-live", "--provider", "structured", "--threads", "8"])
    assert app.provider_for(args) is constructor.return_value
    constructor.assert_called_once_with(ROOT / "data", args.models, 8)


JOBS = [
    [{"key": "x", "input": "first"}, {"key": "y", "input": "second"}],
    [{"key": "z", "input": "third"}],
]


def flags(folder, provider="openai"):
    return ["--provider", provider, "--model", "test-model", "--out", str(folder)]


@pytest.mark.parametrize(
    "provider,extra",
    [
        ("openai", ["--execute"]),
        ("openai", ["--allow-remote"]),
        ("ollama", ["--execute", "--allow-remote"]),
        ("ollama", ["--max-calls", "0"]),
        ("ollama", ["--max-calls", "217"]),
    ],
)
def test_provider_execution_fails_closed(cli, tmp_path, provider, extra):
    _, tool, _ = cli
    with pytest.raises(SystemExit):
        tool.options(flags(tmp_path / "run", provider) + extra)


def test_provider_preview_ceiling_and_resume(cli, tmp_path, capsys):
    _, tool, _ = cli
    path = tmp_path / "run"
    args = flags(path)
    endpoint = Mock()
    endpoint.name = "test-model"
    endpoint.complete.return_value = "Example [1]"
    tool.run(tool.options(args), JOBS, "rule", endpoint)
    assert not path.exists() and json.loads(capsys.readouterr().out)["request_limit"] == 0
    endpoint.complete.assert_not_called()
    active = args + ["--allow-remote", "--execute"]
    tool.run(tool.options(active), JOBS, "rule", endpoint)
    endpoint.complete.assert_called_once_with("rule", "first", 320)
    assert not (path / "a1.jsonl").exists()
    with pytest.raises(ValueError, match="identity"):
        tool.run(tool.options(active), JOBS, "changed", endpoint)
    tool.run(tool.options(active + ["--max-calls", "2"]), JOBS, "rule", endpoint)
    tool.run(tool.options(active), JOBS, "rule", endpoint)
    assert [c.args[1] for c in endpoint.complete.call_args_list] == ["first", "second", "third"]
    assert [r["key"] for r in tool.read_rows(path / "a0.jsonl")] == ["x", "y"]
    assert [r["key"] for r in tool.read_rows(path / "a1.jsonl")] == ["z"]
    (path / "a1.jsonl").write_text('{"key":"wrong","answer":"bad"}\n')
    with pytest.raises(ValueError, match="partial"):
        tool.run(tool.options(active), JOBS, "rule", endpoint)
    assert endpoint.complete.call_count == 3


def test_provider_failure_stops_without_retry(cli, tmp_path):
    _, tool, _ = cli
    path = tmp_path / "run"
    endpoint = Mock()
    endpoint.name = "test-model"
    endpoint.complete.side_effect = RuntimeError("Provider unavailable")
    args = tool.options(flags(path, "ollama") + ["--execute", "--max-calls", "3"])
    with pytest.raises(RuntimeError):
        tool.run(args, JOBS, "rule", endpoint)
    assert endpoint.complete.call_count == 1 and not list(path.glob("*.jsonl"))
