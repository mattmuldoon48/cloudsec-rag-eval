"""Exercise the adaptive policy and app with pinned embeddings and in-memory requests."""

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from cloudsec_rag.v2.dataset import Case, Dataset
from cloudsec_rag.v23 import adaptive, web
from cloudsec_rag.v23.engine import Engine, score_runs

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def engine():
    return Engine(DATA)


def test_routing_features_preserve_ties_and_measure_top_five_overlap():
    dense = np.arange(16)[None, :]
    scores = {
        "hybrid": np.array([[16, 16, *range(1, 15)]]),
        "dense": dense,
        "rrf": -dense,
        "word": dense / 20,
        "bm25": dense * 2,
    }
    x = np.zeros((1, 16, 11))
    x[0, 2, 5] = 0.8
    rank, values = adaptive.features(["S3 and s3 keys"], scores, x)
    assert rank.tolist() == [[0, 1, *range(15, 2, -1)]]
    np.testing.assert_allclose(
        values[0], [3, 2, 15, 0.75, 30, 16, 16, 14, 12, 9, 7, 2, 0, 1, 3, 2, 0.8]
    )
    with pytest.raises(ValueError, match="15 or more"):
        adaptive.features(["keys"], {"hybrid": dense[:, :14]}, x[:, :14])
    x[0, 2, 5] = np.nan
    with pytest.raises(ValueError, match="Invalid routing features"):
        adaptive.features(["keys"], scores, x)


def test_risks_enforce_feature_order_and_never_increase_with_depth():
    n = len(adaptive.FEATURES)
    weights = {
        "features": list(adaptive.FEATURES),
        "center": [1] * n,
        "scale": [2] * n,
        "models": [[0, slope, *([0] * (n - 1))] for slope in (0, 1, -1)],
    }
    x = np.full((1, n), 3)
    np.testing.assert_allclose(adaptive.risks(x, weights), [[0.5, 0.5, 1 / (1 + np.e)]])
    weights["features"].reverse()
    with pytest.raises(ValueError, match="feature order"):
        adaptive.risks(x, weights)


def test_fitted_policy_round_trips_and_distinguishes_easy_and_hard_cases():
    x = np.zeros((16, len(adaptive.FEATURES)))
    x[:, 0] = np.arange(1, 17)
    weights = adaptive.fit(x, np.arange(1, 17))
    risk = adaptive.risks(x, json.loads(json.dumps(weights)))
    assert (risk[0] < risk[-1]).all()
    assert (np.diff(risk, axis=1) <= 0).all()


def test_select_stops_at_first_inclusive_threshold_or_falls_back_to_fifteen():
    risk = np.array([[0.2, 0.1, 0], [0.3, 0.2, 0], [0.4, 0.3, 0.2], [0.5, 0.4, 0.3]])
    assert adaptive.select(risk, 0.2).tolist() == [5, 8, 10, 15]
    assert adaptive.select(risk, 0).tolist() == [10, 10, 15, 15]
    assert adaptive.select(risk, 1).tolist() == [5] * 4


@pytest.mark.parametrize(
    "risk,threshold",
    [([[1, 0]], 0), ([[1, np.nan, 0]], 0), ([[1, 0, 0]], -0.1), ([[1, 0, 0]], 1.1)],
)
def test_bad_routing_inputs(risk, threshold):
    with pytest.raises(ValueError, match="Invalid risk"):
        adaptive.select(np.asarray(risk), threshold)


def test_calibration_excludes_unrecoverable_cases_from_target_but_counts_their_cost():
    risk = np.array([[0.1, 0.08, 0.05], [0.3, 0.2, 0.1], [0.1, 0.08, 0.05]])
    words = np.tile(np.arange(1, 16), (3, 1))
    # All thresholds from .2 through .299 buy the same coverage at the same cost.
    assert adaptive.calibrate(risk, np.array([5, 8, 16]), words, 1) == {
        "threshold": 0.2,
        "recoverable": 2,
        "complete": 2,
        "total_words": 18,
        "depth_counts": {"5": 2, "8": 1, "10": 0, "15": 0},
    }
    with pytest.raises(ValueError, match="Invalid development target"):
        adaptive.calibrate(risk, np.array([16, 16, 16]), words, 1)


def test_last_required_note_sets_depth_and_missing_evidence_exceeds_limit(engine):
    notes = engine.notes[:16]
    evidence = {n.id: n.text for n in (notes[0], notes[14])}
    data = Dataset(notes, [Case(str(i), "Example?", evidence, "") for i in range(2)])
    rows = [list(range(15)), [*range(14), 15]]
    assert adaptive.first_complete(data, rows).tolist() == [15, 16]


def test_batch_and_single_search_share_order_depth_cost_and_extracts(engine, monkeypatch):
    ids = {c.id: i for i, c in enumerate(engine.tickets)}
    indices = [ids["challenge_aws_001"], ids["challenge_aws_002"]]
    cases = [engine.tickets[i] for i in indices]
    vectors = engine.test_vectors[indices]
    runs = engine.batch(cases, vectors, "sample")
    assert [len(row["ranked"]) for row in runs["adaptive"]["rows"]] == [15, 8]
    stats = score_runs(runs)["adaptive"]
    assert stats["recovered_vs_5"] == [cases[0].id]
    assert stats["lost_vs_5"] == []
    assert stats["depth_counts"] == {"8": 1, "15": 1}

    notes = {n.id: n for n in engine.notes}
    question = cases[1].question
    encoder = Mock()
    encoder.encode.return_value = vectors[1:]
    monkeypatch.setattr(engine, "encoder", encoder)
    full = runs["15"]["rows"][1]["ranked"]
    assert full[:2] == ["aws_s3_kms", "aws_iam_boundaries"]
    for mode in ("adaptive", "5", "10"):
        result = engine.search(f"  {question}\n", mode)
        encoder.encode.assert_called_with([question])
        row = runs[mode]["rows"][1]
        assert result["question"] == question
        assert result["depth"] == len(row["ranked"])
        assert result["ranked"] == row["ranked"] == full[: result["depth"]]
        words = sum(len(notes[k].title.split()) + len(notes[k].text.split()) for k in row["ranked"])
        assert result["words"] == row["words"] == words
        assert [s["id"] for s in result["extracts"]] == full[:3]
        for s in result["extracts"]:
            assert s["text"] and s["text"] in notes[s["id"]].text


def test_search_boundaries_are_checked_before_encoding(engine):
    for question in (None, 1, "", " \n", "x" * 1001, " " + "x" * 1000):
        with pytest.raises(ValueError, match="question"):
            engine.search(question)
    for depth in (5, "8", "15", None):
        with pytest.raises(ValueError, match="Choose"):
            engine.search("Keys?", depth)
    with pytest.raises(ValueError, match="encoder"):
        engine.search("x" * 1000)
    with pytest.raises(ValueError, match="vectors missing"):
        engine.rank(["Keys?"], [])


@pytest.mark.parametrize("mode", ["offline", "server"])
def test_payload_modes_and_script_safe_json_round_trip(engine, mode):
    data = web.payload(DATA, engine, mode)
    assert data["mode"] == mode
    assert data["metrics"]["n"] == len(engine.tickets)
    assert data["metrics"]["adaptive_complete"] == 112
    assert data["metrics"]["fixed5_complete"] == 95
    assert data["metrics"]["fixed10_complete"] == 110
    assert data["examples"]
    for example in data["examples"]:
        results = example["results"]
        assert results["5"]["ranked"] == results["10"]["ranked"][:5]
        assert results["adaptive"]["ranked"][:5] == results["5"]["ranked"]
    marker = '</script><script>alert("✦")</script>'
    data["examples"][0]["question"] = marker
    page = web.html(data)
    assert marker not in page
    raw = page.split('id="payload">', 1)[1].split("</script>", 1)[0]
    assert json.loads(raw) == data


def request(
    engine, path="/api/search", method="POST", body=b'{"question":"Keys?","depth":"5"}', **headers
):
    """Pass an HTTP request through the standard handler without opening a socket."""
    fields = {
        "Host": "localhost:8765",
        "Content-Type": "application/json",
        "Content-Length": str(len(body)),
        **headers,
    }
    head = [f"{method} {path} HTTP/1.0", *(f"{k}: {v}" for k, v in fields.items()), "", ""]
    connection = Mock()
    connection.makefile.return_value = BytesIO("\r\n".join(head).encode() + body)
    response = BytesIO()
    connection.sendall.side_effect = response.write
    web.handler(engine, b"<html>demo</html>")(
        connection, ("127.0.0.1", 1), SimpleNamespace(server_port=8765)
    )
    head, data = response.getvalue().split(b"\r\n\r\n", 1)
    assert b"Cache-Control: no-store" in head
    return int(head.split()[1]), json.loads(data) if b"application/json" in head else data


def test_get_routes_serve_page_and_health_only_on_local_host(engine):
    assert request(engine, "/", "GET", b"") == (200, b"<html>demo</html>")
    assert request(engine, "/health", "GET", b"", Host="127.0.0.1:8765") == (
        200,
        {"status": "ready", "notes": len(engine.notes)},
    )
    assert request(engine, "/", "GET", b"", Host="localhost:1234")[0] == 403
    assert request(engine, "/unknown", "GET", b"")[0] == 404


def test_search_handler_accepts_same_origin_json_and_returns_validation_errors():
    engine = Mock()
    engine.search.return_value = {"question": "Keys?"}
    assert request(engine, Origin="http://localhost:8765") == (200, {"question": "Keys?"})
    engine.search.assert_called_once_with("Keys?", "5")
    engine.search.side_effect = ValueError("Bad question")
    assert request(engine) == (400, {"error": "Bad question"})


@pytest.mark.parametrize(
    "args,status",
    [
        ({"Host": "other.example:8765"}, 403),
        ({"Origin": "https://other.example"}, 403),
        ({"path": "/unknown"}, 404),
        ({"Content-Type": "text/plain"}, 415),
        ({"Content-Length": "16385"}, 413),
        ({"Transfer-Encoding": "chunked"}, 413),
        ({"body": b""}, 413),
        ({"body": b"{"}, 400),
        ({"body": b'{"question":"Keys?"}'}, 400),
        ({"body": b'{"question":"Keys?","depth":"5","extra":true}'}, 400),
    ],
)
def test_search_handler_rejects_bad_requests_before_ranking(args, status):
    engine = Mock()
    code, response = request(engine, **args)
    assert code == status and response["error"]
    engine.search.assert_not_called()
