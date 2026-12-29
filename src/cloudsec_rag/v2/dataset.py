"""Load the public development set. Never expose reference answers to retrieval."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

HOSTS = {
    "aws": {"docs.aws.amazon.com"},
    "azure": {"learn.microsoft.com"},
    "gcp": {"cloud.google.com", "docs.cloud.google.com"},
    "nist": {"csrc.nist.gov", "www.nist.gov", "nvlpubs.nist.gov"},
}


@dataclass(frozen=True)
class Note:
    id: str
    title: str
    text: str
    url: str


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    evidence: dict[str, str]
    answer: str

    @property
    def group(self) -> str:
        """Keep all questions with the same supporting document set in one fold."""
        return "|".join(sorted(self.evidence))

    @property
    def scope(self) -> str:
        providers = {key.split("_", 1)[0] for key in self.evidence}
        return next(iter(providers)) if len(providers) == 1 else "mixed"


@dataclass(frozen=True)
class Dataset:
    notes: list[Note]
    cases: list[Case]

    @property
    def fingerprint(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key}")
        result[key] = value
    return result


def _rows(folder: Path):
    seen = set()
    for path in sorted(folder.glob("*.jsonl")):
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            location = f"{path}:{line_no}"
            try:
                row = json.loads(line, object_pairs_hook=_unique_object)
            except ValueError as error:
                raise ValueError(f"{location}: {error}") from error
            key = row.get("id") if isinstance(row, dict) else None
            if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]+", key) or key in seen:
                raise ValueError(f"{location}: invalid or duplicate ID {key!r}")
            seen.add(key)
            yield location, row
    if not seen:
        raise ValueError(f"{folder}: no records")


def _fields(row: dict, required: set[str], location: str) -> None:
    if set(row) != required:
        raise ValueError(f"{location}: expected exactly {sorted(required)}")
    for key in required - {"evidence"}:
        value = row[key]
        if not isinstance(value, str) or not value.strip() or value.strip() != value:
            raise ValueError(f"{location}: invalid {key}")


def normalized(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def load_dataset(root: Path, *, challenge: bool = False, cases_folder: str = "cases") -> Dataset:
    if cases_folder not in {"cases", "expansion"} or (challenge and cases_folder != "cases"):
        raise ValueError("Unknown or ambiguous case folder")
    notes, cases = {}, {}
    urls, bodies, questions = set(), set(), set()
    for loc, row in _rows(root / "sources"):
        _fields(row, {"id", "title", "url", "text"}, loc)
        note = Note(**row)
        parsed = urlsplit(note.url)
        hosts = HOSTS.get(note.id.split("_", 1)[0], set())
        if (
            parsed.scheme != "https"
            or parsed.netloc not in hosts
            or not parsed.path.strip("/")
            or re.search(r"\s", note.url)
        ):
            raise ValueError(f"{loc}: invalid official URL for {note.id}")
        url = (parsed.netloc, parsed.path.rstrip("/"))
        if url in urls or normalized(note.text) in bodies:
            raise ValueError(f"{loc}: duplicate note body or source page")
        urls.add(url)
        bodies.add(normalized(note.text))
        notes[note.id] = note

    for loc, row in _rows(root / ("challenge" if challenge else cases_folder)):
        _fields(row, {"id", "question", "evidence", "answer"}, loc)
        case = Case(**row)
        key = normalized(case.question)
        if not key or key in questions:
            raise ValueError(f"{loc}: empty or duplicate question")
        questions.add(key)
        if not isinstance(case.evidence, dict) or not case.evidence:
            raise ValueError(f"{loc}: expected evidence mapping")
        for doc_id, span in case.evidence.items():
            if doc_id not in notes:
                raise ValueError(f"{loc}: unknown source {doc_id}")
            if not isinstance(span, str) or not span.strip() or span not in notes[doc_id].text:
                raise ValueError(f"{loc}: evidence missing from {doc_id}")
        cases[case.id] = case
    return Dataset([notes[k] for k in sorted(notes)], [cases[k] for k in sorted(cases)])


def export_v1(data: Dataset, target: Path) -> None:
    """Create a new, isolated input tree for the existing vector/generation pipeline."""
    target.mkdir(parents=True, exist_ok=False)
    docs = target / "raw_docs"
    docs.mkdir()
    manifest = []
    for note in data.notes:
        (docs / (note.id + ".md")).write_text(note.text + "\n", encoding="utf-8")
        manifest.append(
            {
                "doc_id": note.id,
                "title": note.title,
                "source_url": note.url,
                "source_type": "source_note",
                "is_official": False,
                "notes": "Original summary of linked publication.",
            }
        )
    (target / "doc_manifest.json").write_text(
        json.dumps({"documents": manifest}, indent=2) + "\n", encoding="utf-8"
    )
    with (target / "eval.jsonl").open("w", encoding="utf-8") as output:
        for case in data.cases:
            output.write(
                json.dumps(
                    {
                        "id": case.id,
                        "question": case.question,
                        "expected_doc_ids": sorted(case.evidence),
                        "expected_answer_points": [case.evidence[k] for k in sorted(case.evidence)],
                    }
                )
                + "\n"
            )


def independent_training(development: Dataset, challenge: Dataset) -> Dataset:
    """Keep challenge prompts and exact required-source combinations out of training."""
    if development.notes != challenge.notes:
        raise ValueError("The two splits must use identical notes")
    ids = {c.id for c in development.cases}
    questions = {normalized(c.question) for c in development.cases}
    if any(c.id in ids or normalized(c.question) in questions for c in challenge.cases):
        raise ValueError("Challenge ID or question also occurs in development")
    groups = {c.group for c in challenge.cases}
    eligible = [c for c in development.cases if c.group not in groups]
    if not eligible:
        raise ValueError("No training questions after group exclusion")
    return Dataset(development.notes, eligible)
