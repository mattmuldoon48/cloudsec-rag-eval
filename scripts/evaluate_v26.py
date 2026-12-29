"""Rebuild the question sets, export anonymous reviews or replay the checked-in results."""

import argparse
from pathlib import Path

import _bootstrap

from cloudsec_rag.v2.experiment import save
from cloudsec_rag.v23.engine import Engine
from cloudsec_rag.v26.packets import export_questions
from cloudsec_rag.v26.study import (
    PARTS,
    assistant_groups,
    evaluate,
    export_reviews,
    local_group,
)

ROOT = _bootstrap.PROJECT_ROOT


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    act = p.add_mutually_exclusive_group()
    act.add_argument("--questions", type=Path)
    act.add_argument("--blind", type=Path)
    p.add_argument("--part", choices=(*PARTS, "local"))
    p.add_argument("--answers", type=Path, default=ROOT / "data/v26/answers")
    p.add_argument("--votes", type=Path, default=ROOT / "data/v26/reviews")
    p.add_argument("--structured", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "reports/runs/v26")
    a = p.parse_args(argv)
    if a.part and not a.blind:
        p.error("--part is available only with --blind")
    data = ROOT / "data"
    try:
        engine = Engine(data)
        if a.questions:
            export_questions(data, engine, a.questions)
        elif a.blind:
            groups = {}
            if a.part != "local":
                groups = assistant_groups(data, engine, a.answers, [a.part] if a.part else PARTS)
            if a.part in (None, "local"):
                groups["local"] = local_group(data, engine, a.structured)
            export_reviews(data, groups, a.blind)
        else:
            report, _ = evaluate(data, engine, a.answers, a.votes, a.structured)
            a.out.mkdir(parents=True, exist_ok=True)
            save(a.out / "study.json", report)
            for group, summary in report.items():
                for name, m in summary["models"].items():
                    print(
                        f"{group} {name}: {m['passed']}/{m['count']} passes, {m['coverage']} covered all sources, {m['mean_words']:.1f} mean words"
                    )
                print(
                    "Gained",
                    summary["gained"],
                    "lost",
                    summary["lost"],
                    "exact p",
                    summary["exact_p"],
                )
    except (OSError, KeyError, ValueError, TypeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
