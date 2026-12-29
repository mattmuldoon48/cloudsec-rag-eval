"""A citation identifies a note in the supplied packet, line by line."""

import pytest

from cloudsec_rag.v24.citations import inspect_answer


def test_citation_groups_prefixes_and_repetition():
    assert inspect_answer("Grant a key [3].\r\n\n- [1] Limit scope.\n[2][3] Log changes.") == {
        "valid": True,
        "abstained": False,
        "cited": [1, 2, 3],
        "invalid": [],
        "uncited": [],
        "malformed": False,
    }


@pytest.mark.parametrize(
    "text", ["", "\t\r\n", "INSUFFICIENT EVIDENCE", " insufficient Evidence... "]
)
def test_abstention(text):
    result = inspect_answer(text)
    assert result["abstained"] and not result["valid"]
    assert not result["cited"] and not result["uncited"] and not result["malformed"]


def test_each_line_needs_its_own_in_range_citation():
    result = inspect_answer("One [2].\n No evidence.  \nTwo [10][0].\nThree [2][10].", count=2)
    assert not result["valid"]
    assert result["cited"] == [2]
    assert result["invalid"] == [0, 10]
    assert result["uncited"] == ["No evidence.", "Two [10][0]."]
    assert not result["malformed"]


@pytest.mark.parametrize(
    "fragment",
    [
        "[1,2]",
        "[1-3]",
        "[ 2 ]",
        "[01]",
        "[-1]",
        "[١]",
        "[A]",
        "[[]]",
        "[]",
        "[1",
        "1]",
        "[[1]]",
        "list[1]",
        "[1]word",
        "[1](url)",
        "`[1]`",
        r"\[1]",
        "[" + "9" * 5000 + "]",
    ],
)
def test_malformed_or_embedded_reference_cannot_pass(fragment):
    result = inspect_answer("Read this " + fragment)
    assert not result["valid"] and result["malformed"]
    assert result["cited"] == []


@pytest.mark.parametrize(
    "text", ["[2]", "- [1][2].", "1. [3]", "… [1]", "INSUFFICIENT EVIDENCE [1]."]
)
def test_no_substance(text):
    result = inspect_answer(text)
    assert not result["valid"] and result["malformed"]


def test_trailing_bad_citation_or_bare_citation_cannot_be_covered_by_other_lines():
    assert not inspect_answer("Claim [1] [bad].")["valid"]
    assert not inspect_answer("Claim [1].\n[2]")["valid"]


def test_packet_size():
    assert inspect_answer("Claim [12].", 12)["valid"]
    assert inspect_answer("Claim [1].", 0)["invalid"] == [1]
    with pytest.raises(ValueError):
        inspect_answer("Claim [1].", True)
