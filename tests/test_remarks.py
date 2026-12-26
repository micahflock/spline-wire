"""Remarks and problems (splinelink/remarks.py): the codes, parameters and
sentences the web pages count on, by the vectors web/src/core/remarks.test.ts
checks the TypeScript side with."""
import json
import re
from pathlib import Path

import pytest

from splinelink import remarks
from splinelink.remarks import MeasureError, Remark

ROOT = Path(__file__).resolve().parents[1]
VECTORS = json.loads((ROOT / "web/src/core/remarks-vectors.json").read_text(encoding="utf-8"))


def test_every_remark_is_in_the_vectors_with_its_sentence():
    assert {r["code"] for r, _ in VECTORS["remarks"]} == set(remarks.SENTENCES)
    for doc, sentence in VECTORS["remarks"]:
        r = Remark(**doc)
        assert str(r) == r.sentence == sentence and r.to_json() == doc


def test_every_problem_is_in_the_vectors_with_its_parameters():
    assert {p["code"]: tuple(p)[1:] for p in VECTORS["problems"]} == remarks.PROBLEMS


def test_a_wrong_code_or_parameter_is_an_error_where_it_is_made():
    for code, params in (("new_one", {}), ("pins_missing", {}), ("pins_missing", {"pins": 2})):
        with pytest.raises((KeyError, TypeError)):
            Remark(code, **params)
    with pytest.raises(TypeError):
        MeasureError("few_rims", "found 2 fiducials")
    assert issubclass(MeasureError, ValueError)


def test_the_code_makes_no_other_code_and_leaves_none_unused():
    source = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "splinelink").glob("*.py"))
    assert set(re.findall(r'Remark\(\s*"(\w+)"', source)) == set(remarks.SENTENCES)
    assert set(re.findall(r'MeasureError\(\s*"(\w+)"', source)) == set(remarks.PROBLEMS)
