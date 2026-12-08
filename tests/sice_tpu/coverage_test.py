# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The CPU coverage of every model family, and the README's TPU part.

The bar for each family of the TPU path (`families.FAMILIES`): its backbone
matches Hugging Face (`_PARITY_TESTS`, one test per family, found by reading
the test files) and the full SICE model trains a few steps with it
(`family_training_test.test_family_trains_few_steps`, one case per
`family_training_test.MODEL_TYPES`). A skipped test is not a pass, and the
quick suite deselects the slow ones: with `SICE_COVERAGE_JUNIT` set to the
JUnit XML of a run of the full suite (`pytest tests --junitxml <file>`),
every case of these tests (each set of parameters) must have passed in
that run. The README's section on the TPU path names every family's
`model_type`.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
import glob
import os
import re
from xml.etree import ElementTree

import pytest

import family_training_test
from sice_tpu import families

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_README = os.path.join(_ROOT, "README.md")
_TESTS = os.path.join(_ROOT, "tests")
# Each family's Hugging Face parity test of its backbone, by family name.
_PARITY_TESTS = {
    "bert": "test_bert_matches_hf",
    "roberta": "test_roberta_matches_hf",
    "electra": "test_electra_matches_hf",
    "albert": "test_albert_matches_hf",
    "mobilebert": "test_mobilebert_matches_hf",
    "modernbert": "test_modernbert_matches_hf",
    "deberta-v2": "test_deberta_matches_hf",
    "qwen2": "test_qwen2_matches_hf",
    "llama": "test_llama_matches_hf",
    "gpt_neo": "test_gpt_neo_matches_hf",
    "gpt_neox": "test_gpt_neox_matches_hf",
    "opt": "test_opt_matches_hf",
}
# A JUnit test case's outcomes, the worst first (`_junit_cases`).
_OUTCOMES = ("failed", "skipped", "passed")


def _defined_tests() -> set[str]:
  """The names of the test functions and methods in `tests/**/*_test.py`.

  The files are parsed (`ast`), not imported.
  """
  names = set()
  pattern = os.path.join(_TESTS, "**", "*_test.py")
  for path in glob.glob(pattern, recursive=True):
    with open(path, encoding="utf-8") as f:
      tree = ast.parse(f.read(), filename=path)
    for node in tree.body:
      members = node.body if isinstance(node, ast.ClassDef) else [node]
      names.update(
          member.name
          for member in members
          if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
          and member.name.startswith("test")
      )
  return names


def _tpu_section() -> str:
  """README.md from "## Training on TPU" up to the next "## " heading."""
  with open(_README, encoding="utf-8") as f:
    readme = f.read()
  start = re.search(r"^## Training on TPU$", readme, re.MULTILINE)
  assert start, "README.md has no '## Training on TPU' section"
  end = re.compile(r"^## ", re.MULTILINE).search(readme, start.end())
  return readme[start.start() : end.start() if end else len(readme)]


def _junit_cases(path: str) -> dict[str, str]:
  """The outcome of each test case of a JUnit XML, by name with parameters.

  Args:
    path: A JUnit XML file, as `pytest --junitxml` writes it.

  Returns:
    {name: "passed" | "skipped" | "failed"}, e.g.
    {"test_family_trains_few_steps[bert]": "passed"}: "failed" for a failure
    or an error, "skipped" for a skip (an expected failure included). A name
    reported more than once (by two modules) keeps its worst outcome.
  """
  cases = {}
  for case in ElementTree.parse(path).iter("testcase"):
    if case.find("failure") is not None or case.find("error") is not None:
      outcome = "failed"
    elif case.find("skipped") is not None:
      outcome = "skipped"
    else:
      outcome = "passed"
    name = case.get("name")
    cases[name] = min(outcome, cases.get(name, "passed"), key=_OUTCOMES.index)
  return cases


def _unpassed(cases: Mapping[str, str]) -> list[str]:
  """The families and model types whose coverage tests did not pass.

  Args:
    cases: The outcome of each test case of a run (`_junit_cases`).

  Returns:
    Every family (`_PARITY_TESTS`) whose parity test has no case in `cases`
    (by its name, or its name before the parameters' `[`) or a case that did
    not pass, then every model type of `family_training_test.MODEL_TYPES`
    whose case of `test_family_trains_few_steps` did not pass; empty when
    all passed.
  """
  unpassed = []
  for family, name in _PARITY_TESTS.items():
    outcomes = [s for n, s in cases.items() if n.split("[")[0] == name]
    if not outcomes or any(s != "passed" for s in outcomes):
      unpassed.append(family)
  unpassed.extend(
      model_type
      for model_type in family_training_test.MODEL_TYPES
      if cases.get(f"test_family_trains_few_steps[{model_type}]") != "passed"
  )
  return unpassed


def test_every_family_has_parity_and_training_tests():
  assert {family.name for family in families.FAMILIES} == set(_PARITY_TESTS)
  assert set(_PARITY_TESTS.values()) <= _defined_tests()
  assert {
      model_type
      for family in families.FAMILIES
      for model_type in family.model_types
  } <= set(family_training_test.MODEL_TYPES)


# A skip (importorskip, -m "not slow") is not a pass.
@pytest.mark.skipif(
    "SICE_COVERAGE_JUNIT" not in os.environ,
    reason="set SICE_COVERAGE_JUNIT to the full suite's JUnit XML",
)
def test_family_tests_passed_in_the_full_suite():
  assert _unpassed(_junit_cases(os.environ["SICE_COVERAGE_JUNIT"])) == []


def test_the_gate_needs_every_case_to_pass():
  # A family whose parity cases passed only in part, for example with every
  # left-padding case skipped, is not covered, nor one whose test never ran.
  cases = {
      name if family == "bert" else f"{name}[right]": "passed"
      for family, name in _PARITY_TESTS.items()
  }
  cases.update(
      (f"test_family_trains_few_steps[{model_type}]", "passed")
      for model_type in family_training_test.MODEL_TYPES
  )
  assert _unpassed(cases) == []
  skipped = cases | {"test_llama_matches_hf[gqa-left]": "skipped"}
  assert _unpassed(skipped) == ["llama"]
  missing = {
      n: s for n, s in cases.items() if n.split("[")[0] != "test_opt_matches_hf"
  }
  assert _unpassed(missing) == ["opt"]
  failed = cases | {"test_family_trains_few_steps[gpt_neo]": "failed"}
  assert _unpassed(failed) == ["gpt_neo"]


def test_readme_names_every_family():
  section = _tpu_section()
  assert "BACKEND=tpu" in section
  for model_type in (
      t for family in families.FAMILIES for t in family.model_types
  ):
    assert f"`{model_type}`" in section, model_type
