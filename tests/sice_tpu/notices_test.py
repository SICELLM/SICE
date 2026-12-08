# Copyright (c) 2025 Anonymous Authors
# SPDX-License-Identifier: MIT

"""The Apache-2.0 notices of the code derived from Google's Tunix stay.

SICE keeps what came from Google's Apache-2.0 code: the licence text
(`LICENSES/Apache-2.0.txt`), the notice of the five model files derived from
Google's Tunix (Google's header and a line on what SICE modified), and
`trainer.py`'s notice on its copy of Tunix's
`PeftTrainer.jit_train_and_eval_step`. A file that gains Google's notice is
added to the checks here.
"""

from __future__ import annotations

import glob
import os

_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_SICE_TPU = os.path.join(_ROOT, "experiments", "sice_tpu")
_GOOGLE = "Copyright 2025 Google LLC"
# Derived from Google's Apache-2.0 code: the five model files based on
# Google's Tunix (and trainer.py's PeftTrainer copy).
_VENDORED = ("mobilebert", "modernbert", "gpt_neo", "gpt_neox", "opt")


def _read(path: str) -> str:
  with open(path, encoding="utf-8") as f:
    return f.read()


def test_vendored_files_keep_their_apache_notice():
  for name in _VENDORED:
    head = _read(os.path.join(_SICE_TPU, f"{name}.py")).splitlines()[:15]
    assert head[0] == f"# {_GOOGLE}", name
    assert any(
        "Licensed under the Apache License, Version 2.0" in line
        for line in head
    ), name
    assert any(line.startswith("# Modified for SICE: ") for line in head), name


def test_trainer_keeps_the_tunix_notice():
  text = _read(os.path.join(_SICE_TPU, "trainer.py"))
  assert _GOOGLE in text and "(`LICENSES/Apache-2.0.txt`)" in text


def test_apache_license_text_ships():
  text = _read(os.path.join(_ROOT, "LICENSES", "Apache-2.0.txt"))
  assert text.lstrip().startswith("Apache License")
  assert "Version 2.0, January 2004" in text
  assert "END OF TERMS AND CONDITIONS" in text


def test_every_google_notice_is_listed():
  paths = glob.glob(
      os.path.join(_ROOT, "experiments", "**", "*.py"), recursive=True
  )
  found = {
      os.path.splitext(os.path.basename(path))[0]
      for path in paths
      if _GOOGLE in _read(path)
  }
  assert found == set(_VENDORED) | {"trainer"}
