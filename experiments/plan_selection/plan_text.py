"""Plan serialisation for the steering harness.

sice_text(plan_root, argsP) reproduces byte-for-byte the text utilsLLM.read_json_and_clean
feeds the LLM for a PostgreSQL plan (utilsLLM.py: _extract_root -> _clean_node ->
json.dumps, with fields_to_remove = sice_lib.get_fields_to_remove(argsP.removed_fields)
and the 'runtime' category always stripped inside _clean_node).

tree(plan_root) gives feature_extractor.traversePlan a DEEP COPY of the root, because
traversePlan writes child['parent'] into the dict and downstream featurizers mutate
TreeNodes; every model must build its own trees from the pristine EXPLAIN-only dict.
"""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from . import config

_RESOLVED: Dict[Tuple[str, Optional[str]], Tuple[Set[str], dict]] = {}


def _imports():
    config.setup_sys_path()
    import utilsLLM  # noqa: F401  (imports sice_lib too)
    return utilsLLM


def cleaning_spec(argsP=None) -> Tuple[Set[str], dict]:
    """(fields_to_remove, field_categories) exactly as read_json_and_clean derives them
    (utilsLLM.py:2611-2627): db from argsP.db, categories from argsP.removed_fields."""
    db = getattr(argsP, "db", "postgres") if argsP is not None else "postgres"
    removed = getattr(argsP, "removed_fields", None) if argsP is not None else None
    key = (db, removed)
    if key not in _RESOLVED:
        utilsLLM = _imports()
        field_cats = utilsLLM._get_field_categories(db)
        fields_fn = utilsLLM._get_fields_to_remove_fn(db)
        fields_to_remove: Set[str] = set()
        if removed:
            cats = [c.strip() for c in removed.split(",")]
            fields_to_remove = fields_fn(cats)
        _RESOLVED[key] = (fields_to_remove, field_cats)
    return _RESOLVED[key]


def clean_root(plan_root: Any, argsP=None) -> dict:
    """_clean_node(_extract_root(plan_root)) -- new dicts, input untouched."""
    utilsLLM = _imports()
    fields_to_remove, field_cats = cleaning_spec(argsP)
    root = utilsLLM._extract_root(plan_root)
    return utilsLLM._clean_node(root, fields_to_remove, field_cats)


def sice_text(plan_root: Any, argsP=None) -> str:
    """The LLM input text for one plan (identical to utilsLLM.read_json_and_clean)."""
    return json.dumps(clean_root(plan_root, argsP))


def sice_texts(plan_roots: Iterable[Any], argsP=None) -> List[str]:
    return [sice_text(p, argsP) for p in plan_roots]


def tree(plan_root: Any):
    """feature_extractor.TreeNode tree over a deep copy of the EXPLAIN-only root."""
    config.setup_sys_path()
    import feature_extractor
    root = plan_root[0] if isinstance(plan_root, list) and plan_root else plan_root
    return feature_extractor.traversePlan(copy.deepcopy(root))


def runtime_fields(argsP=None) -> Set[str]:
    return set(cleaning_spec(argsP)[1]["runtime"])


def all_keys(obj: Any, acc: Set[str] = None) -> Set[str]:
    """Every dict key anywhere in a (cleaned or raw) plan tree."""
    acc = set() if acc is None else acc
    if isinstance(obj, dict):
        for k, v in obj.items():
            acc.add(k)
            all_keys(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            all_keys(v, acc)
    return acc


def surviving_keys(plan_root: Any, analyzed_root: Any, argsP=None) -> Set[str]:
    """Keys that survive cleaning in the ANALYZE plan but do not exist in the cleaned
    EXPLAIN-only plan of the same arm (i.e. runtime-only keys _clean_node misses)."""
    a = all_keys(clean_root(plan_root, argsP))
    b = all_keys(clean_root(analyzed_root, argsP))
    return b - a


def strip_keys(obj: Any, keys: Set[str]) -> Any:
    if isinstance(obj, dict):
        return {k: strip_keys(v, keys) for k, v in obj.items() if k not in keys}
    if isinstance(obj, list):
        return [strip_keys(v, keys) for v in obj]
    return obj
