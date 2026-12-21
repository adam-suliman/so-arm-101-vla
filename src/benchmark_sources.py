"""Совместимость зафиксированных экспериментов с опубликованной редакцией кода."""

from functools import cache
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@cache
def _source_pairs():
    return json.loads((ROOT / "configs/benchmark_sources.json").read_bytes())


def _original_hash(name, actual):
    """Пара хешей относится только к конкретной редакции исходника в этом выпуске."""
    if name.endswith(".py"):
        pair = _source_pairs().get(name)
        if pair and actual == pair["release"]:
            return pair["benchmark"]
    return actual


def matches_source(name, actual, expected):
    """Сравнить текущий файл с записью из нового или исходного эксперимента."""
    return actual == expected or _original_hash(name, actual) == expected


def matches_files(actual, expected):
    return actual.keys() == expected.keys() and all(
        matches_source(name, sha, expected[name]) for name, sha in actual.items()
    )


def matches_fingerprint(actual, expected):
    """Некоторые архивные протоколы содержат только хеш полного словаря."""
    from src.simv4_cases import fingerprint

    if fingerprint(actual) == expected:
        return True
    original = {name: _original_hash(name, sha) for name, sha in actual.items()}
    return fingerprint(original) == expected


def matches_kinematics(actual, expected):
    """В калибровке записана упорядоченная пара SHA-256 исходника и сцены USD."""
    return (
        len(actual) == len(expected) == 2
        and matches_source("scripts/so101_kinematics.py", actual[0], expected[0])
        and actual[1] == expected[1]
    )
