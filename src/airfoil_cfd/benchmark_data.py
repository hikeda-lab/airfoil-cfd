"""ベンチマーク（benchmarks/<name>/）の条件 YAML と表・図の CSV を読む。

CSV は先頭の '#' 行をコメントとして読み飛ばし、数値に読める列は float にする。
YAML の各値は {value, unit, status, note} の形。value(...) で値だけを取り出す。
"""
from __future__ import annotations

import csv
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2] / "benchmarks"


def bench_dir(name: str) -> Path:
    return ROOT / name


def load_conditions(name: str) -> dict:
    return yaml.safe_load((bench_dir(name) / "conditions.yaml").read_text())


def value(entry):
    """{value: x, ...} なら x、それ以外はそのまま。"""
    return entry["value"] if isinstance(entry, dict) and "value" in entry else entry


def read_table(name: str, relpath: str) -> list[dict]:
    lines = [l for l in (bench_dir(name) / relpath).read_text().splitlines() if l.strip() and not l.startswith("#")]
    rows = []
    for r in csv.DictReader(lines):
        out = {}
        for k, v in r.items():
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
        rows.append(out)
    return rows
