"""JSONL and timing summaries shared by the offline profiling tools."""

import json
from pathlib import Path

import numpy as np


def read_rows(path):
    """读取 JSONL 日志为字典列表。"""
    rows = []
    if Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # A live process may be appending its last line.
    return rows


def stats(values):
    """计算均值/分位数/最大最小值等统计量。"""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(samples=0)
    return dict(
        samples=len(values),
        mean_ms=float(values.mean()),
        p50_ms=float(np.median(values)),
        p95_ms=float(np.percentile(values, 95)),
        max_ms=float(values.max()),
    )


def get(row, key):
    """按点号路径读取嵌套字典字段。"""
    for part in key.split("."):
        if not isinstance(row, dict):
            return None
        row = row.get(part)
    return row


def summarize(rows, keys, scale=1.0):
    """对多行日志的指定字段做统计汇总。"""
    return {
        key: stats([get(row, key) * scale for row in rows if isinstance(get(row, key), (int, float))])
        for key in keys
    }
