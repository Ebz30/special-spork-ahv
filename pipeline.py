import json
from typing import Any

import pandas as pd

from cleaning import (
    clean_strings,
    convert_column_type,
    drop_missing,
    fill_missing,
    normalize_minmax,
    normalize_zscore,
)


PipelineStep = dict[str, Any]


SUPPORTED_ACTIONS = {
    "clean_strings",
    "fill_missing",
    "drop_missing",
    "normalize",
    "convert_type",
    "filter_numeric",
    "filter_text",
    "sort",
}


def append_step(steps: list[PipelineStep], action: str, params: dict[str, Any]) -> list[PipelineStep]:
    if action not in SUPPORTED_ACTIONS:
        raise ValueError(f"Unsupported pipeline action: {action}")
    return [*steps, {"action": action, "params": params}]


def apply_step(df: pd.DataFrame, step: PipelineStep) -> pd.DataFrame:
    action = step.get("action")
    params = step.get("params", {})

    if action == "clean_strings":
        out = df.copy()
        cols = params.get("columns") or list(out.select_dtypes(include=["object"]).columns)
        for col in cols:
            if col in out.columns:
                out[col] = clean_strings(out[col])
        return out

    if action == "fill_missing":
        return fill_missing(
            df,
            strategy=params.get("strategy", "mean"),
            columns=params.get("columns"),
            value=params.get("value"),
        )

    if action == "drop_missing":
        return drop_missing(df, threshold=float(params.get("threshold", 0.5)))

    if action == "normalize":
        strategy = params.get("strategy", "min-max")
        cols = params.get("columns")
        if strategy == "z-score":
            return normalize_zscore(df, columns=cols)
        return normalize_minmax(df, columns=cols)

    if action == "convert_type":
        return convert_column_type(df, params["column"], params.get("target", "string"))

    if action == "filter_numeric":
        col = params["column"]
        op = params.get("operator", "==")
        value = float(params.get("value", 0))
        if op == ">":
            return df[df[col] > value]
        if op == ">=":
            return df[df[col] >= value]
        if op == "<":
            return df[df[col] < value]
        if op == "<=":
            return df[df[col] <= value]
        return df[df[col] == value]

    if action == "filter_text":
        col = params["column"]
        text = str(params.get("contains", ""))
        return df[df[col].astype(str).str.contains(text, case=False, na=False)]

    if action == "sort":
        return df.sort_values(by=params["column"], ascending=bool(params.get("ascending", True)))

    raise ValueError(f"Unsupported pipeline action: {action}")


def run_pipeline(df: pd.DataFrame, steps: list[PipelineStep]) -> pd.DataFrame:
    out = df.copy()
    for step in steps:
        out = apply_step(out, step)
    return out


def steps_to_json(steps: list[PipelineStep]) -> bytes:
    return json.dumps(steps, indent=2).encode("utf-8")


def steps_from_json(raw: bytes) -> list[PipelineStep]:
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Pipeline JSON must be a list of steps")
    for step in payload:
        if not isinstance(step, dict) or "action" not in step:
            raise ValueError("Invalid step format")
        if step["action"] not in SUPPORTED_ACTIONS:
            raise ValueError(f"Unsupported action: {step['action']}")
    return payload
