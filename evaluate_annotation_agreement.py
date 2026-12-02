"""Agreement analysis for human, ICL, zero-shot, and agent-based annotations."""

import json
import math
import os
import re
from pathlib import Path

import krippendorff
import numpy as np
from sklearn.metrics import cohen_kappa_score

from repo_config import REPO_ROOT, load_config


EVALUATION_CONFIG = load_config(str(REPO_ROOT / "config" / "evaluation.yaml"))
EVAL_PATHS = EVALUATION_CONFIG["paths"]
EVAL_SETTINGS = EVALUATION_CONFIG.get("settings", {})

STAGES = {
    "stage1": [
        "01_01_2000",
    ],
    "stage2": [
        "02_01_2000",
    ],
    "stage3": [
        "03_01_2000",
    ],
}

STAGES["stage123"] = sorted(set(STAGES["stage1"]) | set(STAGES["stage2"]) | set(STAGES["stage3"]))
STAGES["stage12"] = sorted(set(STAGES["stage1"]) | set(STAGES["stage2"]))

UNIQUE_LABELS = [1, 2, 3, 4, 5, 6, 7]


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_labels_from_data(
    data,
    label_min=1,
    label_max=7,
    keep="last",
    pad_to=None,
):
    """
    Parse a JSON list of model outputs into trial/session label blocks.
    """
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list, got {type(data)}")

    session_re = re.compile(
        r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*+)?(?:\[\s*)?"
        r"trial\s*(\d+)\s*(?:[-–: ]\s*)?(expression|guess)\b.*?"
        r"(?:\]\s*)?(?:\*\*+)?\s*$"
    )
    subject_re = re.compile(
        r"(?is)"
        r"(?:^\s*[-*]?\s*)?"
        r"(?:subject|subj)\s*([^\n:]*?)\s*:\s*"
        r"label\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*"
        r"reasoning\s*=\s*(.+?)"
        r"(?=(?:^\s*[-*]?\s*(?:subject|subj)\b|^\s*(?:#{1,6}\s*)?(?:\*\*+)?(?:\[\s*)?trial\s*\d+\s*(?:[-–: ]\s*)?(?:expression|guess)\b|$))",
        re.MULTILINE,
    )
    cutoff_patterns = [
        r"(?im)^\s*Ambiguity\s*:\s*",
        r"(?im)^\s*Notes\s*:\s*",
        r"(?im)^\s*Reflection\s*:\s*",
        r"(?im)^\s*Commentary\s*:\s*",
    ]

    def _clean_text(raw):
        text = (raw or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        if not text:
            return ""
        for pattern in cutoff_patterns:
            match = re.search(pattern, text)
            if match:
                text = text[:match.start()].rstrip()
                break
        return text

    def _parse_one_row_blocks(raw_text, expected_trial_number=None):
        text = _clean_text(raw_text)
        if not text:
            return {}, {}

        matches = list(session_re.finditer(text))
        if not matches:
            return {}, {}

        expr_dict, guess_dict = {}, {}
        for index, match in enumerate(matches):
            trial_number = int(match.group(1))
            session_name = match.group(2).lower()
            if expected_trial_number is not None and trial_number != expected_trial_number:
                continue

            start = match.end()
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            segment = text[start:end]

            for subject_match in subject_re.finditer(segment):
                subj_chunk, label_str, reasoning = subject_match.groups()
                sid_digits = re.findall(r"\d+", subj_chunk or "")
                if not sid_digits:
                    continue
                sid = sid_digits[-1]

                try:
                    label = int(float(label_str))
                except Exception:
                    continue
                if label < label_min or label > label_max:
                    continue

                reasoning = (reasoning or "").strip().strip("* ").strip()
                if not reasoning:
                    continue

                key = f"{sid}_{session_name}"
                item = {"label": label, "reasoning": reasoning}
                if session_name == "expression":
                    expr_dict[key] = item
                else:
                    guess_dict[key] = item

        return expr_dict, guess_dict

    best_row_by_trial = {}
    for row in data:
        if not isinstance(row, dict):
            continue
        raw = row.get("annotation") or row.get("output") or ""
        if not isinstance(raw, str) or not raw.strip():
            continue

        trial_number = row.get("trial_number")
        try:
            trial_number = int(trial_number) if trial_number is not None else None
        except Exception:
            trial_number = None

        if trial_number is None:
            match = session_re.search(raw.replace("\r\n", "\n").replace("\r", "\n"))
            if match:
                try:
                    trial_number = int(match.group(1))
                except Exception:
                    trial_number = None
        if trial_number is None:
            continue

        if trial_number not in best_row_by_trial or keep == "last":
            best_row_by_trial[trial_number] = row

    output = []
    for trial_number in sorted(best_row_by_trial.keys()):
        row = best_row_by_trial[trial_number]
        raw = row.get("annotation") or row.get("output") or ""
        expr_dict, guess_dict = _parse_one_row_blocks(raw, expected_trial_number=trial_number)
        output.append(expr_dict)
        output.append(guess_dict)

    if pad_to is not None:
        while len(output) < pad_to:
            output.append({})

    return output


def load_labels_from_filepath(
    path,
    read_json_fn,
    label_min=1,
    label_max=7,
    keep="last",
    pad_to=None,
):
    data = read_json_fn(path)
    return load_labels_from_data(
        data,
        label_min=label_min,
        label_max=label_max,
        keep=keep,
        pad_to=pad_to,
    )


def infer_annotation_schema_from_data(data):
    """
    Infer whether a JSON file uses the human ground-truth schema or the
    model-output schema.
    """
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list, got {type(data)}")

    saw_groundtruth_fields = False
    saw_model_output_fields = False

    for row in data:
        if not isinstance(row, dict):
            continue

        if any(isinstance(row.get(key), dict) for key in ("expression", "guess")):
            saw_groundtruth_fields = True

        if any(
            isinstance(row.get(key), str) and row.get(key).strip()
            for key in ("annotation", "output")
        ):
            saw_model_output_fields = True

        if saw_groundtruth_fields and saw_model_output_fields:
            break

    if saw_groundtruth_fields:
        return "groundtruth"
    if saw_model_output_fields:
        return "model_output"

    raise ValueError(
        "Could not infer annotation schema. Expected either expression/guess "
        "blocks or annotation/output text."
    )


def infer_annotation_schema(path, read_json_fn):
    return infer_annotation_schema_from_data(read_json_fn(path))


def load_groundtruth_from_data(data):
    """
    Extract ground-truth labels from a `Common_CodeBook_*.json` file.
    """

    def is_nan_like(value):
        if value is None:
            return True
        if isinstance(value, float):
            return math.isnan(value)
        if isinstance(value, str):
            return value.strip().lower() in {"nan", "na", "", "none", "null"}
        return False

    if not isinstance(data, list):
        raise ValueError(f"Expected JSON list, got {type(data)}")

    labels_per_chunk = []
    for chunk in data:
        by_sid = {}
        for session_name in ["expression", "guess"]:
            session = chunk.get(session_name)
            if not isinstance(session, dict):
                continue

            subjects = session.get("subjects") or {}
            labels = session.get("labels") or {}
            reasons = session.get("reasoning") or {}
            prefix = "e" if session_name == "expression" else "g"

            for subj_key, subj_str in subjects.items():
                if is_nan_like(subj_str):
                    continue

                sid_digits = re.findall(r"\d+", str(subj_str))
                if not sid_digits:
                    continue
                sid = sid_digits[0]

                idx_digits = re.findall(r"\d+", subj_key)
                if not idx_digits:
                    continue
                idx = idx_digits[0]

                label_val = labels.get(f"label_{prefix}_subject_{idx}")
                reason_val = reasons.get(f"reason_{prefix}_subject_{idx}")
                if is_nan_like(label_val) or is_nan_like(reason_val):
                    continue

                try:
                    label_int = int(float(label_val))
                except Exception:
                    continue

                reasoning = str(reason_val).strip()
                if not reasoning:
                    continue

                by_sid.setdefault(sid, {})
                by_sid[sid][session_name] = {
                    "label": label_int,
                    "reasoning": reasoning,
                }

        label_dict = {}
        for sid, session_map in by_sid.items():
            for session_name, entry in session_map.items():
                label_dict[f"{sid}_{session_name}"] = {
                    "label": int(entry.get("label", 1)),
                    "reasoning": entry.get("reasoning", "none") or "none",
                }
        labels_per_chunk.append(label_dict)

    return labels_per_chunk


def load_groundtruth_from_codebook(path, read_json_fn):
    return load_groundtruth_from_data(read_json_fn(path))


def load_labels_for_evaluation(path, read_json_fn):
    schema = infer_annotation_schema(path, read_json_fn)
    if schema == "groundtruth":
        return load_groundtruth_from_codebook(path, read_json_fn)
    return load_labels_from_filepath(path, read_json_fn)


def load_labels_for_evaluation_source(source, read_json_fn):
    if "data" in source:
        data = source["data"]
        schema = source["schema"]
    else:
        data = read_json_fn(source["path"])
        schema = source.get("schema") or infer_annotation_schema_from_data(data)

    if schema == "groundtruth":
        return load_groundtruth_from_data(data)
    return load_labels_from_data(data)


def _extract_date_index_from_text(text):
    if not text:
        return None
    match = re.search(r"(\d{2}_\d{2}_\d{4})", str(text))
    return match.group(1) if match else None


def _extract_date_index_from_path(path):
    path_obj = Path(path)
    candidates = [path_obj.name, *[part for part in path_obj.parts[::-1]]]
    for candidate in candidates:
        date_index = _extract_date_index_from_text(candidate)
        if date_index:
            return date_index
    return None


def _extract_date_index_from_row(row):
    if not isinstance(row, dict):
        return None

    explicit_value = row.get("date_index")
    if explicit_value:
        return str(explicit_value)

    for key in ("source_filename", "source_file", "source_path", "filename", "file_path"):
        date_index = _extract_date_index_from_text(row.get(key))
        if date_index:
            return date_index

    return None


def _register_eval_source(source_map, date_index, source):
    if date_index in source_map:
        raise ValueError(f"Duplicate evaluation source found for date index {date_index}")
    source_map[date_index] = source


def collect_evaluation_sources(eval_input_path, read_json_fn):
    path = Path(eval_input_path)
    if path.is_file() and path.suffix == ".json":
        json_paths = [path]
    elif path.is_dir():
        json_paths = sorted(child for child in path.rglob("*.json") if child.is_file())
    else:
        raise FileNotFoundError(f"Evaluation input not found: {eval_input_path}")

    sources = {}
    skipped_items = []
    for json_path in json_paths:
        data = read_json_fn(str(json_path))
        schema = infer_annotation_schema_from_data(data)
        path_date_index = _extract_date_index_from_path(json_path)

        if path_date_index:
            _register_eval_source(
                sources,
                path_date_index,
                {"path": str(json_path), "data": data, "schema": schema},
            )
            continue

        grouped_rows = {}
        if schema == "model_output":
            for row in data:
                date_index = _extract_date_index_from_row(row)
                if date_index:
                    grouped_rows.setdefault(str(date_index), []).append(row)
                else:
                    skipped_items.append(f"{json_path.name}: row without date index metadata")

        if grouped_rows:
            for date_index, rows in grouped_rows.items():
                _register_eval_source(
                    sources,
                    date_index,
                    {"origin_path": str(json_path), "data": rows, "schema": schema},
                )
            continue

        skipped_items.append(
            f"{json_path}: no date index found in filename, folder path, or row metadata"
        )

    if not sources:
        details = "\n".join(f"- {item}" for item in skipped_items) if skipped_items else "- no alignable JSON sources found"
        raise ValueError(
            f"Could not align any evaluation data from {eval_input_path}.\n"
            "Date alignment must come from the JSON filename, parent folder name, "
            "or row-level metadata such as `date_index` or `source_filename`.\n"
            f"{details}"
        )

    return sources


def _describe_eval_source(source):
    return source.get("path") or source.get("origin_path") or "<in-memory source>"


def quadratic_weighted_kappa(y_true, y_pred, labels=None):
    return cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic")


def randolph_kappa(y1, y2, labels):
    y1 = np.asarray(y1)
    y2 = np.asarray(y2)
    if y1.shape != y2.shape:
        raise ValueError("Randolph kappa requires aligned label vectors.")
    if len(y1) == 0:
        return np.nan

    observed = np.sum(y1 == y2) / len(y1)
    expected = 1.0 / len(labels)
    if expected >= 1.0:
        return np.nan
    return (observed - expected) / (1.0 - expected)


def krippendorff_alpha_ordinal_from_vectors(labels1, labels2, allowed_labels):
    def clean(seq):
        out = []
        for value in seq:
            if value is None:
                out.append(np.nan)
                continue
            try:
                int_value = int(value)
            except Exception:
                out.append(np.nan)
                continue
            out.append(int_value if int_value in allowed_labels else np.nan)
        return out

    data = np.array([clean(labels1), clean(labels2)], dtype=float)
    valid_unit_mask = np.sum(~np.isnan(data), axis=0) >= 2
    data = data[:, valid_unit_mask]
    if data.shape[1] == 0:
        return np.nan

    value_domain = sorted({
        int(value) for value in data.flatten()
        if not (isinstance(value, float) and np.isnan(value))
    })
    if len(value_domain) <= 1:
        return np.nan

    alpha_value = krippendorff.alpha(
        reliability_data=data,
        value_domain=value_domain,
        level_of_measurement="ordinal",
    )
    return float(alpha_value)


def evaluate_all_dates(eval_path1, eval_path2, read_json_fn, stage=None):
    sources1 = collect_evaluation_sources(eval_path1, read_json_fn)
    sources2 = collect_evaluation_sources(eval_path2, read_json_fn)
    common_dates = set(sources1) & set(sources2)

    if stage is not None:
        if stage not in STAGES:
            raise ValueError(f"Unknown stage '{stage}'. Valid: {list(STAGES.keys())}")
        stage_dates = set(STAGES[stage])
        missing_from_stage = sorted(common_dates - stage_dates)
        stage_but_not_common = sorted(stage_dates - common_dates)
        if missing_from_stage:
            print(f"[Stage={stage}] In common_dates but NOT in stage:", missing_from_stage)
        if stage_but_not_common:
            print(f"[Stage={stage}] In stage but NOT in common_dates:", stage_but_not_common)
        common_dates = common_dates & stage_dates

    if not common_dates:
        raise ValueError(
            "No alignable evaluation pairs were found between the configured inputs.\n"
            f"eval_path1 dates: {sorted(sources1.keys())}\n"
            f"eval_path2 dates: {sorted(sources2.keys())}"
        )

    per_date_results = {}
    global_labels_1 = []
    global_labels_2 = []
    all_qwks = []
    all_randolphs = []

    for date in sorted(common_dates):
        source1 = sources1[date]
        source2 = sources2[date]
        labels1_trials = load_labels_for_evaluation_source(source1, read_json_fn)
        labels2_trials = load_labels_for_evaluation_source(source2, read_json_fn)

        trial_qwks = []
        trial_randolphs = []
        for idx, (labels1, labels2) in enumerate(zip(labels1_trials, labels2_trials), start=1):
            common_ids = sorted(set(labels1.keys()) & set(labels2.keys()))
            if not common_ids:
                continue

            y1 = []
            y2 = []
            for key in common_ids:
                v1 = labels1.get(key, {})
                v2 = labels2.get(key, {})
                if isinstance(v1, dict) and isinstance(v2, dict) and "label" in v1 and "label" in v2:
                    y1.append(v1["label"])
                    y2.append(v2["label"])

            if not y1 or not y2:
                print(f"  Trial {idx}: ⚠️  Missing labels, skip.")
                continue

            qwk = quadratic_weighted_kappa(y1, y2, labels=UNIQUE_LABELS)
            randolph = randolph_kappa(y1, y2, labels=UNIQUE_LABELS)
            trial_qwks.append(qwk)
            trial_randolphs.append(randolph)
            all_qwks.append(qwk)
            all_randolphs.append(randolph)
            global_labels_1.extend(y1)
            global_labels_2.extend(y2)

        per_date_results[date] = {
            "source1": _describe_eval_source(source1),
            "source2": _describe_eval_source(source2),
            "trial_qwks": trial_qwks,
            "trial_randolphs": trial_randolphs,
            "mean_qwk": float(np.nanmean(trial_qwks)) if trial_qwks else None,
            "mean_randolph": float(np.nanmean(trial_randolphs)) if trial_randolphs else None,
            "n_trials_used": len(trial_qwks),
        }

    if global_labels_1 and global_labels_2:
        overall_global_qwk = float(
            quadratic_weighted_kappa(global_labels_1, global_labels_2, labels=UNIQUE_LABELS)
        )
        overall_global_randolph = float(
            randolph_kappa(global_labels_1, global_labels_2, labels=UNIQUE_LABELS)
        )
        overall_global_alpha = krippendorff_alpha_ordinal_from_vectors(
            global_labels_1,
            global_labels_2,
            UNIQUE_LABELS,
        )
    else:
        overall_global_qwk = None
        overall_global_randolph = None
        overall_global_alpha = None

    overall = {
        "all_qwks": all_qwks,
        "all_randolphs": all_randolphs,
        "overall_mean_qwk": float(np.nanmean(all_qwks)) if all_qwks else None,
        "overall_mean_randolph": float(np.nanmean(all_randolphs)) if all_randolphs else None,
        "overall_global_qwk": overall_global_qwk,
        "overall_global_randolph": overall_global_randolph,
        "overall_global_alpha": overall_global_alpha,
        "n_trials_total": len(all_qwks),
        "dates_evaluated": sorted(per_date_results.keys()),
    }

    print("\n========== OVERALL SUMMARY ==========")
    print("Overall pooled QWK:", overall["overall_global_qwk"])
    print("Overall pooled Randolph κ:", overall["overall_global_randolph"])
    print("Krippendorff's α (ordinal, pooled):", overall["overall_global_alpha"])

    return {
        "per_date": per_date_results,
        "overall": overall,
    }


def run_default_evaluation():
    eval_path1 = EVAL_PATHS["eval_path1"]
    eval_path2 = EVAL_PATHS["eval_path2"]
    return evaluate_all_dates(
        eval_path1=eval_path1,
        eval_path2=eval_path2,
        read_json_fn=read_json,
        stage=EVAL_SETTINGS.get("stage", "stage123"),
    )


if __name__ == "__main__":
    run_default_evaluation()
