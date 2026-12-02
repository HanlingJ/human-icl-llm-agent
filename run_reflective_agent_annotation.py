"""Reflective LLM agent workflow for iterative ICAP codebook refinement and
annotation over collaborative discourse transcripts.

This script is a notebook-to-script conversion of the original reflective-agent
experiment workflow, cleaned for version control and command-line execution.
"""

import json
import os
import re
import textwrap
from pathlib import Path

import copy
from openai import OpenAI
from typing import Dict, List
import datetime

from repo_config import load_config

CONFIG = load_config()
PATHS = CONFIG["paths"]
AGENT_CONFIG = CONFIG["experiments"]["agent"]

models = AGENT_CONFIG["models"]
output_dir = PATHS["outputs"]["reflective_agent_individual"]
cache_dir = PATHS["cache"]["huggingface_transformers"]

txt_root = Path(PATHS["transcripts"][AGENT_CONFIG["transcript_stage"]])
json_root = PATHS["codebooks"]["human_consensus_groundtruth"]

os.environ.setdefault(CONFIG["environment"]["huggingface_home_env"], str(Path(cache_dir).parent))

if CONFIG["environment"]["openai_api_key_env"] not in os.environ:
    raise RuntimeError("Set OPENAI_API_KEY before running this script.")
client = OpenAI(api_key=os.environ[CONFIG["environment"]["openai_api_key_env"]])

def is_blank(s: str) -> bool:
    if s is None:
        return True
    stripped = s.strip().lower()
    stripped = (stripped
                .replace('"""', '')
                .replace("'''", '')
                .replace('"', '')
                .replace("'", '')
                .strip())
    return stripped == ""

def build_trial_map(json_data):
    """
    json_data: list of {trial_number, expression|guess: {...}}
    return: dict { trial_number: {"expression": {...}, "guess": {...}} }
    """
    assert isinstance(json_data, list), "Expected JSON root to be a list"

    trial_map = {}
    for entry in json_data:
        tn = entry.get("trial_number")
        if tn is None:
            continue

        trial_map.setdefault(tn, {})

        if "expression" in entry:
            trial_map[tn]["expression"] = entry["expression"]
        if "guess" in entry:
            trial_map[tn]["guess"] = entry["guess"]

    return trial_map


def extract_block(txt_content: str, trial_number: int, kind: str) -> str:
    """
    kind: 'expression' or 'guess'
    Extracts the substring after 'trial_{n}_{kind}=' until next 'trial_' or EOF.
    """
    key = f"trial_{trial_number}_{kind}="
    start = txt_content.find(key)
    if start == -1:
        return ""

    start2 = start + len(key)
    end = txt_content.find("trial_", start2)
    return txt_content[start2:end].strip() if end != -1 else txt_content[start2:].strip()


def test_prompt(filename, json_dir):
    examples = []
    count = 0

    base_filename = os.path.basename(filename).replace(".txt", "")
    json_path = os.path.join(json_dir, base_filename + ".json")

    with open(filename, "r", encoding="utf-8") as f:
        txt_content = f.read().strip().lower()

    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    trial_map = build_trial_map(raw)
    any_trial = next(iter(trial_map.values()), {})
    any_block = any_trial.get("expression") or any_trial.get("guess") or {}
    subject_info = any_block.get("subjects", {})

    subject_nums = [
        subject_info.get("subject_1", ""),
        subject_info.get("subject_2", ""),
        subject_info.get("subject_3", ""),
    ]

    for trial_number in sorted(trial_map.keys()):
        next_tn = trial_number
        next_expr_line = extract_block(txt_content, next_tn, "expression")
        next_guess_line = extract_block(txt_content, next_tn, "guess")
        if is_blank(next_expr_line) and is_blank(next_guess_line):
            print(f"  -> stop before Trial {next_tn}: next trial both empty")
            break

        expr_conv = extract_block(txt_content, trial_number, "expression")
        gue_conv = extract_block(txt_content, trial_number, "guess")

        expr = trial_map[trial_number].get("expression", {})
        gue = trial_map[trial_number].get("guess", {})

        if not expr or not gue:
            continue

        example = f"""
### Test Task{count + 1}
Subjects: {', '.join(subject_nums)}
[Trial {trial_number} - Expression]
Conversation: {expr_conv}

[Trial {trial_number} - Guess]
Conversation: {gue_conv}


""".strip()

        
        examples.append(
            {
                "trial_number": trial_number,
                "date_index": base_filename,
                "source_filename": os.path.basename(filename),
                "text": example,
            }
        )
        count += 1

    return examples
def build_prompt_test_data():
    prompt_test = {}

    for txt_path in sorted(txt_root.glob("*.txt")):
        prompt_test[txt_path.name] = test_prompt(
            str(txt_path),
            json_root,
        )

    print(len(prompt_test))
    return prompt_test

def write_json(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

def timestamp():
    return datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

# === Initialize Codebook ===
def load_initial_codebook():
    return {
        "version": "v1",
        "created": str(datetime.date.today()),
        "description": "7-point engagement Likert scale for letters-to-number game.",
        "criteria": {
            "1": "Passive: The student does not say anything.",
            "2": "Between Passive and Active: Minimal responses like 'uh-huh'.",
            "3": "Active: Agrees, repeats others, asks simple clarifications.",
            "4": "Between Active and Constructive: Adds reasoning or asks 'why'/'how'.",
            "5": "Constructive: Suggests guesses with reasoning, explains situation.",
            "6": "Between Constructive and Interactive: Two turn-taking between constructive participants.",
            "7": "Interactive: Three or more turn-taking between constructive participants."
        },
        "reflection": "Initial version."
    }

# === Initialize Codebook File If Missing ===
def initialize_codebook(base_dir: str):
    codebook_dir = os.path.join(base_dir, "codebook")
    os.makedirs(os.path.join(codebook_dir, "history"), exist_ok=True)
    codebook_path = os.path.join(codebook_dir, "current_codebook.json")
    if not os.path.exists(codebook_path):
        codebook = load_initial_codebook()
        write_json(codebook, codebook_path)
        print(f"🆕 Initialized new codebook at {codebook_path}")
    else:
        print(f"✅ Loaded existing codebook from {codebook_path}")
    return codebook_path

def query_llm(system_prompt, user_prompt, temperature=0.7, model="gpt-5.2", preview_chars=10000):
    """Wrapper for OpenAI chat completion with clear, readable debug printing."""

    print("\n" + "=" * 30)
    print("🧩  LLM CALL")
    print("=" * 30)
    print("🟦 System Prompt:")
    print(textwrap.indent(system_prompt.strip(), prefix="    "))
    print("\n🟨 User Prompt (truncated if long):")
    user_preview = (user_prompt[:preview_chars] + "...") if len(user_prompt) > preview_chars else user_prompt
    print(textwrap.indent(user_preview.strip(), prefix="    "))
    print("=" * 30)

    if model.startswith("gpt-5"):
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
        )
    else:
        print(f"using {model}")
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=temperature
        )

    content = resp.choices[0].message.content.strip()
    print("🟩 Model Output:")
    print(textwrap.indent(content, prefix="    "))
    print("=" * 30 + "\n")

    return content

def reflect_on_annotation(current_codebook, sample, annotation_output, annotations, history_dir, model="gpt-5.2", recent_codebooks=None):
    """Ask the model to analyze what could be improved; propose action-based codebook updates in JSON."""
    recent_hist = annotations[-3:] if annotations else []  # paper: three most recent labeled samples

    reflect_prompt = f"""
You are reflecting on your annotation work as a schema/codebook reviewer.

Here is the current codebook you are using:
{json.dumps(current_codebook, indent=2, ensure_ascii=False)}

Here is the current conversation you just labeled:
{sample['text']}

Your latest annotation result:
{annotation_output}

Recent annotation history for context:
{json.dumps(recent_hist, indent=2, ensure_ascii=False)}

Three most recent versions of the criteria:
{json.dumps(recent_codebooks or [current_codebook], indent=2, ensure_ascii=False)}

Goal:
Improve inter-rater agreement and reliability. Preserve conceptual continuity with prior versions.

Task:
1) Identify weaknesses/ambiguities/inconsistencies in the current codebook that could reduce agreement.
2) If updates are needed, propose changes as explicit ACTIONS (modify/add/merge/delete/rename).
3) For each proposed change, include:
   - a concise rationale
   - at least one concrete example (refer to the sample above and/or recent history)

Allowed actions:
- modify: refine an existing scale definition
  fields: action="modify", scale, definition, examples
- add: introduce a new scale level
  fields: action="add", new_scale, definition, examples
- merge: merge multiple scales into a target scale
  fields: action="merge", scales, target_scale, definition, delete_sources (true/false), examples
- delete: remove a scale entirely (rare; justify strongly)
  fields: action="delete", scale, reason
- rename: reindex a scale (e.g., shifting numbers) or rename keys
  fields: action="rename", from_scale, to_scale, definition(optional), examples

IMPORTANT CONSTRAINTS:
- If you propose add/merge/delete/rename, explain the tradeoff and why it improves reliability.
- Output MUST be valid JSON. Do NOT wrap in markdown or code fences. No trailing comments.

Output strictly in JSON with this structure:
{{
  "update_needed": true/false,
  "expected_changes": [
    {{
      "action": "modify|add|merge|delete|rename",
      "...": "fields required by the chosen action",
      "examples": "<string>"
    }}
  ],
  "summary": "<string>",
  "reason": "<string>",
  "consistency_notes": "<string>"
}}
""".strip()

    reflection_raw = query_llm("You are an annotation schema reviewer.", reflect_prompt, model=model)

    cleaned = reflection_raw.strip()
    cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = cleaned.strip()

    try:
        reflection_json = json.loads(cleaned)
    except Exception as e:
        error_file = os.path.join(history_dir, f"reflection_parse_error_{timestamp()}.json")
        write_json({"error": str(e), "raw_output": reflection_raw, "cleaned": cleaned}, error_file)
        print(f"⚠️ Could not parse reflection JSON → {error_file}")
        reflection_json = {"update_needed": False, "reason": "parse_error", "raw_output_saved": error_file}

    if not isinstance(reflection_json, dict):
        reflection_json = {"update_needed": False, "reason": "invalid_json_type"}
    reflection_json.setdefault("update_needed", False)
    reflection_json.setdefault("expected_changes", [])
    reflection_json.setdefault("summary", "")
    reflection_json.setdefault("reason", "")
    reflection_json.setdefault("consistency_notes", "")

    return reflection_json


def update_codebook(current_codebook, reflection_json, history_dir, codebook_path, version_count):
    """
    Apply reflection JSON to the codebook and save a new version.

    Supports actions:
      - modify: update definition of an existing scale
      - add: add a new scale (with definition)
      - merge: merge multiple scales into a target scale, optionally delete merged sources
      - delete: remove a scale
      - rename: rename/reindex a scale key

    Backward-compatible:
      - If an item has {scale/level, modification/description} without 'action', it's treated as 'modify'.
    """
    def _as_scale_key(x):
        if x is None:
            return None
        return str(x).strip()

    def _ensure_dir(p):
        os.makedirs(p, exist_ok=True)

    def _snapshot(codebook_obj):
        return copy.deepcopy(codebook_obj.get("criteria", {}))

    def _diff(old_criteria, new_criteria):
        diff_summary = []
        old_keys = set(old_criteria.keys())
        new_keys = set(new_criteria.keys())

        for k in sorted(new_keys - old_keys, key=lambda z: (len(z), z)):
            diff_summary.append({"scale": k, "change": "added", "before": "", "after": new_criteria.get(k, "")})

        for k in sorted(old_keys - new_keys, key=lambda z: (len(z), z)):
            diff_summary.append({"scale": k, "change": "deleted", "before": old_criteria.get(k, ""), "after": ""})

        for k in sorted(old_keys & new_keys, key=lambda z: (len(z), z)):
            if old_criteria.get(k, "") != new_criteria.get(k, ""):
                diff_summary.append({"scale": k, "change": "modified", "before": old_criteria.get(k, ""), "after": new_criteria.get(k, "")})

        return diff_summary

    def _sorted_criteria(criteria):
        def key_fn(k):
            try:
                return (0, int(k))
            except Exception:
                return (1, k)
        return {k: criteria[k] for k in sorted(criteria.keys(), key=key_fn)}

    _ensure_dir(history_dir)
    old_criteria = _snapshot(current_codebook)
    criteria = copy.deepcopy(current_codebook.get("criteria", {}))
    changes = reflection_json.get("expected_changes", []) or []

    normalized_changes = []
    for ch in changes:
        if not isinstance(ch, dict):
            continue

        action = (ch.get("action") or "").strip().lower()

        if not action:
            scale = _as_scale_key(ch.get("scale") or ch.get("level"))
            mod = ch.get("modification") or ch.get("description")
            if scale and mod:
                normalized_changes.append({"action": "modify", "scale": scale, "definition": mod})
            continue

        if action == "modify":
            scale = _as_scale_key(ch.get("scale") or ch.get("level"))
            definition = ch.get("definition") or ch.get("modification") or ch.get("description")
            if scale and definition:
                normalized_changes.append({"action": "modify", "scale": scale, "definition": definition})

        elif action == "add":
            new_scale = _as_scale_key(ch.get("new_scale") or ch.get("scale"))
            definition = ch.get("definition")
            if new_scale and definition:
                normalized_changes.append({"action": "add", "scale": new_scale, "definition": definition})

        elif action == "delete":
            scale = _as_scale_key(ch.get("scale"))
            if scale:
                normalized_changes.append({"action": "delete", "scale": scale})

        elif action == "rename":
            from_scale = _as_scale_key(ch.get("from_scale"))
            to_scale = _as_scale_key(ch.get("to_scale"))
            definition = ch.get("definition")
            if from_scale and to_scale:
                normalized_changes.append({
                    "action": "rename",
                    "from_scale": from_scale,
                    "to_scale": to_scale,
                    "definition": definition
                })

        elif action == "merge":
            scales = ch.get("scales") or ch.get("sources") or []
            scales = [_as_scale_key(s) for s in scales if _as_scale_key(s)]
            target = _as_scale_key(ch.get("target_scale") or ch.get("target"))
            definition = ch.get("definition")
            delete_sources = ch.get("delete_sources", True)
            if scales and target:
                normalized_changes.append({
                    "action": "merge",
                    "scales": scales,
                    "target_scale": target,
                    "definition": definition,
                    "delete_sources": bool(delete_sources)
                })

    for ch in normalized_changes:
        action = ch["action"]

        if action == "modify":
            s = ch["scale"]
            if s not in criteria:
                criteria[s] = ch["definition"]
            else:
                criteria[s] = ch["definition"]

        elif action == "add":
            s = ch["scale"]
            if s in criteria:
                criteria[s] = ch["definition"]
            else:
                criteria[s] = ch["definition"]

        elif action == "delete":
            s = ch["scale"]
            if s in criteria:
                del criteria[s]

        elif action == "rename":
            f = ch["from_scale"]
            t = ch["to_scale"]
            if f in criteria:
                if t in criteria and t != f:
                    raise ValueError(f"Rename collision: target scale '{t}' already exists.")
                definition = ch.get("definition")
                criteria[t] = definition if definition is not None else criteria[f]
                if t != f:
                    del criteria[f]

        elif action == "merge":
            sources = ch["scales"]
            target = ch["target_scale"]
            merged_def = ch.get("definition")

            if merged_def is None:
                pieces = []
                for s in sources:
                    if s in criteria:
                        pieces.append(f"[Scale {s}] {criteria[s]}")
                if target in criteria and target not in sources:
                    pieces.insert(0, f"[Scale {target}] {criteria[target]}")
                merged_def = " ".join(pieces).strip() if pieces else ""

            criteria[target] = merged_def

            if ch.get("delete_sources", True):
                for s in sources:
                    if s != target and s in criteria:
                        del criteria[s]

    criteria = _sorted_criteria(criteria)
    version_count += 1
    new_version = f"v{version_count}"
    diff_summary = _diff(old_criteria, criteria)
    hist_path = os.path.join(history_dir, f"{current_codebook.get('version','v0')}_{timestamp()}.json")
    write_json(current_codebook, hist_path)

    current_codebook["criteria"] = criteria
    current_codebook["version"] = new_version
    current_codebook["last_updated"] = str(datetime.date.today())
    current_codebook["reflection"] = reflection_json.get("reason", "")
    current_codebook["summary"] = reflection_json.get("summary", "")
    current_codebook["diff_summary"] = diff_summary

    version_file = os.path.join(history_dir, f"{new_version}_{timestamp()}.json")
    write_json({
        "version": new_version,
        "criteria": criteria,
        "reflection": current_codebook["reflection"],
        "summary": current_codebook["summary"],
        "diff_summary": diff_summary
    }, version_file)

    write_json(current_codebook, codebook_path)

    print(f"📘 Codebook updated → {new_version}")
    if diff_summary:
        for d in diff_summary:
            print(f"  Scale {d['scale']} ({d['change']}):\n    BEFORE: {d['before']}\n    AFTER:  {d['after']}\n")

    return current_codebook, version_count

def adaptive_annotation_agent(base_dir: str, data: List[Dict], model: str):
    codebook_path = initialize_codebook(base_dir)
    history_dir = os.path.join(base_dir, f"codebook/history_{model}")
    ann_path = os.path.join(base_dir, f"annotations/annotated_data_{model}.json")
    annotations = []
    current_codebook = load_initial_codebook()
    version_count = int(current_codebook["version"][1:])
    # Paper: short-term memory of the three most recent criteria versions.
    recent_codebooks = [copy.deepcopy(current_codebook)]
    prompt_items = list(data.items())

    for video_index in range(len(prompt_items)):
        filename, trials = prompt_items[video_index]
        video_id = video_index + 1
        trial_index = 0

        for sample in trials:
            trial_index += 1
            system_prompt = (
"""
                "You are an expert annotator labeling student engagement using a criteria provide below. "
                "You can refre to the instruction for reliability, "
                "but you must clearly explain why. Always preserve consistency with past versions.
"""
                f"You will be provided group conversations one trial at a time. "
                f"This is group {video_id} ({filename}), trial {trial_index}."
            )

            user_prompt = f"""
    Current criteria:
    {json.dumps(current_codebook, indent=2, ensure_ascii=False)}

    Three most recent criteria versions (context):
    {json.dumps(recent_codebooks, indent=2, ensure_ascii=False)}
    
    Recent annotations (context):
    {json.dumps(annotations[-3:], indent=2, ensure_ascii=False)}
    
    Conversation to label:
    {sample['text']}
    
    For each subject:
    1. Assign a Likert score refer to your criteria.
    2. Provide short reasoning.
    3. Summarize if you found any ambiguity in the criteria.
    4. Output your anotation follow the format:
    Trial n expression
    subject_1(Subject ID): label=x, reasoning=one line
    subject_2(Subject ID): label=x, reasoning=one line
    subject_3(Subject ID): label=x, reasoning=one line
    Trial n guess
    subject_1(Subject ID): label=x, reasoning=one line
    subject_2(Subject ID): label=x, reasoning=one line
    subject_3(Subject ID): label=x, reasoning=one line
    
    """
            annotation_output = query_llm(system_prompt, user_prompt, model=model)
            annotations.append({
                "date_index": sample["date_index"],
                "source_filename": sample["source_filename"],
                "trial_number": sample["trial_number"],
                "timestamp": timestamp(),
                "annotation": annotation_output
            })
            write_json(annotations, ann_path)

            reflection_json = reflect_on_annotation(current_codebook, sample, annotation_output, annotations, history_dir, model=model, recent_codebooks=recent_codebooks)
            if reflection_json.get("update_needed"):
                current_codebook, version_count = update_codebook(
                    current_codebook, reflection_json, history_dir, codebook_path, version_count
                )
                recent_codebooks = (recent_codebooks + [copy.deepcopy(current_codebook)])[-3:]
            else:
                print(f"ℹ️ Reflection decided no update needed for Trial {sample['trial_number']}")

    print(f"✅ {len(data)} trials processed. Final version {current_codebook['version']}")
    return annotations, current_codebook


def main():
    prompt_test = build_prompt_test_data()
    for model in models:
        adaptive_annotation_agent(
            base_dir=output_dir,
            data=prompt_test,
            model=model,
        )


if __name__ == "__main__":
    main()
