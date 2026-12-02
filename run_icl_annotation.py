"""
API-backed ICL and zero-shot annotation workflow for the CogSci 2026 paper:
"Measuring Cognitive Engagement in Collaborative Discourse with an
Extended ICAP Framework: Comparing Human Annotation, In-Context Learning,
and Reflective LLM Agents".

The script preserves the original experiment logic while clarifying the
paper-facing purpose of the configuration and removing inline API secrets.
"""

import json
import os
import random
import re

from openai import OpenAI

from repo_config import load_config


CONFIG = load_config()
ENV_CONFIG = CONFIG["environment"]
PATHS = CONFIG["paths"]
ICL_CONFIG = CONFIG["experiments"]["icl"]


def build_openai_client():
    api_key_env = ENV_CONFIG["openai_api_key_env"]
    api_key = os.getenv(api_key_env)
    if not api_key:
        raise RuntimeError(
            f"{api_key_env} is not set. Export your API key in the environment "
            "before running API-based annotation experiments."
        )
    return OpenAI(api_key=api_key)


client = build_openai_client()


n_runs = ICL_CONFIG["n_runs"]
n_examples = ICL_CONFIG["n_examples"]

TXT_DIRs = [PATHS["transcripts"][stage] for stage in ICL_CONFIG["transcript_stages"]]

codebook_reviewed_path = PATHS["codebooks"]["human_consensus_groundtruth"]
OUT_ROOT = PATHS["outputs"]["icl_zero_shot"]
json_dir = codebook_reviewed_path

criteria_versions = ICL_CONFIG["criteria_versions"]

models = ICL_CONFIG["models"]


def clean_subject_name(subject_str):
    match = re.match(r'\d+', subject_str)
    return match.group(0) if match else subject_str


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


def example_prompt(filename, json_dir):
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
    
    subject_clean = [clean_subject_name(s) for s in subject_nums]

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

        expr_labels = expr.get("labels", {})
        expr_reasons = expr.get("reasoning", {})
        gue_labels = gue.get("labels", {})
        gue_reasons = gue.get("reasoning", {})

        example = f"""
### Example {count + 1}
[Trial {trial_number} - Expression]
Conversation: {expr_conv}
Labels and Reasoning:
- {subject_clean[0]}: {expr_labels.get("label_e_subject_1","")}, {expr_reasons.get("reason_e_subject_1","")}
- {subject_clean[1]}: {expr_labels.get("label_e_subject_2","")}, {expr_reasons.get("reason_e_subject_2","")}
- {subject_clean[2]}: {expr_labels.get("label_e_subject_3","")}, {expr_reasons.get("reason_e_subject_3","")}

[Trial {trial_number} - Guess]
Conversation: {gue_conv}
Labels and Reasoning:
- {subject_clean[0]}: {gue_labels.get("label_g_subject_1","")}, {gue_reasons.get("reason_g_subject_1","")}
- {subject_clean[1]}: {gue_labels.get("label_g_subject_2","")}, {gue_reasons.get("reason_g_subject_2","")}
- {subject_clean[2]}: {gue_labels.get("label_g_subject_3","")}, {gue_reasons.get("reason_g_subject_3","")}
""".strip()

        examples.append({"trial_number": trial_number, "text": example})
        count += 1

    return examples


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
    subject_clean = [clean_subject_name(s) for s in subject_nums]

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

        examples.append({"trial_number": trial_number, "text": example})
        count += 1

    return examples


def load_7pt_scale(category="Cri-V2"):
    # Paper names: Cri-V1 (Appendix D, Version 1) and Cri-V2 (Version 2); old names kept as aliases.
    category = {"Cri-V1": "version_0", "Cri-V2": "version_1"}.get(category, category)
    """
    Generates a detailed prompt explaining the 7-point Likert scale used to evaluate student engagement 
    in the letters-to-number game based on observed behaviors.
    """
    intro = """You will be given a classification task involving student engagement in a group discussion while playing the letters-to-number game.
Your goal is to analyze each conversation and, for each subject, assign a 7-point Likert scale score and provide a brief reasoning based on their statements.

Please follow these rules:
    ·For each **Subject**, assign a Likert scale score (1-7) and provide a concise reasoning for your choice. 
    ·Follow the structure in the example.
    ·Only provide labels and reasoning for trial(s) shown in TASK. **Do not** make up or add any trial that are not included.\n\n
"""
    if category=="version_0":
        prompt_details = """
    **Engagement Scale Description**  
        Scale 1 (Passive): 
            - The student does not say anything.,
        Scale 2 (Between Passive and Active): 
            - Minimal responses like 'uh-huh'.",
        Scale 3 (Active): 
            - Agrees, repeats others, asks simple clarifications.
        Scale 4 (Between Active and Constructive): 
            - Adds reasoning or asks 'why'/'how'.",
        Scale 5 (Constructive): 
            - Suggests guesses with reasoning, explains situation.",
        Scale 6 (Between Constructive and Interactive): 
            - Two turn-taking between constructive participants.",
        Scale 7 (Interactive): 
            - Three or more turn-taking between constructive participants."
    """
    if category=="version_1":
        prompt_details = """
        Scale 1 (Passive):
        - Not saying anything.
        Scale 2 (Between Passive and Active):  
        - Has a minimal response, such as "uh-huh."  
        Scale 3 (Active):  
        - Agreed and/or repeated what others said.  
        - Asked simple questions for basic clarification (e.g., "What did you just say?" or whether they could divide the letters).  
        - Simple correction (e.g., when all members agreed that C was 6, but the host mistakenly entered 7, and someone corrected her).  
        - Expressions and guesses based on others' suggestions and kept track of the group's progress by taking notes, without contributing new information beyond what others already knew.  
        Scale 4 (Between Active and Constructive):  
        - Agreed and added their own reasoning.  
        - Asked advanced questions that led to constructive information, such as "how" and "why" types.  
        - Provided some new input (e.g., an alternative expression; or says the expression should go up to J) but did not elaborate the reasoning.  
        - Attempted to provide new input, but failed to complete their reasoning.  
        - Disagreed without elaborating the reasoning.  
        Scale 5 (Constructive):  
        - Suggested a new expression or guess with reasoning (or implicitly conveys reasoning that is understood by members). This includes suggestions such as making a random guess.  
        - Answered questions.  
        - Explained or summarized the situation to a member.  
        - Identified possible values or ruled out impossible values for a specific letter or number.  
        - Disagreed with reasoning.  
        Scale 6 (Between Constructive and Interactive):  
        - Two turn-taking between two constructive participants.  
        Scale 7 (Interactive):  
        - Three or more turn-taking between two constructive participants.
    """
    if category=="Initial_ICAP":

        prompt_details = """
    **Engagement Level Description**  
        Level 1 Passive (P): Students receive information without producing output, such as listening to a lecture or reading.

        Level 2 Active (A): Students manipulate learning materials, such as highlighting, taking notes, or repeating information.

        Level 3 Constructive (C): Students produce output beyond what was presented, such as generating questions, drawing maps, or self-explaining.

        Level 4 Interactive (I): Students engage in dialogue, argue, or co-construct knowledge with peers.
                """

    prompt = intro + "\n" + prompt_details
    return prompt

def to_text_block(data, n=None):
    """Turn example_prompt/test_prompt output into one readable string."""
    if isinstance(data, str):
        return data
    if isinstance(data, list):
        items = data[:n] if n is not None else data
        if items and isinstance(items[0], dict) and "text" in items[0]:
            return "\n\n".join(item.get("text", "") for item in items)
        return "\n\n".join(str(x) for x in items)
    return str(data)

def load_train_test_prompt(prompt_example, prompt_test, examples_numbers, test_numbers):
    train_intro = """
**Examples**
"""
    if examples_numbers == 0:
        train_intro = " "
    train_data = to_text_block(prompt_example, examples_numbers)
    test_data = to_text_block(prompt_test, test_numbers)
    test_intro = """
**Your Task**

Please follow these rules:
· For each **Subject**, assign a Likert scale score (1-7) and provide a concise reasoning for your choice. 
· Follow the structure in the example.
· Only provide labels and reasoning for trial(s) shown in TASK. **Do not** make up or add any trial that are not included.

"""

    output_constraints = """
For each subject:
1. Assign a Likert score refer to your criteria.
2. Provide short reasoning.
3. Output your anotation follow the format:
Trial n expression
subject_1(Subject ID): label=x, reasoning=one line
subject_2(Subject ID): label=x, reasoning=one line
subject_3(Subject ID): label=x, reasoning=one line
Trial n guess
subject_1(Subject ID): label=x, reasoning=one line
subject_2(Subject ID): label=x, reasoning=one line
subject_3(Subject ID): label=x, reasoning=one line

Again, only provide labels and reasoning for trial(s) shown in TASK. **Do not** make up or add any trial that are not included.

"""

    prompt = train_intro + train_data + "\n\n" + test_intro + test_data + output_constraints

    return prompt


def generate_text(prompt,model):
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content



def collect_txt_paths(txt_dirs):
    all_paths = []
    for d in txt_dirs:
        if not os.path.isdir(d):
            print(f"[WARN] TXT_DIR not found: {d}")
            continue
        for f in os.listdir(d):
            if f.endswith(".txt"):
                all_paths.append(os.path.join(d, f))
    return sorted(all_paths)

def sanitize_filename(s: str) -> str:
    return "".join(c if c.isalnum() or c in "._-+" else "_" for c in s)

def main():
    all_txt_paths = collect_txt_paths(TXT_DIRs)

    for criteria in criteria_versions:
        print(f"[{criteria}] Found {len(all_txt_paths)} txt files.")
        intro_prompt = load_7pt_scale(criteria)

        for n_example in n_examples:
            icl_tag = "ICL" if n_example > 0 else "Zeroshot"

            for test_idx, test_path in enumerate(all_txt_paths, start=1):
                test_base = os.path.splitext(os.path.basename(test_path))[0]
                trials = test_prompt(test_path, json_dir)
                if not trials:
                    print(f"  -> no trials parsed, skip: {test_base}")
                    continue

                example_candidates = [path for path in all_txt_paths if path != test_path]
                if not example_candidates:
                    print(f"[{test_idx}] No candidate example for test={test_base}, skip.")
                    continue

                ex_path = random.choice(example_candidates)
                ex_base = os.path.splitext(os.path.basename(ex_path))[0]
                example_trials = example_prompt(ex_path, json_dir)
                if not example_trials:
                    print(f"[{test_idx}] Example file parsed empty: {ex_base}, skip test={test_base}.")
                    continue

                num_example = 0 if icl_tag == "Zeroshot" else len(example_trials)
                print(
                    f"[{test_idx}/{len(all_txt_paths)}] TEST={test_base} | "
                    f"EXAMPLE={ex_base} | n_example={n_example} | n_test=1"
                )

                file_results_by_model = {
                    model: {run_id: [] for run_id in range(1, n_runs + 1)}
                    for model in models
                }

                for trial_item in trials:
                    trial_number = trial_item["trial_number"]
                    prompt = intro_prompt + load_train_test_prompt(
                        example_trials,
                        [trial_item],
                        num_example,
                        1,
                    )
                    print("prompt:", prompt)

                    for model in models:
                        for run_id in range(1, n_runs + 1):
                            output = generate_text(prompt, model=model)
                            file_results_by_model[model][run_id].append({
                                "n_example": num_example,
                                "trial_number": trial_number,
                                "run_id": run_id,
                                "output": (output or "").strip(),
                            })

                for model in models:
                    for run_id in range(1, n_runs + 1):
                        out_dir = os.path.join(OUT_ROOT, criteria, icl_tag, model)
                        os.makedirs(out_dir, exist_ok=True)
                        out_name = sanitize_filename(
                            f"{test_base}_{criteria}_ex{ex_base}_run{run_id}.json"
                        )
                        out_path = os.path.join(out_dir, out_name)
                        rows = file_results_by_model[model][run_id]
                        with open(out_path, "w", encoding="utf-8") as f:
                            json.dump(rows, f, ensure_ascii=False, indent=2)
                        print(f"✅ Saved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
