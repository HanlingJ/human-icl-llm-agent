This repository accompanies the CogSci 2026 paper:

# [Measuring Cognitive Engagement in Collaborative Discourse with an Extended ICAP Framework: Comparing Human Annotation, In-Context Learning, and Reflective LLM Agents](https://arxiv.org/abs/2607.28651)

Paper: [arXiv:2607.28651](https://arxiv.org/abs/2607.28651)

## Abstract

Collaboration supports learning and problem-solving, but its effectiveness depends on cognitive engagement during discourse. This study applies an extended 7-point ICAP framework based on the Interactive, Constructive, Active, and Passive modes to characterize variation in cognitive engagement during collaborative dialogue. Engagement was coded by trained human annotators and compared with large language model (LLM)-based labeling approaches, including in-context learning (ICL), zero-shot prompting, and reflective agents. Interrater reliability among human annotators was robust across framework refinement stages (kappa = 0.906-0.998), higher than the moderate agreement observed for ICL-based annotation (kappa = 0.541-0.609). The human-refined framework improved agreement among human annotators (delta kappa = 0.10), but produced only modest gains for ICL-based LLMs (delta kappa < 0.04). Agent-refined frameworks improved cross-model agreement but remained below the human-refined framework. These findings highlight the promise of agent-based approaches and the importance of continued interaction between theory-guided human annotation and LLM-based methods in future work.

## Repository Layout

- `run_icl_annotation.py`
  Runs API-based ICL and zero-shot annotation over the transcript files.

- `run_reflective_agent_annotation.py`
  Runs the reflective-agent workflow for iterative codebook refinement and annotation.

- `evaluate_annotation_agreement.py`
  Evaluates agreement between two annotation sources using the configured evaluation inputs.

- `config/default.yaml`
  Main runtime configuration for environment variables, transcript paths, codebook paths, output directories, cache paths, and experiment defaults.

- `config/evaluation.yaml`
  Separate configuration for evaluation inputs and evaluation stage selection.

- `repo_config.py`
  Resolves relative config paths from the repository root.

- `requirements.txt`
  Python dependencies for the scripts in this repository.

## Setup

1. Create a Python environment and install dependencies:

```bash
pip install -r requirements.txt
```

2. Export your OpenAI API key:

```bash
export OPENAI_API_KEY="your_api_key_here"
```

3. Review the config files before running experiments:

- `config/default.yaml` controls transcripts, outputs, cache locations, and experiment defaults.
- `config/evaluation.yaml` controls the two evaluation inputs and the stage subset to evaluate.

Relative paths in both config files are resolved from the repository root.

## Running

```bash
python run_icl_annotation.py
```
```bash
python run_reflective_agent_annotation.py
```
```bash
python evaluate_annotation_agreement.py
```

## Annotation Notes

`run_icl_annotation.py` uses one transcript set as the evaluation target and the remaining selected stages as the example pool. In practice, this means you should configure at least two transcripts in `config/default.yaml` when running ICL with examples.

## Data Availability

Due to data privacy protection protocols, this public repository includes only three synthetic dialogue examples rather than the full original human-participant transcripts.

The annotation pipelines assume that each transcript file and its paired human-consensus JSON file share the same basename. For example, `data/data_txt/stage_1/01_01_2000.txt` pairs with `data/human_consensus_groundtruth/01_01_2000.json`.

## Citation

If you use this code, please cite:

```bibtex
@misc{do2026measuringcognitiveengagementcollaborative,
      title={Measuring Cognitive Engagement in Collaborative Discourse with an Extended ICAP Framework: Comparing Human Annotation, In-Context Learning, and Reflective LLM Agents}, 
      author={Lan Anh Do and Hanling Jiang and Shuchin Aeron and Ayanna K. Thomas},
      year={2026},
      eprint={2607.28651},
      archivePrefix={arXiv},
      primaryClass={cs.HC},
      url={https://arxiv.org/abs/2607.28651}, 
}
```
