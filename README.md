# RAT-Bench-Eco

Extends RAT-Bench with a realistic-level evaluation track: three conversational cases (cross-turn identifier reconstruction, ASR/disfluency rendering, distributed referential inference), attacked by GPT-4.1 and Gemini 2.5 Pro, across eight anonymization conditions (No-Anonymization, Presidio, Scrubadub, TEM, and four LLM-anonymizer configurations).

Our [benchmark dataset]((https://huggingface.co/datasets/Pradeep-Ganesh-Srinivasan/rat-bench-eco)) is accessible too.
# Installation


### Set up the virtual environment

Run the following inside the project root:

```bash
pip install -e .
```

This installs all dependencies, including both spaCy models (en_core_web_sm, en_core_web_lg).

Install correctmatch, used to compute re-identification risk:

```bash
python scripts/setup_correctmatch.py
```

Export your API keys before running anything:

```
export OPENAI_API_KEY="sk-..."
export GEMINI_API_KEY="AIza..."
```

pii_benchmark/credentials.py reads both from the environment; no manual edit needed.

Verify the environment:

```
bash scripts_realistic/check_env.sh
```

# The Process

data/hf_realistic/level_4_case{1,2,3}.jsonl contain the 300 generated transcripts (100 per case) used in the evaluation.

Re-identification risk requires the full PUMS microdata at data/pums/pums_pwgtp_sample_.csv, not included here due to size. Download it from this [link](https://drive.google.com/drive/folders/1k4ZP1E4r4YCQ9ihuelOi_D-C6onBF_jp) and place it at that path. 

Running experiments

Each stage is split by case, so any single case/condition can be run and inspected on its own:

```python
bash scripts_realistic/generate/case_1.sh      # + case_2, case_3
bash scripts_realistic/anonymise/case_1.sh     # + case_2, case_3
bash scripts_realistic/attack/case_1.sh        # + case_2, case_3
bash scripts_realistic/analysis/merge_case_fragments.sh
bash scripts_realistic/analysis/final_metrics.sh
bash scripts_realistic/analysis/bootstrap_intervals.sh
```

Per-case anonymise/attack write to results/<condition>/case{N}/; merge_case_fragments.sh combines them into the single per-condition file final_metrics.py expects.

For the full run (all cases, combined output, matching the reported numbers):

```python
bash scripts_realistic/run_all.sh
```

NOTE: anthropic_gpt41's anonymization step is not case-filtered as it processes the full dataset once and is a no-op on repeat calls, since its output is a single shared checkpoint file rather than per-case fragments.

Known limitations:

Google restricted access to this model for new API keys/projects starting late July 2026. A key with no prior usage of gemini-2.5-pro will get a 404 on any Gemini call.

# References

```
@article{krvco2026rat,
  title={RAT-Bench: A Comprehensive Benchmark for Text Anonymization},
  author={Kr{\v{c}}o, Nata{\v{s}}a and Yao, Zexi and Meeus, Matthieu and de Montjoye, Yves-Alexandre},
  journal={arXiv preprint arXiv:2602.12806},
  year={2026}
}
```
