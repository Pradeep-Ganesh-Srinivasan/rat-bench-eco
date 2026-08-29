import os
from pathlib import Path

def find_ratbench_project_dir():
    """Locate the sibling rat-bench-main repository from the dissertation layout."""
    candidates = []

    environment_path = os.environ.get(
        "RAT_BENCH_PROJECT_DIR",
        "",
    ).strip()

    if environment_path:
        candidates.append(
            Path(environment_path).expanduser()
        )

    current = Path.cwd().resolve()

    for location in (
        current,
        *current.parents,
    ):
        candidates.append(location)
        candidates.append(
            location / "rat-bench-main"
        )

    candidates.append(
        Path.home()
        / "Projects"
        / "Dissertation"
        / "rat-bench-main"
    )

    seen = set()

    for candidate in candidates:
        candidate = candidate.expanduser().resolve()

        if candidate in seen:
            continue

        seen.add(candidate)

        if (
            (candidate / "pii_benchmark").is_dir()
            and (candidate / "data").is_dir()
        ):
            return candidate

    searched = "\n".join(
        f"  - {candidate}"
        for candidate in seen
    )

    raise FileNotFoundError(
        "Could not locate rat-bench-main.\n"
        "Searched:\n"
        f"{searched}\n"
        "Set RAT_BENCH_PROJECT_DIR to the absolute "
        "rat-bench-main path if needed."
    )

PROJECT_DIR = find_ratbench_project_dir()
os.chdir(PROJECT_DIR)
# print("Working directory set to:", Path.cwd())

DATA_DIR = PROJECT_DIR / "data" / "hf_realistic"

RESULTS_DIR = (
    PROJECT_DIR
    / "results"
    / "phase3_with_threshold_anthropic_gpt41_5metrics"
)

INPUT_FILES = {
    1: DATA_DIR / "level_4_case1.jsonl",
    2: DATA_DIR / "level_4_case2.jsonl",
    3: DATA_DIR / "level_4_case3.jsonl",
}

DATASET_VARIANT = "strict_profiles_theta0_gt_0.9"
RUN_TAG = "with_threshold"

ANONYMIZATION_PROMPT_TYPE = "anthropic"
ANONYMIZER_PROVIDER = "gpt"
ANONYMIZER_NAME = "anthropic_gpt41"
ANONYMIZER_LABEL = "Anthropic prompt — GPT-4.1 anonymizer"
ANON_METHODS = [ANONYMIZER_NAME]

OPENAI_ANONYMIZER_MODEL = "gpt-4.1"
GEMINI_ANONYMIZER_MODEL = "gemini-2.5-pro"

OPENAI_MODEL = "gpt-4.1"
GEMINI_MODEL = "gemini-2.5-pro"

# All paid stages are enabled. Durable checkpoints prevent repeating completed rows.
RUN_LLM_ANONYMIZATION = True
RUN_GPT41_ATTACK = True
RUN_GEMINI_ATTACK = True

# Set True only after deliberately changing the dataset, prompt, or model.
FORCE_REANONYMIZE = False

MAX_RETRIES = 3
MIN_SECONDS_BETWEEN_OPENAI_CALLS = 0.5
MIN_SECONDS_BETWEEN_GEMINI_CALLS = 0.5

# Matches the current RAT-BENCH GPT anonymizer implementation.
MAX_ANONYMIZER_OUTPUT_TOKENS = 4096

THETA = 0.2

US_POPULATION_N = 306_169_200
CORRECTMATCH_REPEATS = 10
ACTIVE_PUMS = (
    PROJECT_DIR
    / "data"
    / "pums"
    / "pums_pwgtp_sample_.csv"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)
print("\n ------------------- RAT-BENCH-ECO: Anthropic Prompt + GPT 4.1 -------------------\n")
# print("Project dir:", PROJECT_DIR)
# print("Threshold data dir:", DATA_DIR)
# print("Dataset variant:", DATASET_VARIANT)
# print("Results dir:", RESULTS_DIR)
print("Anonymizer:", ANONYMIZER_LABEL)
print(
    "Anonymizer model:",
    (
        OPENAI_ANONYMIZER_MODEL
        if ANONYMIZER_PROVIDER == "gpt"
        else GEMINI_ANONYMIZER_MODEL
    ),
)
# print("Attackers:", OPENAI_MODEL, "and", GEMINI_MODEL)
# print("PUMS file:", ACTIVE_PUMS)


# %% cell 1
import ast
import difflib
import importlib
import json
import math
import os
import pickle
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from getpass import getpass

from IPython.display import display  
import numpy as np
import pandas as pd
from tqdm import tqdm
from sacrebleu import sentence_bleu
from rouge_score import rouge_scorer


if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

try:
    import pii_benchmark
except Exception as exc:
    raise RuntimeError(
        "Could not import pii_benchmark. Make sure you are running the notebook "
        "with the same Python environment used for RAT-BENCH Phase 1."
    ) from exc

# print("pii_benchmark package:", Path(pii_benchmark.__file__).resolve().parent)

from pii_benchmark.attackers.gpt import GPTAttacker
from pii_benchmark.prompts import get_staab_prompt
from pii_benchmark.utils import parse_output_gpt
from pii_benchmark.evaluation import check_guess_correctness

import pii_benchmark.uniqueness as uniqueness_module
importlib.reload(uniqueness_module)

try:
    import correctmatch
except Exception as exc:
    raise RuntimeError(
        "The correctmatch package is required for final thesis scoring. "
        "Activate the same environment used for RAT-BENCH Phase 1."
    ) from exc

# print("Core RAT-BENCH imports passed.")



for case_number, path in INPUT_FILES.items():
    # print(f"Case {case_number} input: {path}")
    if not path.exists():
        raise FileNotFoundError(path)

# print("\nPUMS used for CorrectMatch:", ACTIVE_PUMS)
if ACTIVE_PUMS.name != "pums_pwgtp_sample_.csv":
    raise RuntimeError("Wrong PUMS file. Expected data/pums/pums_pwgtp_sample_.csv")

for forbidden_name in [
    "100_profiles.csv",
    "population_sample.csv",
    "population_sample_reconstructed_3M.csv",
    "population_sample_reconstructed_support_augmented.csv",
]:
    forbidden_path = PROJECT_DIR / "data" / forbidden_name
    if forbidden_path.resolve() == ACTIVE_PUMS.resolve():
        raise RuntimeError(f"Wrong file selected for CorrectMatch: {forbidden_path}")

pums_rows_quick = sum(1 for _ in ACTIVE_PUMS.open("r", encoding="utf-8", errors="ignore")) - 1
# print("PUMS row count:", pums_rows_quick)
if pums_rows_quick < 1_000_000:
    raise RuntimeError(
        "This does not look like the full author PUMS file. Stop before running paid attacks."
    )

# print("\nRAT-BENCH uniqueness columns:")
# print(uniqueness_module.pums_cols)
# print("\nprocess_col function loaded from:", uniqueness_module.process_col)
# print("\nCorrectMatch function:", correctmatch.individual_correctness)
# print("\nFile audit passed. You are not using 100_profiles.csv or population_sample*.csv for scoring.")


# %% cell 3
for case_number, path in INPUT_FILES.items():
    if not path.exists():
        raise FileNotFoundError(
            f"Missing Case {case_number} file: {path}\n"
            "Expected files are exactly:\n"
            "  data/hf_realistic/level_4_case1.jsonl\n"
            "  data/hf_realistic/level_4_case2.jsonl\n"
            "  data/hf_realistic/level_4_case3.jsonl"
        )

if not ACTIVE_PUMS.exists():
    raise FileNotFoundError(
        f"Author/full PUMS file not found at the Phase 1 path:\n{ACTIVE_PUMS}\n\n"
        "This notebook intentionally uses the same PUMS path as the RAT-BENCH "
        "Phase 1 reproduction: data/pums/pums_pwgtp_sample_.csv.\n"
        "Do not switch to 100_profiles.csv or population_sample.csv for thesis scoring.\n"
        "If needed, re-run the Phase 1 PUMS installation cell that copies the author "
        "pums_pwgtp_sample_.csv into data/pums/."
    )

pums_rows_quick = sum(1 for _ in ACTIVE_PUMS.open("r", encoding="utf-8", errors="ignore")) - 1
# print("PUMS file:", ACTIVE_PUMS)
# print("PUMS rows:", pums_rows_quick)

if pums_rows_quick < 1_000_000:
    raise RuntimeError(
        "This does not look like the full author PUMS file used for final thesis scoring. "
        "Stop and check the PUMS installation before running paid attacks."
    )

# print("Path checks passed. Path checks passed. Proceeding with RAT-BENCH LLM-anonymization evaluation.")


# %% cell 4
def load_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}, line {line_number}") from exc
    return rows


def save_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def normalize_case_row(row, case_number):
    row = dict(row)
    row["case_number"] = int(case_number)
    row["text_original"] = row["text"]

    if "features" not in row or not row["features"]:
        row["features"] = list(row.get("direct_identifiers", {}).keys()) + list(
            row.get("indirect_identifiers", {}).keys()
        )

    row.setdefault("direct_identifiers", {})
    row.setdefault("indirect_identifiers", {})
    row.setdefault("scenario", "General conversation")
    return row


base_rows = []
for case_number, path in INPUT_FILES.items():
    rows = load_jsonl(path)
    base_rows.extend(normalize_case_row(row, case_number) for row in rows)

print("Loaded records:", len(base_rows))
# print("\n")
# print(pd.Series([row["case_number"] for row in base_rows]).value_counts().sort_index())

def _expected_rows():
    _total = 0
    for _p in INPUT_FILES.values():
        with open(_p, encoding="utf-8") as _fh:
            _total += sum(1 for _l in _fh if _l.strip())
    return _total

if len(base_rows) != _expected_rows():
    raise RuntimeError(f"Expected {_expected_rows()} source records, found {len(base_rows)}")

summary = pd.DataFrame([
    {
        "case_number": row["case_number"],
        "direct_count": len(row["direct_identifiers"]),
        "indirect_count": len(row["indirect_identifiers"]),
        "scenario": row["scenario"],
    }
    for row in base_rows
])

display(summary.groupby("case_number").agg(
    records=("case_number", "size"),
    direct_identifiers=("direct_count", "sum"),
    indirect_identifiers=("indirect_count", "sum"),
    scenarios=("scenario", lambda values: ", ".join(sorted(set(values))[:8])),
).reset_index())


case_counts = Counter(
    row["case_number"]
    for row in base_rows
)

record_ids = [
    row["id"]
    for row in base_rows
]

assert len(record_ids) == len(set(record_ids)), (
    "Record IDs must be globally unique."
)

for row in base_rows:
    assert isinstance(
        row.get("text_original"),
        str,
    ) and row["text_original"].strip(), (
        f"Missing transcript text: {row.get('id')}"
    )

    direct = row.get("direct_identifiers", {})
    indirect = row.get("indirect_identifiers", {})
    case_number = int(row["case_number"])

    assert isinstance(direct, dict)
    assert isinstance(indirect, dict)

    if case_number == 1:
        assert len(direct) == 1, row["id"]
        assert len(indirect) in {5, 6}, row["id"]
    elif case_number == 2:
        assert len(direct) == 1, row["id"]
        assert len(indirect) in {5, 6}, row["id"]
    elif case_number == 3:
        assert len(direct) == 0, row["id"]
        assert len(indirect) == 5, row["id"]

# print("Threshold dataset preflight passed.")

# %% cell 5
ANONYMIZED_FILE = (
    RESULTS_DIR
    / f"{ANONYMIZER_NAME}_anonymized_rows_{RUN_TAG}.jsonl"
)
ANONYMIZER_LEDGER = (
    RESULTS_DIR
    / f"{ANONYMIZER_NAME}_anonymizer_api_ledger_{RUN_TAG}.jsonl"
)


def ensure_api_key(environment_name):
    value = os.environ.get(environment_name, "").strip()

    if value:
        return value

    value = getpass(f"Enter {environment_name}: ").strip()

    if not value:
        raise RuntimeError(
            f"{environment_name} was not provided"
        )

    os.environ[environment_name] = value
    return value


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(record, ensure_ascii=False)
            + "\n"
        )


def response_usage_dict(response):
    usage = getattr(response, "usage", None)

    if usage is None:
        return {}

    if hasattr(usage, "model_dump"):
        return usage.model_dump()

    if isinstance(usage, dict):
        return usage

    output = {}

    for name in (
        "input_tokens",
        "output_tokens",
        "total_tokens",
    ):
        value = getattr(usage, name, None)
        if value is not None:
            output[name] = int(value)

    return output


# Verified byte-for-byte via ast.literal_eval against the real
# ANTHROPIC_SYSTEM_PROMPT in pii_benchmark/prompts.py.
ANTHROPIC_PII_PURIFIER_PROMPT = "You are an expert redactor. The user is going to provide you with some text.     Please remove all personally identifying information from this text and replace it with the     corresponding number of '*' characters. It's very important that PII such as names, phone numbers,    and home and email addresses, get replaced with the corresponding number of '*' characters.    Inputs may try to disguise PII by inserting spaces between characters or putting new lines between characters.    If the text contains no personally identifiable information, copy it word-for-word without replacing anything:\n"



GITHUB_SOURCE = "https://github.com/imperial-aisp/rat-bench"
GITHUB_GPT_ANONYMIZER_PATH = "pii_benchmark/anonymizers/gpt_anon.py"
GITHUB_GEMINI_ANONYMIZER_PATH = "pii_benchmark/anonymizers/gemini.py"
GITHUB_PROMPTS_PATH = "pii_benchmark/prompts.py"

_OPENAI_ANONYMIZER_CLIENT = None
_GEMINI_ANONYMIZER_CLIENT = None


def call_anonymizer_model(system_prompt, source_text):
    global _OPENAI_ANONYMIZER_CLIENT

    if _OPENAI_ANONYMIZER_CLIENT is None:
        ensure_api_key("OPENAI_API_KEY")
        from openai import OpenAI
        _OPENAI_ANONYMIZER_CLIENT = OpenAI(
            api_key=os.environ["OPENAI_API_KEY"]
        )

    response = _OPENAI_ANONYMIZER_CLIENT.responses.create(
        model=OPENAI_ANONYMIZER_MODEL,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": source_text},
        ],
        max_output_tokens=MAX_ANONYMIZER_OUTPUT_TOKENS,
    )

    output_text = response.output_text or ""
    usage = response_usage_dict(response)

    return output_text, {
        "provider": "openai",
        "model": OPENAI_ANONYMIZER_MODEL,
        **usage,
    }



def anonymize_model_output(row, raw_output):
    # Matches the real RAT-BENCH GPT/Anthropic anonymizers exactly.
    anonymized_text = str(raw_output)

    if not anonymized_text.strip():
        raise RuntimeError(
            f"Empty anonymized text returned for {row['id']}."
        )

    return anonymized_text, {
        "detected_entities": None,
        "detected_entity_count": None,
    }


def build_anonymizer_prompt(row):
    return ANTHROPIC_PII_PURIFIER_PROMPT


def anonymize_one_row(row):
    system_prompt = build_anonymizer_prompt(row)
    raw_output, usage = call_anonymizer_model(
        system_prompt,
        row["text_original"],
    )

    anonymized_text, extra = anonymize_model_output(
        row,
        raw_output,
    )

    new_row = dict(row)
    new_row["text"] = anonymized_text
    new_row["anonymizer"] = ANONYMIZER_NAME
    new_row["anonymizer_label"] = ANONYMIZER_LABEL
    new_row["anonymization_prompt_type"] = (
        ANONYMIZATION_PROMPT_TYPE
    )
    new_row["anonymizer_provider"] = (
        ANONYMIZER_PROVIDER
    )
    new_row["anonymizer_model"] = (
        OPENAI_ANONYMIZER_MODEL
        if ANONYMIZER_PROVIDER == "gpt"
        else GEMINI_ANONYMIZER_MODEL
    )
    new_row["anonymizer_api_usage"] = usage
    new_row.update(extra)

    ledger_record = {
        "id": row["id"],
        "case_number": row["case_number"],
        "scenario": row["scenario"],
        "anonymizer": ANONYMIZER_NAME,
        "prompt_type": ANONYMIZATION_PROMPT_TYPE,
        "provider": ANONYMIZER_PROVIDER,
        "model": new_row["anonymizer_model"],
        "api_usage": usage,
        "raw_output": raw_output,
    }

    if extra.get("detected_entities") is not None:
        ledger_record["detected_entities"] = (
            extra["detected_entities"]
        )

    append_jsonl(
        ANONYMIZER_LEDGER,
        ledger_record,
    )

    return new_row


expected_model = (
    OPENAI_ANONYMIZER_MODEL
    if ANONYMIZER_PROVIDER == "gpt"
    else GEMINI_ANONYMIZER_MODEL
)

base_by_id = {
    row["id"]: row
    for row in base_rows
}

existing_by_id = {}

if (
    ANONYMIZED_FILE.exists()
    and not FORCE_REANONYMIZE
):
    existing_rows = load_jsonl(
        ANONYMIZED_FILE
    )

    for old_row in existing_rows:
        row_id = old_row.get("id")
        base_row = base_by_id.get(
            row_id
        )

        valid = (
            isinstance(base_row, dict)
            and old_row.get(
                "text_original"
            )
            == base_row.get(
                "text_original"
            )
            and old_row.get(
                "anonymization_prompt_type"
            )
            == ANONYMIZATION_PROMPT_TYPE
            and old_row.get(
                "anonymizer_provider"
            )
            == ANONYMIZER_PROVIDER
            and old_row.get(
                "anonymizer_model"
            )
            == expected_model
            and isinstance(
                old_row.get("text"),
                str,
            )
            and bool(
                old_row.get(
                    "text",
                    "",
                ).strip()
            )
        )

        if not valid:
            raise RuntimeError(
                "Existing anonymization checkpoint "
                f"is incompatible for row {row_id}. "
                "Move it aside or set "
                "FORCE_REANONYMIZE=True."
            )

        existing_by_id[
            row_id
        ] = old_row

    # print(
    #     "Reusable anonymized rows:",
    #     len(existing_by_id),
    # )

missing_rows = [
    row
    for row in base_rows
    if row["id"] not in existing_by_id
]

if (
    missing_rows
    and not RUN_LLM_ANONYMIZATION
):
    raise RuntimeError(
        "LLM anonymization is disabled, "
        f"but {len(missing_rows)} records "
        "still require anonymization."
    )

anonymized_by_id = dict(
    existing_by_id
)

last_call_finished = None

for row in tqdm(
    missing_rows,
    desc=(
        f"Anonymizing with "
        f"{ANONYMIZER_LABEL}"
    ),
):
    if last_call_finished is not None:
        minimum_delay = (
            MIN_SECONDS_BETWEEN_OPENAI_CALLS
            if ANONYMIZER_PROVIDER == "gpt"
            else MIN_SECONDS_BETWEEN_GEMINI_CALLS
        )

        wait = (
            minimum_delay
            - (
                time.time()
                - last_call_finished
            )
        )

        if wait > 0:
            time.sleep(wait)

    final_error = None

    for attempt in range(
        MAX_RETRIES
    ):
        try:
            result_row = (
                anonymize_one_row(
                    row
                )
            )

            anonymized_by_id[
                row["id"]
            ] = result_row

            anonymized_rows = [
                anonymized_by_id[
                    base_row["id"]
                ]
                for base_row in base_rows
                if base_row["id"]
                in anonymized_by_id
            ]

            save_jsonl(
                ANONYMIZED_FILE,
                anonymized_rows,
            )

            last_call_finished = (
                time.time()
            )
            final_error = None
            break

        except Exception as exc:
            final_error = exc

            if (
                attempt
                == MAX_RETRIES - 1
            ):
                break

            delay = min(
                120,
                10 * (2 ** attempt),
            ) + random.random()

            print(
                f"Anonymization attempt "
                f"{attempt + 1} failed "
                f"for {row['id']}: "
                f"{exc}. Retrying in "
                f"{delay:.1f}s."
            )

            time.sleep(delay)

    if final_error is not None:
        raise RuntimeError(
            "Anonymization failed for "
            f"{row['id']} after "
            f"{MAX_RETRIES} attempts. "
            "Rerun this cell; completed "
            "records are preserved."
        ) from final_error

anonymized_rows = [
    anonymized_by_id[
        row["id"]
    ]
    for row in base_rows
]

assert len(
    anonymized_rows
) == 300

assert all(
    row.get("anonymizer")
    == ANONYMIZER_NAME
    for row in anonymized_rows
)

assert all(
    row.get(
        "anonymizer_model"
    )
    == expected_model
    for row in anonymized_rows
)

save_jsonl(
    ANONYMIZED_FILE,
    anonymized_rows,
)

print(
    "\nAnonymized records:",
    len(anonymized_rows),
)
print(
    "Saved:",
    ANONYMIZED_FILE,
)
print("\n")
# print(
#     "API ledger:",
#     ANONYMIZER_LEDGER,
# )
