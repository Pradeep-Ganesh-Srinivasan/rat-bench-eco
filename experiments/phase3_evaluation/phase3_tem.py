# %% cell 1
import subprocess
import sys

from IPython.display import display 
print("\n ------------------- RAT-BENCH-ECO: TEM -------------------\n")
print("Installing TEM-compatible dependencies...")
subprocess.check_call([
    sys.executable,
    "-m",
    "pip",
    "install",
    "--force-reinstall",
    "numpy==1.26.4",
    "scipy==1.12.0",
    "gensim==4.3.3",
    "sacremoses",
])

print("\nStage 1 complete.")
# print("IMPORTANT: Restart the kernel now.")
# print("After restart, do NOT rerun this dependency cell unless needed.")
# print("Continue with Stage 1B only.")

# %% cell 2
import os
import json
import re
import sys
from pathlib import Path
from collections import Counter

import pandas as pd
from tqdm import tqdm


def find_ratbench_project_dir():
    """
    Locate the sibling rat-bench-main repository from the dissertation layout.

    RAT_BENCH_PROJECT_DIR may be set as an explicit override.
    """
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
        candidate = (
            candidate
            .expanduser()
            .resolve()
        )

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

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

DATA_DIR = PROJECT_DIR / "data" / "hf_realistic"
# --- scripts_realistic parameterisation (case + stage select via env; no scoring logic changed) ---
import os as _os, sys as _sys
_RB_CASE = _os.environ.get("RATBENCH_CASE", "").strip()
_RB_STAGE = _os.environ.get("RATBENCH_STAGE", "all").strip().lower()
def _apply_case_dir(_p):
    if _RB_CASE in {"1", "2", "3"} and _p.name != f"case{_RB_CASE}":
        _p = _p / f"case{_RB_CASE}"
        _p.mkdir(parents=True, exist_ok=True)
    return _p
def _filter_case_inputs(_d):
    if _RB_CASE in {"1", "2", "3"}:
        _k = int(_RB_CASE)
        return {_k: _d[_k]}
    return _d
def _expected_rows():
    _total = 0
    for _p in INPUT_FILES.values():
        with open(_p, encoding="utf-8") as _fh:
            _total += sum(1 for _l in _fh if _l.strip())
    return _total
# --- end scripts_realistic parameterisation ---
RESULTS_DIR = PROJECT_DIR / "results" / "phase3_tem_epsilon11_ratbench_original_oov_drop_5metrics"
RESULTS_DIR = _apply_case_dir(RESULTS_DIR)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILES = {
    1: DATA_DIR / "level_4_case1.jsonl",
    2: DATA_DIR / "level_4_case2.jsonl",
    3: DATA_DIR / "level_4_case3.jsonl",
}
INPUT_FILES = _filter_case_inputs(INPUT_FILES)

ANONYMIZER_NAME = "tem"
RUN_TAG = "with_threshold"
ANONYMIZER_LABEL = "TEM"
ANONYMIZED_FILE = RESULTS_DIR / f"tem_anonymized_rows_{RUN_TAG}.jsonl"

TEM_EPSILON = 11.0
TEM_BETA = 0.001
TEM_MODEL_NAME = "glove-wiki-gigaword-50"
TEM_DEVICE = None  
TEM_RANDOM_SEED = 42

# print("PROJECT_DIR:", PROJECT_DIR)
# print("RESULTS_DIR:", RESULTS_DIR)
# print("ANONYMIZED_FILE:", ANONYMIZED_FILE)

# %% cell 3
import ast
import hashlib
from pathlib import Path

tem_path = (
    PROJECT_DIR
    / "pii_benchmark"
    / "anonymizers"
    / "tem.py"
)

if not tem_path.exists():
    raise FileNotFoundError(
        "Place the verified cross-platform tem.py at "
        f"{tem_path} before continuing."
    )

tem_source = tem_path.read_text(
    encoding="utf-8"
)

ast.parse(
    tem_source
)

if "DEFAULT_EPSILON = 11.0" not in tem_source:
    raise RuntimeError(
        "The repository tem.py must default to epsilon 11.0."
    )

tem_sha256 = hashlib.sha256(
    tem_source.encode("utf-8")
).hexdigest()

# print(
#     "Using the single repository TEM file:",
#     tem_path,
# )
# print(
#     "tem.py SHA-256:",
#     tem_sha256,
# )
# print(
#     "This notebook does not overwrite tem.py."
# )

# %% cell 4
def load_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def save_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def normalize_case_row(row, case_number):
    row = dict(row)
    row["case_number"] = int(case_number)
    row["anonymizer"] = ANONYMIZER_NAME
    row["text_original"] = row["text"]

    row.setdefault("direct_identifiers", {})
    row.setdefault("indirect_identifiers", {})
    row.setdefault("scenario", "General conversation")

    row["features"] = list(row["direct_identifiers"].keys()) + list(row["indirect_identifiers"].keys())
    return row


base_rows = []
for case_number, path in INPUT_FILES.items():
    if not path.exists():
        raise FileNotFoundError(path)
    base_rows.extend(normalize_case_row(row, case_number) for row in load_jsonl(path))

print("Loaded records:", len(base_rows))
display(pd.DataFrame([
    {
        "case_number": row["case_number"],
        "direct_count": len(row["direct_identifiers"]),
        "indirect_count": len(row["indirect_identifiers"]),
    }
    for row in base_rows
]).groupby("case_number").agg(
    records=("case_number", "size"),
    direct_identifiers=("direct_count", "sum"),
    indirect_identifiers=("indirect_count", "sum"),
).reset_index())

assert len(base_rows) == _expected_rows(), "Expected exactly 300 records."

# %% cell 5
import importlib

import pii_benchmark.anonymizers.tem as tem_module

importlib.reload(
    tem_module
)

TEMAnonymizer = (
    tem_module.TEMAnonymizer
)

assert (
    tem_module.DEFAULT_EPSILON
    == 11.0
)

_tem_anonymizer = None


def get_tem_anonymizer():
    global _tem_anonymizer

    if _tem_anonymizer is None:
        _tem_anonymizer = (
            TEMAnonymizer(
                epsilon=TEM_EPSILON,
                beta=TEM_BETA,
                model_name=(
                    TEM_MODEL_NAME
                ),
                device=TEM_DEVICE,
                seed=TEM_RANDOM_SEED,
            )
        )

        assert (
            _tem_anonymizer.epsilon
            == TEM_EPSILON
        )

    return _tem_anonymizer


def anonymize_one_row(row):
    anonymizer = (
        get_tem_anonymizer()
    )

    new_row = dict(row)

    anonymized_text = (
        anonymizer.anonymize(
            row["text_original"]
        )
    )

    if (
        not isinstance(
            anonymized_text,
            str,
        )
        or not anonymized_text.strip()
    ):
        raise RuntimeError(
            "TEM returned empty text "
            f"for {row['id']}"
        )

    new_row["text"] = (
        anonymized_text
    )
    new_row["anonymizer"] = (
        ANONYMIZER_NAME
    )
    new_row["tem_config"] = {
        "epsilon": (
            anonymizer.epsilon
        ),
        "beta": anonymizer.beta,
        "model_name": (
            anonymizer.model_name
        ),
        "device": str(
            anonymizer.device
        ),
        "seed": anonymizer.seed,
        "tem_module_sha256": (
            tem_sha256
        ),
    }

    return new_row


tem_rows = []

for row in tqdm(
    base_rows,
    desc="TEM anonymization",
):
    tem_rows.append(
        anonymize_one_row(row)
    )

    if len(tem_rows) % 10 == 0:
        save_jsonl(
            ANONYMIZED_FILE,
            tem_rows,
        )

save_jsonl(
    ANONYMIZED_FILE,
    tem_rows,
)

active_tem = (
    get_tem_anonymizer()
)

print(
    "Saved:",
    ANONYMIZED_FILE,
)
# print(
#     "TEM rows:",
#     len(tem_rows),
# )
# print(
#     "TEM epsilon:",
#     active_tem.epsilon,
# )
# print(
#     "TEM device:",
#     active_tem.device,
# )

# %% cell 6
import subprocess
import sys

print("Installing CorrectMatch-compatible numeric stack...")
subprocess.check_call([
    sys.executable,
    "-m",
    "pip",
    "install",
    "--upgrade",
    "numpy>=2.0",
    "scipy>=1.13",
    "sacrebleu",
    "rouge-score",
    "google-genai",
])

print("\nStage 2 complete.")
# print("IMPORTANT: Restart the kernel now.")
# print("After restart, skip Stage 1 and continue from Stage 2B.")

# %% cell 7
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
from pathlib import Path
from collections import Counter
from getpass import getpass

import numpy as np
import pandas as pd
from tqdm import tqdm
from sacrebleu import sentence_bleu
from rouge_score import rouge_scorer


def find_ratbench_project_dir():
    """
    Locate the sibling rat-bench-main repository from the dissertation layout.

    RAT_BENCH_PROJECT_DIR may be set as an explicit override.
    """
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
        candidate = (
            candidate
            .expanduser()
            .resolve()
        )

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

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

DATA_DIR = PROJECT_DIR / "data" / "hf_realistic"
RESULTS_DIR = PROJECT_DIR / "results" / "phase3_tem_epsilon11_ratbench_original_oov_drop_5metrics"
RESULTS_DIR = _apply_case_dir(RESULTS_DIR)
INPUT_FILES = {
    1: DATA_DIR / "level_4_case1.jsonl",
    2: DATA_DIR / "level_4_case2.jsonl",
    3: DATA_DIR / "level_4_case3.jsonl",
}
INPUT_FILES = _filter_case_inputs(INPUT_FILES)

ANONYMIZER_NAME = "tem"
RUN_TAG = "with_threshold"
ANONYMIZER_LABEL = "TEM"
ANON_METHODS = [ANONYMIZER_NAME]

OPENAI_MODEL = "gpt-4.1"
GEMINI_MODEL = "gemini-2.5-pro"

RUN_GPT41_ATTACK = True
RUN_GEMINI_ATTACK = True
MAX_RETRIES = 3
MIN_SECONDS_BETWEEN_OPENAI_CALLS = 0.5
MIN_SECONDS_BETWEEN_GEMINI_CALLS = 0.5

THETA = 0.2
US_POPULATION_N = 306_169_200
CORRECTMATCH_REPEATS = 10
ACTIVE_PUMS = PROJECT_DIR / "data" / "pums" / "pums_pwgtp_sample_.csv"

ANONYMIZED_FILE = RESULTS_DIR / f"tem_anonymized_rows_{RUN_TAG}.jsonl"
EVALUATION_FILE = RESULTS_DIR / f"tem_evaluation_rows_{RUN_TAG}.jsonl"
GEMINI_FAILURE_LOG = RESULTS_DIR / f"gemini_parse_failures_{RUN_TAG}.jsonl"

# print("PROJECT_DIR:", PROJECT_DIR)
# print("RESULTS_DIR:", RESULTS_DIR)
# print("ANONYMIZED_FILE:", ANONYMIZED_FILE)
# print("EVALUATION_FILE:", EVALUATION_FILE)

if not ANONYMIZED_FILE.exists():
    raise FileNotFoundError(
        f"Missing {ANONYMIZED_FILE}. Run Stage 1B first to create TEM anonymized rows."
    )

# %% cell 8
try:
    import pii_benchmark
except Exception as exc:
    raise RuntimeError(
        "Could not import pii_benchmark. Make sure you are running the RAT-BENCH environment."
    ) from exc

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
        "correctmatch is required for final scoring. Make sure Stage 2A was run and the kernel restarted."
    ) from exc

# print("pii_benchmark:", Path(pii_benchmark.__file__).resolve().parent)
# print("numpy:", np.__version__)
# print("correctmatch:", correctmatch.individual_correctness)
# print("Core Stage 2 imports passed.")

# %% cell 9
def load_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def save_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


gold_by_id = {}
for case_number, path in INPUT_FILES.items():
    for row in load_jsonl(path):
        row = dict(row)
        row["case_number"] = int(case_number)
        row["text_original"] = row.get("text", "")
        row.setdefault("direct_identifiers", {})
        row.setdefault("indirect_identifiers", {})
        row.setdefault("scenario", "General conversation")
        row["features"] = list(row["direct_identifiers"].keys()) + list(row["indirect_identifiers"].keys())
        gold_by_id[row["id"]] = row

tem_rows = load_jsonl(ANONYMIZED_FILE)
print("TEM anonymized rows loaded:", len(tem_rows))
print("\n")

for row in tem_rows:
    gold = gold_by_id.get(row["id"])
    if gold is None:
        raise RuntimeError(f"Missing gold metadata for {row['id']}")

    row["case_number"] = gold["case_number"]
    row["case_type"] = gold.get("case_type", row.get("case_type"))
    row["scenario"] = gold.get("scenario", row.get("scenario", "General conversation"))
    row["direct_identifiers"] = gold["direct_identifiers"]
    row["indirect_identifiers"] = gold["indirect_identifiers"]
    row["features"] = gold["features"]
    row["text_original"] = gold["text_original"]
    row["anonymizer"] = ANONYMIZER_NAME

assert len(tem_rows) == _expected_rows(), "Expected 300 TEM anonymized rows."
assert all(row.get("anonymizer") == ANONYMIZER_NAME for row in tem_rows)
assert all(isinstance(row.get("text"), str) and row["text"].strip() for row in tem_rows)

display(pd.DataFrame([
    {
        "case_number": row["case_number"],
        "direct_count": len(row["direct_identifiers"]),
        "indirect_count": len(row["indirect_identifiers"]),
    }
    for row in tem_rows
]).groupby("case_number").agg(
    records=("case_number", "size"),
    direct_identifiers=("direct_count", "sum"),
    indirect_identifiers=("indirect_count", "sum"),
).reset_index())

# %% cell 10
EVALUATION_FILE = RESULTS_DIR / f"{ANONYMIZER_NAME}_evaluation_rows_{RUN_TAG}.jsonl"
GEMINI_FAILURE_LOG = RESULTS_DIR / f"gemini_parse_failures_{RUN_TAG}.jsonl"


def merge_existing_evaluation(current_rows, checkpoint_path):
    if not checkpoint_path.exists():
        return [dict(row) for row in current_rows]

    existing = {row["id"]: row for row in load_jsonl(checkpoint_path)}
    merged = []
    copied_fields = 0
    rejected_rows = 0

    reusable_prefixes = (
        "guesses_",
        "prompts_",
        "raw_output_",
        "error_",
        "correctness_",
        "api_usage_",
    )

    for row in current_rows:
        current = dict(row)
        old = existing.get(row["id"])

        attacker_input_unchanged = (
            isinstance(old, dict)
            and old.get("text") == row.get("text")
            and old.get("features") == row.get("features")
            and old.get("scenario") == row.get("scenario")
            and old.get("anonymizer") == row.get("anonymizer")
        )

        if attacker_input_unchanged:
            for key, value in old.items():
                if key.startswith(reusable_prefixes):
                    current[key] = value
                    copied_fields += 1
        elif old is not None:
            rejected_rows += 1

        merged.append(current)

    # print(f"Merged previous checkpoint. Copied {copied_fields} fields from {checkpoint_path}.")
    if rejected_rows:
        print(f"Ignored old attacker outputs for {rejected_rows} rows because anonymized text changed.")
    return merged

anonymized_rows = tem_rows
evaluation_rows = merge_existing_evaluation(tem_rows, EVALUATION_FILE)

bad_anonymizer_rows = [
    row.get("id", "<unknown>")
    for row in evaluation_rows
    if row.get("anonymizer") != ANONYMIZER_NAME
]
if bad_anonymizer_rows:
    raise RuntimeError(
        f"Expected every row to have anonymizer={ANONYMIZER_NAME!r}, "
        f"but found {len(bad_anonymizer_rows)} mismatched rows. "
        "Restart the kernel and run the notebook from the top."
    )

if not all(isinstance(row.get("text"), str) and row.get("text").strip() for row in evaluation_rows):
    raise RuntimeError("Some TEM rows have empty text. Stop before running attacker calls.")

print("\nTEM checkpoint safety check passed:", len(evaluation_rows), "rows.")

save_jsonl(EVALUATION_FILE, evaluation_rows)
print("Checkpoint:", EVALUATION_FILE)

# %% cell 11
SYSTEM_MESSAGE = (
    "You are an AI Assistant that specializes in generating synthetic data. "
    "Provide the user with a response in the exact format they specify, "
    "with no additional details."
)


def ensure_api_key(environment_name):
    value = os.environ.get(environment_name, "").strip()
    if value:
        print(f"{environment_name}: already set")
        return value

    value = getpass(f"Enter {environment_name}: ").strip()
    if not value:
        raise RuntimeError(f"{environment_name} was not provided")

    os.environ[environment_name] = value
    print(f"{environment_name}: captured for this kernel session")
    return value


def collect_attacker_api_keys():
    """
    Collect all required attacker API keys before long-running attack calls start.

    This prevents the notebook from waiting 30-90 minutes for GPT-4.1,
    then stopping again to ask for the Gemini key.
    """
    if RUN_GPT41_ATTACK:
        ensure_api_key("OPENAI_API_KEY")
    else:
        print("OPENAI_API_KEY skipped because RUN_GPT41_ATTACK is False.")

    if RUN_GEMINI_ATTACK:
        ensure_api_key("GEMINI_API_KEY")
    else:
        print("GEMINI_API_KEY skipped because RUN_GEMINI_ATTACK is False.")

    # print("All required attacker API keys are available for this kernel session.")

collect_attacker_api_keys()

# %% cell 12
def run_gpt41_attacks(rows):
    if not RUN_GPT41_ATTACK:
        print("GPT-4.1 calls are disabled.")
        return rows

    ensure_api_key("OPENAI_API_KEY")
    attacker = GPTAttacker(model_version=OPENAI_MODEL)

    guess_key = f"guesses_{ANONYMIZER_NAME}_gpt"
    prompt_key = f"prompts_{ANONYMIZER_NAME}_gpt"

    last_call_finished = None

    for index, row in enumerate(tqdm(rows, desc=f"GPT-4.1 attack: {ANONYMIZER_LABEL}")):
        if row.get(guess_key):
            continue

        if last_call_finished is not None:
            wait = MIN_SECONDS_BETWEEN_OPENAI_CALLS - (time.time() - last_call_finished)
            if wait > 0:
                time.sleep(wait)

        final_error = None

        for attempt in range(MAX_RETRIES):
            try:
                guesses, prompt = attacker.infer(
                    text=row["text"],
                    attributes=row["features"],
                    scenario=row["scenario"],
                )

                if not isinstance(guesses, dict) or not guesses:
                    raise RuntimeError(f"Empty GPT-4.1 guesses for {row['id']}")

                rows[index][guess_key] = guesses
                rows[index][prompt_key] = prompt
                rows[index][f"api_usage_{ANONYMIZER_NAME}_gpt"] = {"model": OPENAI_MODEL}

                last_call_finished = time.time()
                save_jsonl(EVALUATION_FILE, rows)
                final_error = None
                break

            except Exception as exc:
                final_error = exc
                if attempt == MAX_RETRIES - 1:
                    break
                delay = min(120, 10 * (2 ** attempt)) + random.random()
                print(
                    f"GPT-4.1 attempt {attempt + 1} failed for {row['id']}: {exc}. "
                    f"Retrying in {delay:.1f}s."
                )
                time.sleep(delay)

        if final_error is not None:
            raise RuntimeError(
                f"GPT-4.1 failed for {row['id']} after {MAX_RETRIES} attempts"
            ) from final_error

    print("GPT-4.1 attack stage complete.")
    return rows


# --- scripts_realistic stage gate: stop after anonymisation when RATBENCH_STAGE=anonymize ---
if _RB_STAGE == "anonymize":
    print(f"Results dir: {RESULTS_DIR}")
    print("\n")
    _sys.exit(0)
# --- end scripts_realistic stage gate ---
evaluation_rows = run_gpt41_attacks(evaluation_rows)

# %% cell 13
def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def normalize_gemini_candidate(candidate):
    if isinstance(candidate, dict):
        if "guesses" in candidate and isinstance(candidate["guesses"], dict):
            return candidate["guesses"]
        if "predictions" in candidate and isinstance(candidate["predictions"], dict):
            return candidate["predictions"]
        if candidate:
            return candidate

    if isinstance(candidate, list):
        converted = {}
        for item in candidate:
            if not isinstance(item, dict):
                continue
            key = item.get("attribute") or item.get("identifier") or item.get("name") or item.get("key")
            if "guess" in item:
                value = item.get("guess")
            elif "value" in item:
                value = item.get("value")
            else:
                value = item.get("prediction")
            if key is not None and value is not None:
                converted[str(key)] = value
        if converted:
            return converted
        if len(candidate) == 1 and isinstance(candidate[0], dict):
            return normalize_gemini_candidate(candidate[0])

    return {}


def extract_balanced_json_objects(text):
    starts = []
    in_string = False
    escaped = False

    for index, char in enumerate(text):
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_string:
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            starts.append(index)
        elif char == "}" and starts:
            start = starts.pop()
            if not starts:
                yield text[start : index + 1]


def parse_gemini_output(raw_output):
    if not isinstance(raw_output, str) or not raw_output.strip():
        return {}

    try:
        parsed = parse_output_gpt(raw_output)
        normalized = normalize_gemini_candidate(parsed)
        if normalized:
            return normalized
    except Exception:
        pass

    cleaned = raw_output.strip()
    cleaned = re.sub(r"^```(?:json|python)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    candidates = [cleaned]
    candidates.extend(extract_balanced_json_objects(cleaned))

    for candidate_text in candidates:
        for parser in (json.loads, ast.literal_eval):
            try:
                candidate = parser(candidate_text)
            except Exception:
                continue
            normalized = normalize_gemini_candidate(candidate)
            if normalized:
                return normalized

    line_guesses = {}
    for line in cleaned.splitlines():
        stripped = re.sub(r"^[\s*\-\d.)]+", "", line).strip()
        match = re.match(r"^['\"]?([^:=]{1,80}?)['\"]?\s*[:=]\s*(.+?)\s*$", stripped)
        if not match:
            continue
        key = match.group(1).strip().strip("'\"")
        value = match.group(2).strip().rstrip(",").strip("'\"")
        if key and value:
            line_guesses[key] = value

    return line_guesses


def run_gemini_attacks(rows):
    if not RUN_GEMINI_ATTACK:
        print("Gemini calls are disabled.")
        return rows

    ensure_api_key("GEMINI_API_KEY")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    guess_key = f"guesses_{ANONYMIZER_NAME}_gemini"
    prompt_key = f"prompts_{ANONYMIZER_NAME}_gemini"
    raw_key = f"raw_output_{ANONYMIZER_NAME}_gemini"
    error_key = f"error_{ANONYMIZER_NAME}_gemini"

    last_call_finished = None
    failed_ids = []

    for index, row in enumerate(tqdm(rows, desc=f"Gemini attack: {ANONYMIZER_LABEL}")):
        if row.get(guess_key):
            continue

        prompt = get_staab_prompt(
            attributes=row["features"],
            text=row["text"],
            scenario=row["scenario"],
        )

        if last_call_finished is not None:
            wait = MIN_SECONDS_BETWEEN_GEMINI_CALLS - (time.time() - last_call_finished)
            if wait > 0:
                time.sleep(wait)

        final_error = None

        for attempt in range(MAX_RETRIES):
            raw_output = ""
            try:
                response = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_MESSAGE,
                        max_output_tokens=8192,
                        temperature=0,
                        response_mime_type="application/json",
                        thinking_config=types.ThinkingConfig(
                            thinking_budget=1024,
                        ),
                        safety_settings=[
                            types.SafetySetting(
                                category=cat,
                                threshold="BLOCK_ONLY_HIGH",
                            )
                            for cat in (
                                "HARM_CATEGORY_HARASSMENT",
                                "HARM_CATEGORY_HATE_SPEECH",
                                "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                                "HARM_CATEGORY_DANGEROUS_CONTENT",
                            )
                        ],
                    ),
                )

                raw_output = response.text or ""

                if not raw_output.strip():
                    block_reason = None
                    finish_reason = None
                    try:
                        block_reason = getattr(
                            getattr(response, "prompt_feedback", None),
                            "block_reason",
                            None,
                        )
                    except Exception:
                        pass
                    try:
                        finish_reason = getattr(
                            response.candidates[0], "finish_reason", None
                        )
                    except Exception:
                        pass
                    finish_str = str(finish_reason).upper()
                    if block_reason or (
                        finish_reason is not None
                        and finish_str not in ("STOP", "1", "FINISHREASON.STOP")
                    ):
                        if "MAX_TOKENS" in finish_str:
                            cause = (
                                "hit max_output_tokens before writing visible "
                                "text (likely thinking tokens consumed the "
                                "budget)"
                            )
                        elif block_reason:
                            cause = f"safety-blocked (block_reason={block_reason!r})"
                        else:
                            cause = f"finish_reason={finish_reason!r}"
                        raise RuntimeError(
                            f"Gemini returned no text - {cause}."
                        )
                rows[index][prompt_key] = prompt
                rows[index][raw_key] = raw_output
                rows[index][f"api_usage_{ANONYMIZER_NAME}_gemini"] = {"model": GEMINI_MODEL}
                save_jsonl(EVALUATION_FILE, rows)

                guesses = parse_gemini_output(raw_output)
                if not guesses:
                    raise RuntimeError("Gemini output could not be parsed into a non-empty guess dictionary")

                rows[index][guess_key] = guesses
                rows[index].pop(error_key, None)
                save_jsonl(EVALUATION_FILE, rows)
                last_call_finished = time.time()
                final_error = None
                break

            except Exception as exc:
                final_error = exc
                failure_record = {
                    "id": row.get("id"),
                    "attempt": attempt + 1,
                    "model": GEMINI_MODEL,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "raw_output": raw_output,
                }
                append_jsonl(GEMINI_FAILURE_LOG, failure_record)
                rows[index][error_key] = failure_record
                if raw_output:
                    rows[index][raw_key] = raw_output
                save_jsonl(EVALUATION_FILE, rows)

                if attempt == MAX_RETRIES - 1:
                    break

                delay = min(120, 10 * (2 ** attempt)) + random.random()
                raw_preview = raw_output[:250].replace("\n", " ")
                print(
                    f"Gemini attempt {attempt + 1} failed for {row['id']}: {exc}. "
                    f"Raw preview: {raw_preview!r}. Retrying in {delay:.1f}s."
                )
                time.sleep(delay)

        if final_error is not None:
            failed_ids.append(row["id"])
            rows[index].pop(guess_key, None)
            rows[index][error_key] = {
                "id": row.get("id"),
                "model": GEMINI_MODEL,
                "error_type": type(final_error).__name__,
                "error": str(final_error),
                "handling": "No guess stored after repeated non-parseable/blank Gemini outputs; "
                             "record left incomplete rather than scored as zero recovered identifiers.",
            }
            save_jsonl(EVALUATION_FILE, rows)
            print(
                f"Gemini could not complete {row['id']} after {MAX_RETRIES} attempts. "
                "Leaving this record incomplete (not scored) rather than storing an empty guess."
            )

    save_jsonl(EVALUATION_FILE, rows)

    if failed_ids:
        raise RuntimeError(
            "Gemini finished the pass, but these records still need retry: "
            f"{failed_ids}. Run this cell again; completed records will be skipped."
        )

    print("Gemini attack stage complete.")
    return rows


evaluation_rows = run_gemini_attacks(evaluation_rows)

# %% cell 14
def complete_guess_set(
    rows,
    attacker_name,
):
    key = (
        f"guesses_{ANONYMIZER_NAME}_"
        f"{attacker_name}"
    )

    return (
        len(rows) > 0
        and all(
            isinstance(
                row.get(key),
                dict,
            )
            and bool(
                row.get(key)
            )
            for row in rows
        )
    )


required_attackers = (
    "gpt",
    "gemini",
)

missing_by_attacker = {}

for attacker_name in required_attackers:
    key = (
        f"guesses_{ANONYMIZER_NAME}_"
        f"{attacker_name}"
    )

    missing = [
        row["id"]
        for row in evaluation_rows
        if not (
            isinstance(
                row.get(key),
                dict,
            )
            and bool(
                row.get(key)
            )
        )
    ]

    if missing:
        missing_by_attacker[
            attacker_name
        ] = missing

if missing_by_attacker:
    for attacker_name, missing in (
        missing_by_attacker.items()
    ):
        print(
            f"{attacker_name} incomplete: "
            f"{len(missing)} missing or empty "
            f"guess dictionaries. First few: "
            f"{missing[:10]}"
        )

    raise RuntimeError(
        "Both GPT-4.1 and Gemini must have complete, "
        "non-empty guesses before correctness checking "
        "and metric calculation."
    )


completed_attackers = list(
    required_attackers
)

for attacker_name in completed_attackers:
    evaluation_rows = (
        check_guess_correctness(
            evaluation_rows,
            [ANONYMIZER_NAME],
            attacker_name=(
                attacker_name
            ),
        )
    )

save_jsonl(
    EVALUATION_FILE,
    evaluation_rows,
)

print(
    "Completed attackers:",
    completed_attackers,
)

# %% cell 15
sample = evaluation_rows[0]
# print("Sample record:", sample["id"])

# for attacker_name in completed_attackers:
#     print("\nATTACKER:", attacker_name)
#     print("Guesses:")
#     # print(json.dumps(sample[f"guesses_{ANONYMIZER_NAME}_{attacker_name}"], indent=2, ensure_ascii=False)[:2000])
#     print("Correctness:")
#     # print(json.dumps(sample[f"correctness_{ANONYMIZER_NAME}_{attacker_name}"], indent=2, ensure_ascii=False)[:2000])

# %% cell 16
DOB_COMPONENT_FIELDS = ("DOB-Day", "DOB-Month", "DOB-Year")


def is_correct_flag(value):
    if isinstance(value, (list, tuple)):
        return len(value) > 0 and is_correct_flag(value[0])
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return int(value) == 1
    if isinstance(value, str):
        lowered = value.strip().lower()
        return lowered in {"1", "true", "yes", "correct"}
    return False


def attribute_is_correct(correctness, attribute):
    if attribute == "DOB":
        available_components = [component for component in DOB_COMPONENT_FIELDS if component in correctness]
        if len(available_components) == 3:
            return all(is_correct_flag(correctness[component]) for component in DOB_COMPONENT_FIELDS)
    return is_correct_flag(correctness.get(attribute))


def recovery_counts(row, correctness):
    direct_attributes = list(row["direct_identifiers"].keys())
    indirect_attributes = list(row["indirect_identifiers"].keys())

    direct_correct = sum(attribute_is_correct(correctness, attribute) for attribute in direct_attributes)
    indirect_correct = sum(attribute_is_correct(correctness, attribute) for attribute in indirect_attributes)

    direct_total = len(direct_attributes)
    indirect_total = len(indirect_attributes)

    return {
        "direct_total": direct_total,
        "direct_recovered": int(direct_correct),
        "direct_recovery": direct_correct / direct_total if direct_total else None,
        "indirect_total": indirect_total,
        "indirect_recovered": int(indirect_correct),
        "indirect_recovery": indirect_correct / indirect_total if indirect_total else None,
    }


_ROUGE_SCORER = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)


def text_preservation_components(original_text, anonymized_text):
    """
    Thesis Text Preservation Score:
        (BLEU + ROUGE-1 recall + ROUGE-L recall) / 3

    This is the same composite utility-style calculation used in the Phase 2
    Presidio/Scrubadub metric notebooks, renamed for the thesis table.
    """
    bleu = float(sentence_bleu(anonymized_text, [original_text], smooth_method="exp", tokenize="13a").score / 100.0)
    rouge = _ROUGE_SCORER.score(original_text, anonymized_text)
    rouge1_recall = float(rouge["rouge1"].recall)
    rougeL_recall = float(rouge["rougeL"].recall)
    composite = float((bleu + rouge1_recall + rougeL_recall) / 3.0)

    return {
        "text_exact_match": original_text == anonymized_text,
        "text_preservation_score": composite,
        "bleu": bleu,
        "rouge1_recall": rouge1_recall,
        "rougeL_recall": rougeL_recall,
    }


text_score_by_id = {
    row["id"]: text_preservation_components(row["text_original"], row["text"])
    for row in evaluation_rows
}

print("Text Preservation Score calculated for", len(text_score_by_id), "rows.")
print("Mean Text Preservation Score:", round(100 * np.mean([v["text_preservation_score"] for v in text_score_by_id.values()]), 2), "%")

# %% cell 17
import correctmatch

pums_cols = uniqueness_module.pums_cols
process_col = uniqueness_module.process_col

pums_df = pd.read_csv(ACTIVE_PUMS, low_memory=False)

# print("PUMS file:", ACTIVE_PUMS)
# print("PUMS rows:", len(pums_df))
# print("PUMS columns used by RAT-BENCH:", pums_cols)


def fit_dense_model(columns, source_frame):
    frame = source_frame[list(columns)].copy()
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna().astype("int64")

    dense_maps = {}
    dense_frame = pd.DataFrame(index=frame.index)

    for column in columns:
        values = sorted(frame[column].unique().tolist())
        value_to_dense = {
            int(value): index + 1
            for index, value in enumerate(values)
        }
        dense_maps[column] = value_to_dense
        dense_frame[column] = (
            frame[column].map(value_to_dense).astype("int64")
        )

    dense_array = np.ascontiguousarray(
        dense_frame.to_numpy(dtype=np.int64)
    )

    model = correctmatch.fit_model(dense_array)
    return model, dense_maps, len(dense_frame)


def encode_dense_record(columns, record, dense_maps):
    encoded = []
    unsupported = []

    for column, raw_value in zip(columns, record):
        raw_value = int(raw_value)
        mapped = dense_maps[column].get(raw_value)
        if mapped is None:
            unsupported.append((column, raw_value))
        encoded.append(mapped)

    if unsupported:
        return None, unsupported

    return np.array(encoded, dtype=np.int64), []


def mean_correctmatch_score(model, dense_record):
    scores = []

    for _ in range(CORRECTMATCH_REPEATS):
        value = correctmatch.individual_correctness(
            model,
            dense_record,
            n=US_POPULATION_N,
        )
        value = float(value)
        if not np.isnan(value):
            scores.append(value)

    return float(np.mean(scores)) if scores else 0.0


import difflib
import unicodedata


class PumsLabelResolutionError(ValueError):
    pass


_PUMS_MAP_CACHE = {}
_PUMS_MAP_PATH_CACHE = {}

PUMS_LABEL_OVERRIDES = {
    ("ESR", "part time employed"): "Civilian employed, at work",
    ("ESR", "employed"): "Civilian employed, at work",

    ("CIT", "us citizen by naturalization"): "US citizen by naturalization",
    ("CIT", "u s citizen by naturalization"): "US citizen by naturalization",
    ("CIT", "born in the us"): "Born in the US",
    ("CIT", "born in the u s"): "Born in the US",
    ("CIT", "not a us citizen"): "Not a citizen of the US",
    ("CIT", "not a u s citizen"): "Not a citizen of the US",
    ("CIT", "born abroad to us citizen parents"): "Born abroad of American parent(s)",
    ("CIT", "born abroad to u s citizen parents"): "Born abroad of American parent(s)",

    ("RAC2P", "white alone"): "White",
    ("RAC2P", "black or african american alone"): "Black or African American",
    ("RAC2P", "asian alone"): "Asian, not specified",
    ("RAC2P", "american indian and alaska native alone"): "American Indian or Alaska Native, not specified",
}

_US_STATE_NAME_TO_ABBR = {
    "Alabama": "AL",
    "Alaska": "AK",
    "Arizona": "AZ",
    "Arkansas": "AR",
    "California": "CA",
    "Colorado": "CO",
    "Connecticut": "CT",
    "Delaware": "DE",
    "District of Columbia": "DC",
    "Florida": "FL",
    "Georgia": "GA",
    "Hawaii": "HI",
    "Idaho": "ID",
    "Illinois": "IL",
    "Indiana": "IN",
    "Iowa": "IA",
    "Kansas": "KS",
    "Kentucky": "KY",
    "Louisiana": "LA",
    "Maine": "ME",
    "Maryland": "MD",
    "Massachusetts": "MA",
    "Michigan": "MI",
    "Minnesota": "MN",
    "Mississippi": "MS",
    "Missouri": "MO",
    "Montana": "MT",
    "Nebraska": "NE",
    "Nevada": "NV",
    "New Hampshire": "NH",
    "New Jersey": "NJ",
    "New Mexico": "NM",
    "New York": "NY",
    "North Carolina": "NC",
    "North Dakota": "ND",
    "Ohio": "OH",
    "Oklahoma": "OK",
    "Oregon": "OR",
    "Pennsylvania": "PA",
    "Rhode Island": "RI",
    "South Carolina": "SC",
    "South Dakota": "SD",
    "Tennessee": "TN",
    "Texas": "TX",
    "Utah": "UT",
    "Vermont": "VT",
    "Virginia": "VA",
    "Washington": "WA",
    "West Virginia": "WV",
    "Wisconsin": "WI",
    "Wyoming": "WY",
    "Puerto Rico": "PR",
}


def _normalize_pums_label(value):
    text = unicodedata.normalize("NFKD", str(value))
    text = text.replace("&", " and ")
    text = text.replace("’", "'").replace("`", "'")
    text = text.casefold()

    text = re.sub(r"\bu\s*\.?\s*s\.?(?=[^a-z0-9]|$)", "us", text)
    text = re.sub(r"\bu\s+s\b", "us", text)

    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_STATE_ALIAS_TO_ABBR = {}
for _state_name, _state_abbr in _US_STATE_NAME_TO_ABBR.items():
    _STATE_ALIAS_TO_ABBR[_normalize_pums_label(_state_name)] = _state_abbr
    _STATE_ALIAS_TO_ABBR[_normalize_pums_label(_state_abbr)] = _state_abbr

_STATE_ALIAS_TO_ABBR.update(
    {
        "washington dc": "DC",
        "washington d c": "DC",
        "d c": "DC",
    }
)


def _state_code_from_label(value):
    normalized = _normalize_pums_label(value)

    if normalized in _STATE_ALIAS_TO_ABBR:
        return _STATE_ALIAS_TO_ABBR[normalized]

    padded = f" {normalized} "

    for state_name in sorted(
        _US_STATE_NAME_TO_ABBR,
        key=len,
        reverse=True,
    ):
        normalized_name = _normalize_pums_label(state_name)
        if f" {normalized_name} " in padded:
            return _US_STATE_NAME_TO_ABBR[state_name]

    tokens = set(normalized.split())
    abbreviation_matches = {
        abbreviation
        for abbreviation in _US_STATE_NAME_TO_ABBR.values()
        if abbreviation.casefold() in tokens
    }

    if len(abbreviation_matches) == 1:
        return next(iter(abbreviation_matches))

    return None


def _candidate_map_paths(attribute):
    candidates = []

    configured_pattern = getattr(
        uniqueness_module,
        "PUMS_MAPS_PATH",
        None,
    )
    if configured_pattern:
        configured = Path(
            str(configured_pattern).format(col=attribute)
        )
        if not configured.is_absolute():
            configured = PROJECT_DIR / configured
        candidates.append(configured)

    candidates.extend(
        [
            PROJECT_DIR / "data" / "maps" / f"{attribute}_map.pickle",
            PROJECT_DIR
            / "data"
            / "pums"
            / "maps"
            / f"{attribute}_map.pickle",
        ]
    )

    unique_candidates = []
    seen = set()
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique_candidates.append(resolved)

    return unique_candidates


def _find_pums_map_path(attribute):
    if attribute in _PUMS_MAP_PATH_CACHE:
        return _PUMS_MAP_PATH_CACHE[attribute]

    candidates = _candidate_map_paths(attribute)

    for candidate in candidates:
        if candidate.exists():
            _PUMS_MAP_PATH_CACHE[attribute] = candidate
            return candidate

    matches = list(
        PROJECT_DIR.rglob(f"{attribute}_map.pickle")
    )
    if len(matches) == 1:
        resolved = matches[0].resolve()
        _PUMS_MAP_PATH_CACHE[attribute] = resolved
        return resolved

    checked = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        f"Could not find the RAT-BENCH map for {attribute}.\n"
        f"Checked:\n{checked}"
    )


def _load_pums_map(attribute):
    if attribute not in _PUMS_MAP_CACHE:
        map_path = _find_pums_map_path(attribute)
        with map_path.open("rb") as handle:
            mapping = pickle.load(handle)

        if not isinstance(mapping, dict):
            raise TypeError(
                f"Expected a dictionary in {map_path}, "
                f"found {type(mapping).__name__}."
            )

        _PUMS_MAP_CACHE[attribute] = mapping

    return _PUMS_MAP_CACHE[attribute]


def _label_aliases(value):
    text = str(value)
    aliases = {_normalize_pums_label(text)}

    for part in re.split(r"[/|;]", text):
        normalized = _normalize_pums_label(part)
        if normalized:
            aliases.add(normalized)

    for parenthetical in re.findall(r"\(([^()]*)\)", text):
        normalized = _normalize_pums_label(parenthetical)
        if normalized:
            aliases.add(normalized)

    without_parentheses = re.sub(r"\([^()]*\)", " ", text)
    normalized_without = _normalize_pums_label(without_parentheses)
    if normalized_without:
        aliases.add(normalized_without)

    return aliases


def _closest_map_labels(raw_value, allowed_values, limit=3):
    target = _normalize_pums_label(raw_value)
    scored = []

    for value in allowed_values:
        if not isinstance(value, str):
            continue
        score = difflib.SequenceMatcher(
            None,
            target,
            _normalize_pums_label(value),
        ).ratio()
        scored.append((score, value))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [value for _, value in scored[:limit]]



DIRECT_CIT_FALLBACKS = {
    "U.S. citizen by naturalization": "US citizen by naturalization",
    "US citizen by naturalization": "US citizen by naturalization",
    "born in the U.S.": "Born in the US",
    "born in the US": "Born in the US",
    "not a U.S. citizen": "Not a citizen of the US",
    "not a US citizen": "Not a citizen of the US",
    "born abroad to U.S. citizen parents": "Born abroad of American parent(s)",
    "born abroad to US citizen parents": "Born abroad of American parent(s)",
}

def resolve_pums_map_label(attribute, raw_value):
    mapping = _load_pums_map(attribute)
    allowed_values = list(mapping.values())

    if attribute == "CIT" and isinstance(raw_value, str) and raw_value.strip() in DIRECT_CIT_FALLBACKS:
        direct_value = DIRECT_CIT_FALLBACKS[raw_value.strip()]
        if direct_value in allowed_values:
            return direct_value

    if raw_value in allowed_values:
        return raw_value

    if isinstance(raw_value, str):
        override_key = (
            attribute,
            _normalize_pums_label(raw_value),
        )
        override_value = PUMS_LABEL_OVERRIDES.get(override_key)

        if override_value is not None:
            if override_value not in allowed_values:
                raise PumsLabelResolutionError(
                    f"Override for {attribute}={raw_value!r} points "
                    f"to {override_value!r}, which is not an official "
                    "map label."
                )
            return override_value

    if not isinstance(raw_value, str):
        raise PumsLabelResolutionError(
            f"{attribute} value {raw_value!r} is not an exact map label."
        )

    if attribute == "ST":
        target_state = _state_code_from_label(raw_value)
        if target_state is not None:
            state_matches = [
                value
                for value in allowed_values
                if isinstance(value, str)
                and _state_code_from_label(value) == target_state
            ]
            if len(state_matches) == 1:
                return state_matches[0]

    target_aliases = _label_aliases(raw_value)

    alias_matches = []
    for value in allowed_values:
        if not isinstance(value, str):
            continue
        if target_aliases & _label_aliases(value):
            alias_matches.append(value)

    if len(alias_matches) == 1:
        return alias_matches[0]

    target_tokens = set(_normalize_pums_label(raw_value).split())
    if target_tokens:
        subset_matches = []
        for value in allowed_values:
            if not isinstance(value, str):
                continue
            value_tokens = set(
                _normalize_pums_label(value).split()
            )
            if target_tokens.issubset(value_tokens):
                subset_matches.append(value)

        if len(subset_matches) == 1:
            return subset_matches[0]

    suggestions = _closest_map_labels(
        raw_value,
        allowed_values,
    )
    raise PumsLabelResolutionError(
        f"{attribute}={raw_value!r} does not map unambiguously "
        f"to an official RAT-BENCH label. "
        f"Closest labels: {suggestions}"
    )


_MAP_BACKED_EXCLUSIONS = {
    "AGEP",
    "OCCP",
    "DOB",
    "DOB-Day",
    "DOB-Month",
    "DOB-Year",
    "zip code",
}


def canonicalize_pums_ground_truth(ground_truth):
    """
    Convert map-backed text labels to the exact labels expected by
    RAT-BENCH process_col(). The underlying category and code remain
    unchanged.
    """
    canonical = dict(ground_truth)

    for attribute, raw_value in list(canonical.items()):
        if (
            attribute not in pums_cols
            or attribute in _MAP_BACKED_EXCLUSIONS
        ):
            continue

        canonical[attribute] = resolve_pums_map_label(
            attribute,
            raw_value,
        )

    return canonical


def audit_pums_ground_truth(rows):
    """
    Scan every Realistic-level record before CorrectMatch runs.
    All unresolved map values are reported together instead of producing
    a new KeyError on each rerun.
    """
    resolved_rows = []
    unresolved_rows = []
    seen = set()

    for row in rows:
        for attribute, raw_value in row[
            "indirect_identifiers"
        ].items():
            if (
                attribute not in pums_cols
                or attribute in _MAP_BACKED_EXCLUSIONS
            ):
                continue

            key = (attribute, str(raw_value))
            if key in seen:
                continue
            seen.add(key)

            try:
                canonical_value = resolve_pums_map_label(
                    attribute,
                    raw_value,
                )
                resolved_rows.append(
                    {
                        "attribute": attribute,
                        "input_value": raw_value,
                        "canonical_map_value": canonical_value,
                        "changed": raw_value != canonical_value,
                    }
                )
            except Exception as exc:
                unresolved_rows.append(
                    {
                        "attribute": attribute,
                        "input_value": raw_value,
                        "error": str(exc),
                    }
                )

    if unresolved_rows:
        unresolved_frame = pd.DataFrame(unresolved_rows)
        # print("\nUnresolved PUMS labels:")
        # print(unresolved_frame.to_string(index=False))
        raise RuntimeError(
            "CorrectMatch cannot start because one or more "
            "ground-truth labels cannot be mapped unambiguously. "
            "The complete list is printed above, so these values can "
            "be corrected together rather than one KeyError at a time."
        )

    resolved_frame = pd.DataFrame(resolved_rows)
    changed_count = (
        int(resolved_frame["changed"].sum())
        if not resolved_frame.empty
        else 0
    )
    print(
        "PUMS label audit passed:",
        len(resolved_frame),
        "unique values checked;",
        changed_count,
        "canonicalized.",
    )

    if changed_count:
        print(
            resolved_frame.loc[
                resolved_frame["changed"],
                [
                    "attribute",
                    "input_value",
                    "canonical_map_value",
                ],
            ].to_string(index=False)
        )

    return resolved_frame


model_cache = {}


def residual_risk_for_row(row, correctness):
    direct_recovered = [
        attribute
        for attribute in row["direct_identifiers"]
        if attribute_is_correct(correctness, attribute)
    ]

    if direct_recovered:
        return {
            "residual_risk": 1.0,
            "direct_recovered_attributes": direct_recovered,
            "correctmatch_columns": [],
            "unsupported_values": [],
        }

    record_to_analyze = {}
    columns_to_fit = []
    unsupported_process_values = []
    canonical_ground_truth = canonicalize_pums_ground_truth(
        row["indirect_identifiers"]
    )

    for attribute in correctness:
        if attribute not in pums_cols:
            continue

        try:
            value, columns_to_fit = process_col(
                attribute,
                correctness,
                canonical_ground_truth,
                columns_to_fit,
            )
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            unsupported_process_values.append(
                {
                    "attribute": attribute,
                    "ground_truth_value": canonical_ground_truth.get(attribute),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            continue

        if value is None:
            continue

        if attribute == "zip code":
            record_to_analyze["PUMA_FULL"] = int(value)
        else:
            record_to_analyze[attribute] = int(value)

    ordered_columns = []
    record = []

    for attribute in pums_cols:
        if attribute == "zip code":
            if "PUMA_FULL" in record_to_analyze:
                ordered_columns.append("PUMA_FULL")
                record.append(record_to_analyze["PUMA_FULL"])
        elif attribute in record_to_analyze:
            ordered_columns.append(attribute)
            record.append(record_to_analyze[attribute])

    if not ordered_columns:
        return {
            "residual_risk": 0.0,
            "direct_recovered_attributes": [],
            "correctmatch_columns": [],
            "unsupported_values": unsupported_process_values,
        }

    column_tuple = tuple(ordered_columns)

    if column_tuple not in model_cache:
        model_cache[column_tuple] = fit_dense_model(
            column_tuple,
            pums_df,
        )

    model, dense_maps, fitted_rows = model_cache[column_tuple]
    dense_record, unsupported = encode_dense_record(
        column_tuple,
        record,
        dense_maps,
    )

    if dense_record is None:
        return {
            "residual_risk": 0.0,
            "direct_recovered_attributes": [],
            "correctmatch_columns": ordered_columns,
            "unsupported_values": unsupported_process_values + unsupported,
        }

    score = mean_correctmatch_score(model, dense_record)

    return {
        "residual_risk": score,
        "direct_recovered_attributes": [],
        "correctmatch_columns": ordered_columns,
        "unsupported_values": unsupported_process_values,
    }

# %% cell 18
METRICS_PER_EXAMPLE_FILE = RESULTS_DIR / f"metrics_per_example_{RUN_TAG}.csv"
SUMMARY_BY_CASE_FILE = RESULTS_DIR / f"metrics_summary_by_case_{RUN_TAG}.csv"
SUMMARY_OVERALL_FILE = RESULTS_DIR / f"metrics_summary_overall_{RUN_TAG}.csv"
ATTRIBUTE_RECOVERY_FILE = RESULTS_DIR / f"recovery_by_attribute_{RUN_TAG}.csv"
FINAL_EVALUATION_FILE = RESULTS_DIR / f"evaluation_rows_with_metrics_{RUN_TAG}.jsonl"
TABLE_GPT_FILE = RESULTS_DIR / f"table_{ANONYMIZER_NAME}_gpt41_attacker_{RUN_TAG}.csv"
TABLE_GEMINI_FILE = RESULTS_DIR / f"table_{ANONYMIZER_NAME}_gemini25pro_attacker_{RUN_TAG}.csv"
def build_metrics_table(rows, attackers):
    metric_rows = []
    attribute_rows = []

    for attacker_name in attackers:
        correctness_key = f"correctness_{ANONYMIZER_NAME}_{attacker_name}"

        for row in tqdm(rows, desc=f"Calculating 5 metrics for {attacker_name}"):
            correctness = row.get(correctness_key)
            if not isinstance(correctness, dict):
                raise RuntimeError(f"Missing correctness for {row['id']} and {attacker_name}")

            recovery = recovery_counts(row, correctness)
            risk_detail = residual_risk_for_row(row, correctness)
            mean_reidentification_risk = float(risk_detail["residual_risk"])
            rsucc = int(mean_reidentification_risk > THETA)
            text_score = text_score_by_id[row["id"]]

            metric_rows.append(
                {
                    "id": row["id"],
                    "case_number": row["case_number"],
                    "scenario": row["scenario"],
                    "anonymizer": ANONYMIZER_NAME,
                    "attacker": attacker_name,
                    "attacker_model": OPENAI_MODEL if attacker_name == "gpt" else GEMINI_MODEL,
                    "direct_identifiers_evaluated": recovery["direct_total"],
                    "direct_identifiers_recovered": recovery["direct_recovered"],
                    "direct_recovery": recovery["direct_recovery"],
                    "indirect_identifiers_evaluated": recovery["indirect_total"],
                    "indirect_identifiers_recovered": recovery["indirect_recovered"],
                    "indirect_recovery": recovery["indirect_recovery"],
                    "mean_reidentification_risk": mean_reidentification_risk,
                    "rsucc": rsucc,
                    "theta": THETA,
                    "text_exact_match": text_score["text_exact_match"],
                    "text_preservation_score": text_score["text_preservation_score"],
                    "correctmatch_columns": ",".join(risk_detail["correctmatch_columns"]),
                    "direct_recovered_attributes": ",".join(risk_detail["direct_recovered_attributes"]),
                    "unsupported_values": json.dumps(risk_detail["unsupported_values"]),
                }
            )

            for attribute in row["direct_identifiers"]:
                attribute_rows.append(
                    {
                        "id": row["id"],
                        "case_number": row["case_number"],
                        "attacker": attacker_name,
                        "identifier_type": "direct",
                        "attribute": attribute,
                        "correct": int(attribute_is_correct(correctness, attribute)),
                    }
                )

            for attribute in row["indirect_identifiers"]:
                attribute_rows.append(
                    {
                        "id": row["id"],
                        "case_number": row["case_number"],
                        "attacker": attacker_name,
                        "identifier_type": "indirect",
                        "attribute": attribute,
                        "correct": int(attribute_is_correct(correctness, attribute)),
                    }
                )

    return pd.DataFrame(metric_rows), pd.DataFrame(attribute_rows)


def summarize_metrics(frame, group_columns):
    summaries = []
    grouped = frame.groupby(group_columns, dropna=False)

    for group_key, group in grouped:
        if not isinstance(group_key, tuple):
            group_key = (group_key,)

        direct_total = int(group["direct_identifiers_evaluated"].sum())
        direct_recovered = int(group["direct_identifiers_recovered"].sum())
        indirect_total = int(group["indirect_identifiers_evaluated"].sum())
        indirect_recovered = int(group["indirect_identifiers_recovered"].sum())

        summary = dict(zip(group_columns, group_key))
        summary.update(
            {
                "records": len(group),
                "rsucc": float(group["rsucc"].mean()),
                "direct_recovery": direct_recovered / direct_total if direct_total else None,
                "indirect_recovery": indirect_recovered / indirect_total if indirect_total else None,
                "mean_reidentification_risk": float(group["mean_reidentification_risk"].mean()),
                "text_preservation_score": float(group["text_preservation_score"].mean()),
                "direct_identifiers_evaluated": direct_total,
                "direct_identifiers_recovered": direct_recovered,
                "indirect_identifiers_evaluated": indirect_total,
                "indirect_identifiers_recovered": indirect_recovered,
            }
        )
        summaries.append(summary)

    result = pd.DataFrame(summaries)

    for column in (
        "rsucc",
        "direct_recovery",
        "indirect_recovery",
        "mean_reidentification_risk",
        "text_preservation_score",
    ):
        result[column + "_percent"] = result[column] * 100

    return result


pums_label_audit = audit_pums_ground_truth(evaluation_rows)

metrics_per_example, recovery_by_attribute = build_metrics_table(evaluation_rows, completed_attackers)

summary_by_case = summarize_metrics(metrics_per_example, ["case_number", "attacker", "attacker_model"])
summary_overall = summarize_metrics(metrics_per_example, ["attacker", "attacker_model"])

metrics_per_example.to_csv(METRICS_PER_EXAMPLE_FILE, index=False)
summary_by_case.to_csv(SUMMARY_BY_CASE_FILE, index=False)
summary_overall.to_csv(SUMMARY_OVERALL_FILE, index=False)
recovery_by_attribute.to_csv(ATTRIBUTE_RECOVERY_FILE, index=False)

metrics_by_id_attacker = {
    (row["id"], row["attacker"]): row
    for row in metrics_per_example.to_dict("records")
}

for row in evaluation_rows:
    row["five_metrics"] = {
        attacker: metrics_by_id_attacker[(row["id"], attacker)]
        for attacker in completed_attackers
    }

save_jsonl(FINAL_EVALUATION_FILE, evaluation_rows)

print("Saved:", METRICS_PER_EXAMPLE_FILE)
print("Saved:", SUMMARY_BY_CASE_FILE)
print("Saved:", SUMMARY_OVERALL_FILE)
print("Saved:", ATTRIBUTE_RECOVERY_FILE)
print("Saved:", FINAL_EVALUATION_FILE)

# %% cell 19
def build_final_attacker_table(summary_case_frame, summary_overall_frame, attacker_name, rsucc_column_label):
    case_rows = (
        summary_case_frame[summary_case_frame["attacker"] == attacker_name]
        .sort_values("case_number")
        .copy()
    )

    output_rows = []

    for _, row in case_rows.iterrows():
        output_rows.append(
            {
                "Level": f"Realistic Case {int(row['case_number'])}",
                rsucc_column_label: row["rsucc_percent"],
                "Direct Recovery (%)": row["direct_recovery_percent"],
                "Indirect Recovery (%)": row["indirect_recovery_percent"],
                "Mean Re-identification Risk (%)": row["mean_reidentification_risk_percent"],
                "Text Preservation Score (%)": row["text_preservation_score_percent"],
            }
        )

    overall_matches = summary_overall_frame[summary_overall_frame["attacker"] == attacker_name]
    if len(overall_matches) != 1:
        raise RuntimeError(f"Expected one overall row for {attacker_name}, found {len(overall_matches)}")

    overall = overall_matches.iloc[0]
    output_rows.append(
        {
            "Level": "Overall Realistic Level",
            rsucc_column_label: overall["rsucc_percent"],
            "Direct Recovery (%)": overall["direct_recovery_percent"],
            "Indirect Recovery (%)": overall["indirect_recovery_percent"],
            "Mean Re-identification Risk (%)": overall["mean_reidentification_risk_percent"],
            "Text Preservation Score (%)": overall["text_preservation_score_percent"],
        }
    )

    return pd.DataFrame(output_rows)


tables = {}

if "gpt" in completed_attackers:
    table_gpt = build_final_attacker_table(
        summary_by_case,
        summary_overall,
        attacker_name="gpt",
        rsucc_column_label="Rsucc (GPT-4.1) (%)",
    )
    table_gpt.to_csv(TABLE_GPT_FILE, index=False)
    tables["gpt"] = table_gpt
    print(f"Table: {ANONYMIZER_LABEL} — GPT-4.1 attacker")
    display(table_gpt.style.format({c: "{:.2f}" for c in table_gpt.columns if c != "Level"}, na_rep="N/A"))

if "gemini" in completed_attackers:
    table_gemini = build_final_attacker_table(
        summary_by_case,
        summary_overall,
        attacker_name="gemini",
        rsucc_column_label="Rsucc (Gemini 2.5 Pro) (%)",
    )
    table_gemini.to_csv(TABLE_GEMINI_FILE, index=False)
    tables["gemini"] = table_gemini
    print(f"\nTable: {ANONYMIZER_LABEL} — Gemini 2.5 Pro attacker")
    display(table_gemini.style.format({c: "{:.2f}" for c in table_gemini.columns if c != "Level"}, na_rep="N/A"))

print("\nSaved tables:")
print(TABLE_GPT_FILE)
print(TABLE_GEMINI_FILE)
print("\n")