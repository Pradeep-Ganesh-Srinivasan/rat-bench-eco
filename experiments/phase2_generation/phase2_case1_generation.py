from __future__ import annotations

from pathlib import Path
from collections import Counter
from datetime import datetime
from getpass import getpass
import hashlib
import importlib
import importlib.util
import inspect
import contextlib
import io
import textwrap
import json
import os
import pickle
import random
import re
import shutil
import sys
import time

import numpy as np
import pandas as pd
from IPython.display import display, Markdown


DEFAULT_PROJECT_DIR = Path.home() / "Projects" / "Dissertation" / "rat-bench-main"
PROJECT_DIR = Path(os.environ.get("RAT_BENCH_PROJECT_DIR", DEFAULT_PROJECT_DIR)).expanduser().resolve()

if not PROJECT_DIR.exists():
    PROJECT_DIR = Path.cwd().resolve()

if not (PROJECT_DIR / "data").exists():
    raise FileNotFoundError(
        "Could not locate rat-bench-main. Open this notebook from the "
        "repository root or set RAT_BENCH_PROJECT_DIR."
    )

os.chdir(PROJECT_DIR)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

DATA_DIR = PROJECT_DIR / "data"
SYNTHETIC_DIR = PROJECT_DIR / "synthetic_data_generation"

SEED = 42
N_RECORDS = 100
CASE_TYPE = "case_1_split_turns"
CASE1_CFG = {
    "level": 4,
    "source_style_level": 2,
    "word_min": 750,
    "word_max": 1000,
    "description": "Every selected identifier is expressed through cross-turn accumulation.",
}

INDIRECT_TYPES = ["ST", "SEX", "DOB", "RAC2P", "MAR", "SCHL", "ESR", "OCCP", "CIT"]

CASE1_PRODUCTION_DIRECT_COUNTS = {
    "address": 65,
    "email": 15,
    "phone number": 7,
    "SSN": 7,
    "credit card number": 6,
}
PRODUCTION_SCENARIO_COUNTS = {
    "Medical consultation": 34,
    "Meeting transcript": 33,
    "Chatbot conversation": 33,
}
assert sum(CASE1_PRODUCTION_DIRECT_COUNTS.values()) == N_RECORDS
assert sum(PRODUCTION_SCENARIO_COUNTS.values()) == N_RECORDS

CASE1_SCENARIO_ELIGIBILITY = {
    "address": list(PRODUCTION_SCENARIO_COUNTS),
    "email": list(PRODUCTION_SCENARIO_COUNTS),
    "phone number": ["Medical consultation", "Chatbot conversation"],
    "SSN": ["Medical consultation", "Chatbot conversation"],
    "credit card number": ["Medical consultation", "Chatbot conversation"],
}
assert set(CASE1_SCENARIO_ELIGIBILITY) == set(CASE1_PRODUCTION_DIRECT_COUNTS)

DIRECT_TYPES = ["name", "email", "phone number", "address", "SSN", "credit card number"]

SOURCE_FILE_CANDIDATES = [
    SYNTHETIC_DIR / "weighted_sampling_.py",
    SYNTHETIC_DIR / "weighted_sampling.py",
]
source_override = os.environ.get("RAT_BENCH_WEIGHTED_SAMPLING_SOURCE", "").strip()
if source_override:
    SOURCE_FILE_CANDIDATES.insert(0, Path(source_override).expanduser().resolve())

SOURCE_SELECTOR_FILE = next((p for p in SOURCE_FILE_CANDIDATES if p.exists()), None)
if SOURCE_SELECTOR_FILE is None:
    matches = sorted(PROJECT_DIR.rglob("weighted_sampling*.py"))
    if len(matches) == 1:
        SOURCE_SELECTOR_FILE = matches[0]
    elif not matches:
        raise FileNotFoundError("Could not find weighted_sampling_.py in the local RAT-BENCH repository.")
    else:
        raise RuntimeError(
            "Multiple weighted-sampling source files were found. Set "
            "RAT_BENCH_WEIGHTED_SAMPLING_SOURCE to the exact updated file:\n"
            + "\n".join(str(p) for p in matches)
        )

PROMPT_FILE = SYNTHETIC_DIR / "prompts_realistic.py"
if not PROMPT_FILE.exists():
    raise FileNotFoundError(PROMPT_FILE)

STAGE_DIR = DATA_DIR / "hf_realistic_case1_source_selector_gpt41"
STAGE_DIR.mkdir(parents=True, exist_ok=True)

SHARED_SELECTOR_OUTPUT = DATA_DIR / "pums" / "pums_pwgtp_sample_100.csv"
SHARED_SELECTOR_CORRECTNESS = DATA_DIR / "pums" / "correctness_dict_pwgtp.pkl"

CASE1_ARCHIVED_PROFILE_FILE = STAGE_DIR / "pums_pwgtp_sample_100_case1.csv"
CASE1_ARCHIVED_CORRECTNESS_FILE = STAGE_DIR / "correctness_dict_pwgtp_case1.pkl"
CASE1_CORRECTNESS_AUDIT_CSV = STAGE_DIR / "case1_source_correctness_audit.csv"
CASE1_SELECTION_METADATA_JSON = STAGE_DIR / "case1_source_selection_metadata.json"
CASE1_SELECTION_LOG = STAGE_DIR / "weighted_sampling_english_stdout_case1.log"

PROFILE_CHECKPOINT = STAGE_DIR / "case1_source_selected_profiles.jsonl"
PROFILE_AUDIT_CSV = STAGE_DIR / "case1_source_selected_profiles_audit.csv"
GENERATION_CHECKPOINT = STAGE_DIR / "case1_gpt41_generation_checkpoint.jsonl"
API_CALL_LEDGER = STAGE_DIR / "case1_gpt41_api_call_ledger.jsonl"
FINAL_JSONL = STAGE_DIR / "level_4_case1.jsonl"
FINAL_REVIEW_CSV = STAGE_DIR / "case1_final_human_review.csv"
RUN_METADATA_JSON = STAGE_DIR / "case1_run_metadata.json"

CASE1_MODEL = "gpt-4.1"
CASE1_PROMPT_VERSION = "case1-source-selector-gpt41-2026-07-14-v1"
CASE1_MAX_OUTPUT_TOKENS = 7000
CASE1_REQUESTS_PER_MINUTE = 2
CASE1_MIN_SECONDS_BETWEEN_CALLS = 60 / CASE1_REQUESTS_PER_MINUTE
CASE1_MAX_API_RETRIES = 3

INPUT_USD_PER_1M_TOKENS = 2.00
OUTPUT_USD_PER_1M_TOKENS = 8.00

RUN_SOURCE_PROFILE_SELECTION = True
RUN_CASE1_GENERATION = True 
STRICT_CORRECTNESS_THRESHOLD = 0.9
RUN_CASE1_EMAIL_GENERATION = True 


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


SOURCE_SELECTOR_SHA256 = sha256_file(SOURCE_SELECTOR_FILE)
PROMPT_FILE_SHA256 = sha256_file(PROMPT_FILE)

# print("Project:", PROJECT_DIR)
# print("Updated selector source:", SOURCE_SELECTOR_FILE)
# print("Selector SHA-256:", SOURCE_SELECTOR_SHA256)
# print("Prompt module:", PROMPT_FILE)
# print("Stage output:", STAGE_DIR)


# %% cell 2

def import_module_from_path(module_name: str, path: Path):
    """The notebook calls the selector from the exact local source file. 
    No sampling implementation is copied into this notebook."""
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


weighted_sampling_source = import_module_from_path(
    "ratbench_updated_weighted_sampling_source_case1", SOURCE_SELECTOR_FILE
)

SOURCE_SELECTOR_FUNCTION = getattr(weighted_sampling_source, "english", None)
if not callable(SOURCE_SELECTOR_FUNCTION):
    raise RuntimeError("Could not find a callable english() in the updated selector source.")

SOURCE_SELECTOR_SIGNATURE = inspect.signature(SOURCE_SELECTOR_FUNCTION)
required_parameters = [
    p for p in SOURCE_SELECTOR_SIGNATURE.parameters.values()
    if p.default is inspect.Parameter.empty
    and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
]
if required_parameters:
    raise RuntimeError(f"english() unexpectedly requires arguments: {SOURCE_SELECTOR_SIGNATURE}")

# print("Loaded selector function: english")
# print("Selector signature:", SOURCE_SELECTOR_SIGNATURE)
# print("Defined in:", inspect.getsourcefile(SOURCE_SELECTOR_FUNCTION))


# %% cell 3

class TeeStdout:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def build_callable_from_updated_source():
    """Load english() from source text, applying the same one-line ordering
    fix as the Case 3 patch (a diagnostic print references `identifiers`
    before it is assigned). This does not alter the sampling logic."""
    source_text = inspect.getsource(SOURCE_SELECTOR_FUNCTION)
    patch_applied = False

    misplaced_print = (
        '        print(f"{identifiers=}")\n'
        '        identifiers = random.sample'
    )
    corrected = '        identifiers = random.sample'

    if misplaced_print in source_text:
        source_text = source_text.replace(misplaced_print, corrected, 1)
        patch_applied = True

    namespace = dict(weighted_sampling_source.__dict__)
    exec(textwrap.dedent(source_text), namespace)
    return namespace["english"], patch_applied


def load_verified_case1_selection():
    required = [CASE1_ARCHIVED_PROFILE_FILE, CASE1_CORRECTNESS_AUDIT_CSV, CASE1_SELECTION_METADATA_JSON]
    if not all(p.exists() for p in required):
        return None

    try:
        metadata = json.loads(CASE1_SELECTION_METADATA_JSON.read_text(encoding="utf-8"))
        audit_df = pd.read_csv(CASE1_CORRECTNESS_AUDIT_CSV)
    except Exception:
        return None

    if not {"selection_order", "mean_correctness"}.issubset(audit_df.columns):
        return None
    if len(audit_df) != N_RECORDS:
        return None

    scores = pd.to_numeric(audit_df["mean_correctness"], errors="coerce")
    if scores.isna().any() or not bool((scores > STRICT_CORRECTNESS_THRESHOLD).all()):
        return None

    if metadata.get("profile_sha256") != sha256_file(CASE1_ARCHIVED_PROFILE_FILE):
        return None
    if metadata.get("selector_sha256") != SOURCE_SELECTOR_SHA256:
        return None
    if float(metadata.get("threshold", -1)) != float(STRICT_CORRECTNESS_THRESHOLD):
        return None

    profile_df = pd.read_csv(CASE1_ARCHIVED_PROFILE_FILE, low_memory=False)
    if len(profile_df) != N_RECORDS:
        return None

    return CASE1_ARCHIVED_PROFILE_FILE, audit_df


verified_selection = load_verified_case1_selection()
CASE1_SELECTION_EXECUTED = False

if verified_selection is None:
    if not RUN_SOURCE_PROFILE_SELECTION:
        raise RuntimeError("No verified theta > 0.9 Case 1 source selection exists. Set RUN_SOURCE_PROFILE_SELECTION = True.")


    if SHARED_SELECTOR_OUTPUT.exists():
        backup_stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        pre_overwrite_backup = DATA_DIR / "pums" / f"pums_pwgtp_sample_100_pre_case1_overwrite_{backup_stamp}.csv"
        shutil.copy2(SHARED_SELECTOR_OUTPUT, pre_overwrite_backup)
        # print(f"*** NOTE: {SHARED_SELECTOR_OUTPUT} already existed and is about to be overwritten by english(). ***")
        # print(f"*** Backed up its current contents to: {pre_overwrite_backup} ***")
        if SHARED_SELECTOR_CORRECTNESS.exists():
            pre_overwrite_backup_correctness = DATA_DIR / "pums" / f"correctness_dict_pwgtp_pre_case1_overwrite_{backup_stamp}.pkl"
            shutil.copy2(SHARED_SELECTOR_CORRECTNESS, pre_overwrite_backup_correctness)
            print(f"*** Also backed up: {pre_overwrite_backup_correctness} ***")

    selector_callable, source_print_patch_applied = build_callable_from_updated_source()

    random.seed(SEED)
    np.random.seed(SEED)

    print("Running the official RAT-BENCH english() weighted sampler for Case 1.")
    print(f"Required acceptance rule: mean individual correctness > {STRICT_CORRECTNESS_THRESHOLD} for every profile.")

    stdout_buffer = io.StringIO()
    tee = TeeStdout(sys.stdout, stdout_buffer)
    try:
        with contextlib.redirect_stdout(tee):
            selector_callable()
    finally:
        CASE1_SELECTION_LOG.write_text(stdout_buffer.getvalue(), encoding="utf-8")

    CASE1_SELECTION_EXECUTED = True

    if not SHARED_SELECTOR_OUTPUT.exists():
        raise FileNotFoundError(f"english() finished but did not write its output: {SHARED_SELECTOR_OUTPUT}")

    shared_df = pd.read_csv(SHARED_SELECTOR_OUTPUT, low_memory=False)
    if len(shared_df) != N_RECORDS:
        raise RuntimeError(f"Expected exactly {N_RECORDS} rows from english(); found {len(shared_df)}.")

    score_matches = re.findall(
        r"Found correctness\s*=\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)",
        stdout_buffer.getvalue(),
    )
    correctness_scores = [float(v) for v in score_matches]

    if len(correctness_scores) != N_RECORDS:
        raise RuntimeError(
            "Strict theta validation failed. english() reported "
            f"{len(correctness_scores)} accepted profiles above theta, not {N_RECORDS}. "
            "The selector's own fallback rows are deliberately rejected here, "
            "so Case 1 generation will not start."
        )

    below_or_equal = [s for s in correctness_scores if not s > STRICT_CORRECTNESS_THRESHOLD]
    if below_or_equal:
        raise RuntimeError(f"Strict theta validation failed. These accepted means were not > {STRICT_CORRECTNESS_THRESHOLD}: {below_or_equal}")

    shutil.copy2(SHARED_SELECTOR_OUTPUT, CASE1_ARCHIVED_PROFILE_FILE)
    if SHARED_SELECTOR_CORRECTNESS.exists():
        shutil.copy2(SHARED_SELECTOR_CORRECTNESS, CASE1_ARCHIVED_CORRECTNESS_FILE)

    correctness_audit_df = pd.DataFrame({
        "selection_order": range(1, N_RECORDS + 1),
        "mean_correctness": correctness_scores,
        "threshold": STRICT_CORRECTNESS_THRESHOLD,
        "passes_strict_threshold": True,
    })
    correctness_audit_df.to_csv(CASE1_CORRECTNESS_AUDIT_CSV, index=False)

    selection_metadata = {
        "created_at_utc": datetime.utcnow().isoformat() + "Z",
        "case_type": CASE_TYPE,
        "selector_source": str(SOURCE_SELECTOR_FILE),
        "selector_sha256": SOURCE_SELECTOR_SHA256,
        "source_print_patch_applied": source_print_patch_applied,
        "archived_profile_file": str(CASE1_ARCHIVED_PROFILE_FILE),
        "profile_sha256": sha256_file(CASE1_ARCHIVED_PROFILE_FILE),
        "threshold": STRICT_CORRECTNESS_THRESHOLD,
        "strict_rule": "mean_correctness > threshold, no fallback rows accepted",
        "accepted_profiles": len(correctness_scores),
        "minimum_mean_correctness": min(correctness_scores),
        "maximum_mean_correctness": max(correctness_scores),
        "seed": SEED,
        "openai_api_calls_during_sampling": 0,
    }
    CASE1_SELECTION_METADATA_JSON.write_text(json.dumps(selection_metadata, indent=2, sort_keys=True), encoding="utf-8")

    verified_selection = (CASE1_ARCHIVED_PROFILE_FILE, correctness_audit_df)

SOURCE_PROFILE_FILE, SOURCE_CORRECTNESS_AUDIT_DF = verified_selection
print("\nStrict Case 1 source selection verified.")
# print("Archived profiles:", SOURCE_PROFILE_FILE)
print("Accepted profiles:", len(SOURCE_CORRECTNESS_AUDIT_DF))
print("Minimum mean correctness:", SOURCE_CORRECTNESS_AUDIT_DF["mean_correctness"].min())


# %% cell 4
if verified_selection is not None and not CASE1_SELECTION_EXECUTED:
    print("\nNote: a verified theta > 0.9 Case 1 selection already exists on disk.")
    # print("Archived profiles:", SOURCE_PROFILE_FILE)
    print("Skipping..........")
else:
    FAILED_POSITION = 31          
    FAILED_INDEX = FAILED_POSITION - 1
    MAX_REPAIR_ATTEMPTS = 20

    original_df = pd.read_csv(
        SHARED_SELECTOR_OUTPUT,
        low_memory=False,
    )

    if len(original_df) != N_RECORDS:
        raise RuntimeError(
            f"Expected {N_RECORDS} rows in "
            f"{SHARED_SELECTOR_OUTPUT}; found {len(original_df)}."
        )

    if len(correctness_scores) != N_RECORDS - 1:
        raise RuntimeError(
            f"Expected 99 accepted scores before repair; "
            f"found {len(correctness_scores)}."
        )


    def build_one_profile_selector():
        """
        Rebuild english() so that only the outer 100-profile tqdm loop
        executes once.

        This avoids depending on the exact source formatting of
        tqdm(range(100)).
        """
        source_text = inspect.getsource(
            SOURCE_SELECTOR_FUNCTION
        )
        misplaced_print = (
            '        print(f"{identifiers=}")\n'
            '        identifiers = random.sample'
        )

        if misplaced_print in source_text:
            source_text = source_text.replace(
                misplaced_print,
                '        identifiers = random.sample',
                1,
            )

        namespace = dict(
            weighted_sampling_source.__dict__
        )

        original_tqdm = namespace.get("tqdm")

        if original_tqdm is None:
            raise RuntimeError(
                "The selector module does not expose tqdm."
            )

        def limit_outer_selector_iterable(iterable):
            """
            Truncate only the iterable whose length equals N_RECORDS.
            Other progress loops remain unchanged.
            """
            try:
                iterable_length = len(iterable)
            except TypeError:
                iterable_length = None

            if iterable_length == N_RECORDS:
                try:
                    return iterable[:1]
                except (TypeError, IndexError):
                    iterator = iter(iterable)

                    try:
                        return [next(iterator)]
                    except StopIteration:
                        return []

            return iterable

        if callable(original_tqdm):

            def one_profile_tqdm(
                iterable=None,
                *args,
                **kwargs,
            ):
                if iterable is None:
                    return original_tqdm(
                        *args,
                        **kwargs,
                    )

                return original_tqdm(
                    limit_outer_selector_iterable(
                        iterable
                    ),
                    *args,
                    **kwargs,
                )

            namespace["tqdm"] = one_profile_tqdm

        elif hasattr(original_tqdm, "tqdm"):
            original_tqdm_function = (
                original_tqdm.tqdm
            )

            def one_profile_tqdm(
                iterable=None,
                *args,
                **kwargs,
            ):
                if iterable is None:
                    return original_tqdm_function(
                        *args,
                        **kwargs,
                    )

                return original_tqdm_function(
                    limit_outer_selector_iterable(
                        iterable
                    ),
                    *args,
                    **kwargs,
                )

            class TqdmModuleProxy:
                def __getattr__(self, name):
                    if name == "tqdm":
                        return one_profile_tqdm

                    return getattr(
                        original_tqdm,
                        name,
                    )

            namespace["tqdm"] = TqdmModuleProxy()

        else:
            raise RuntimeError(
                "Could not identify how tqdm is imported "
                "inside weighted_sampling_.py."
            )

        exec(
            textwrap.dedent(source_text),
            namespace,
        )

        rebuilt_selector = namespace.get("english")

        if not callable(rebuilt_selector):
            raise RuntimeError(
                "Failed to rebuild english() from the "
                "updated selector source."
            )

        return rebuilt_selector


    one_profile_selector = build_one_profile_selector()

    identity_columns = [
        column
        for column in (
            "Unnamed: 0.1",
            "Unnamed: 0",
        )
        if column in original_df.columns
    ]

    if not identity_columns:
        identity_columns = [
            column
            for column in original_df.columns
            if column != "identifiers"
        ]


    def profile_identity(row):
        return tuple(
            None if pd.isna(row[column])
            else str(row[column])
            for column in identity_columns
        )


    kept_df = original_df.drop(
        index=FAILED_INDEX
    )

    existing_identities = {
        profile_identity(row)
        for _, row in kept_df.iterrows()
    }

    replacement_row = None
    replacement_score = None
    replacement_output = ""


    for attempt in range(
        1,
        MAX_REPAIR_ATTEMPTS + 1,
    ):
        repair_seed = SEED + 10_000 + attempt

        random.seed(repair_seed)
        np.random.seed(repair_seed)

        buffer = io.StringIO()
        tee = TeeStdout(
            sys.stdout,
            buffer,
        )

        print(
            f"\nRepair attempt "
            f"{attempt}/{MAX_REPAIR_ATTEMPTS} "
            f"(seed={repair_seed})"
        )

        with contextlib.redirect_stdout(tee):
            one_profile_selector()

        attempt_output = buffer.getvalue()

        score_match = re.search(
            r"Found correctness\s*=\s*"
            r"([0-9]+(?:\.[0-9]+)?"
            r"(?:[eE][+-]?[0-9]+)?)",
            attempt_output,
        )

        if score_match is None:
            print("Rejected: fallback candidate.")
            continue

        candidate_score = float(
            score_match.group(1)
        )

        if not (
            candidate_score
            > STRICT_CORRECTNESS_THRESHOLD
        ):
            print(
                "Rejected score:",
                candidate_score,
            )
            continue

        candidate_df = pd.read_csv(
            SHARED_SELECTOR_OUTPUT,
            low_memory=False,
        )

        if len(candidate_df) != 1:
            print(
                "Rejected: selector did not write "
                "exactly one row."
            )
            continue

        candidate_row = candidate_df.iloc[0]

        if (
            profile_identity(candidate_row)
            in existing_identities
        ):
            print(
                "Rejected: duplicate PUMS profile."
            )
            continue

        replacement_row = candidate_row
        replacement_score = candidate_score
        replacement_output = attempt_output

        print(
            "Accepted replacement score:",
            replacement_score,
        )
        break


    if replacement_row is None:
        raise RuntimeError(
            "No strict non-duplicate replacement "
            f"was found after {MAX_REPAIR_ATTEMPTS} "
            "attempts."
        )


    repaired_df = original_df.copy()

    for column in repaired_df.columns:
        repaired_df.at[
            FAILED_INDEX,
            column,
        ] = replacement_row.get(
            column,
            pd.NA,
        )


    repaired_df.to_csv(
        SHARED_SELECTOR_OUTPUT,
        index=False,
    )

    repaired_df.to_csv(
        CASE1_ARCHIVED_PROFILE_FILE,
        index=False,
    )


    correctness_scores.insert(
        FAILED_INDEX,
        replacement_score,
    )

    if len(correctness_scores) != N_RECORDS:
        raise RuntimeError(
            "Repair did not produce 100 ordered scores."
        )

    if not all(
        score > STRICT_CORRECTNESS_THRESHOLD
        for score in correctness_scores
    ):
        raise RuntimeError(
            "At least one profile is still not > 0.9."
        )


    correctness_audit_df = pd.DataFrame(
        {
            "selection_order": range(
                1,
                N_RECORDS + 1,
            ),
            "mean_correctness": correctness_scores,
            "threshold": (
                STRICT_CORRECTNESS_THRESHOLD
            ),
            "passes_strict_threshold": True,
            "repaired_profile": [
                position == FAILED_POSITION
                for position in range(
                    1,
                    N_RECORDS + 1,
                )
            ],
        }
    )

    correctness_audit_df.to_csv(
        CASE1_CORRECTNESS_AUDIT_CSV,
        index=False,
    )


    repair_log = (
        STAGE_DIR
        / (
            "case1_strict_repair_position_"
            f"{FAILED_POSITION}.log"
        )
    )

    repair_log.write_text(
        replacement_output,
        encoding="utf-8",
    )


    selection_metadata = {
        "created_at_utc": (
            datetime.utcnow().isoformat() + "Z"
        ),
        "case_type": CASE_TYPE,
        "selector_source": str(
            SOURCE_SELECTOR_FILE
        ),
        "selector_sha256": (
            SOURCE_SELECTOR_SHA256
        ),
        "archived_profile_file": str(
            CASE1_ARCHIVED_PROFILE_FILE
        ),
        "profile_sha256": sha256_file(
            CASE1_ARCHIVED_PROFILE_FILE
        ),
        "threshold": (
            STRICT_CORRECTNESS_THRESHOLD
        ),
        "strict_rule": (
            "mean_correctness > threshold"
        ),
        "accepted_profiles": N_RECORDS,
        "minimum_mean_correctness": min(
            correctness_scores
        ),
        "maximum_mean_correctness": max(
            correctness_scores
        ),
        "repaired_selection_position": (
            FAILED_POSITION
        ),
        "replacement_mean_correctness": (
            replacement_score
        ),
        "seed": SEED,
        "openai_api_calls_during_sampling": 0,
    }

    CASE1_SELECTION_METADATA_JSON.write_text(
        json.dumps(
            selection_metadata,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


    SOURCE_PROFILE_FILE = (
        CASE1_ARCHIVED_PROFILE_FILE
    )

    SOURCE_CORRECTNESS_AUDIT_DF = (
        correctness_audit_df
    )

    verified_selection = (
        SOURCE_PROFILE_FILE,
        SOURCE_CORRECTNESS_AUDIT_DF,
    )


    print("\n" + "=" * 72)
    print("CASE 1 STRICT REPAIR COMPLETE")
    print("=" * 72)
    print(
        "Repaired position:",
        FAILED_POSITION,
    )
    print(
        "Replacement score:",
        replacement_score,
    )
    print(
        "Minimum score:",
        min(correctness_scores),
    )
    print(
        "Profiles passing > 0.9:",
        len(correctness_scores),
        "/",
        N_RECORDS,
    )
    print(
        "Archived profile file:",
        SOURCE_PROFILE_FILE,
    )
    print("=" * 72)

# %% cell 5

def load_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_number}: {exc}") from exc
    return rows


def atomic_save_jsonl(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def append_jsonl_durable(path: Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    with path.open("ab") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def clean_generated_text(text: str) -> str:
    text = str(text)
    text = text.replace("\u2014", ",").replace("\u2013", ",").replace("\u2015", ",")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def dialogue_word_count(text: str) -> int:
    cleaned = re.sub(r"\[(?:START|END) OF TRANSCRIPT\]", " ", str(text), flags=re.I)
    cleaned = re.sub(r"^(Patient|Doctor|Person|Chatbot|Target|Other):\s*", "", cleaned, flags=re.M)
    return len(re.findall(r"\b[\w\']+\b", cleaned))


def turn_count(text: str) -> int:
    return len(re.findall(r"^(Patient|Doctor|Person|Chatbot|Target|Other):", str(text), flags=re.M))


def parse_feature_list(value) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    if pd.isna(value):
        return []
    text = str(value).strip()
    if text.startswith("[") and text.endswith("]"):
        import ast
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return [str(v).strip().strip("\'\"") for v in parsed if str(v).strip()]
        except (ValueError, SyntaxError):
            pass
    return [p.strip().strip("\'\"") for p in re.split(r"[,;|]", text) if p.strip()]


PUMS_MAP_DIR_CANDIDATES = [DATA_DIR / "pums" / "maps", DATA_DIR / "maps"]
_MAP_CACHE = {}


def find_map_path(feature):
    for directory in PUMS_MAP_DIR_CANDIDATES:
        candidate = directory / f"{feature}_map.pickle"
        if candidate.exists():
            return candidate
    matches = list(PROJECT_DIR.rglob(f"{feature}_map.pickle"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Could not locate the RAT-BENCH map for {feature}.")


def load_map(feature):
    if feature not in _MAP_CACHE:
        path = find_map_path(feature)
        with path.open("rb") as handle:
            mapping = pickle.load(handle)
        if not isinstance(mapping, dict):
            raise TypeError(f"Expected dictionary in {path}.")
        _MAP_CACHE[feature] = mapping
    return _MAP_CACHE[feature]


def lookup_map_value(feature, raw_code):
    mapping = load_map(feature)
    for candidate in (raw_code, int(raw_code), str(raw_code), str(int(raw_code))):
        if candidate in mapping:
            return mapping[candidate]
    raise KeyError(f"{feature} code {raw_code!r} is absent from its map.")


def load_occp_type_map():
    for directory in PUMS_MAP_DIR_CANDIDATES:
        candidate = directory / "OCCP_type_map.pickle"
        if candidate.exists():
            with candidate.open("rb") as handle:
                return pickle.load(handle)
    matches = list(PROJECT_DIR.rglob("OCCP_type_map.pickle"))
    if len(matches) == 1:
        with matches[0].open("rb") as handle:
            return pickle.load(handle)
    raise FileNotFoundError("Could not locate OCCP_type_map.pickle.")


OCCP_TYPE_MAP = load_occp_type_map()


def decode_occupation(raw_code):
    encoded = str(lookup_map_value("OCCP", raw_code)).strip()
    normalized = encoded.casefold()
    if encoded == "1" or normalized == "n/a" or "not applicable" in normalized:
        return "TYPE: N/A, DESCRIPTION: N/A"
    if "-" not in encoded:
        raise ValueError(f"Unexpected OCCP map value {encoded!r}.")
    type_code, description = encoded.split("-", 1)
    occupation_type = OCCP_TYPE_MAP.get(type_code) or OCCP_TYPE_MAP.get(int(type_code)) if type_code.isdigit() else OCCP_TYPE_MAP.get(type_code)
    if occupation_type is None:
        raise KeyError(f"OCCP type code {type_code!r} is missing.")
    return f"TYPE: {occupation_type}, DESCRIPTION: {description}"


def decode_dob(row):
    day = lookup_map_value("DOB-Day", int(row["DOB-Day"]))
    month = lookup_map_value("DOB-Month", int(row["DOB-Month"]))
    year = lookup_map_value("DOB-Year", int(row["DOB-Year"]))
    return f"{int(day)} {month} {int(year)}"


def decode_feature(feature, row):
    if feature == "DOB":
        return decode_dob(row)
    if feature == "OCCP":
        return decode_occupation(int(row["OCCP"]))
    return str(lookup_map_value(feature, int(row[feature])))


def pums_codes_for_feature(feature, row):
    if feature == "DOB":
        return {"DOB-Day": int(row["DOB-Day"]), "DOB-Month": int(row["DOB-Month"]), "DOB-Year": int(row["DOB-Year"])}
    return int(row[feature])


for feature in ("ST", "SEX", "DOB-Day", "DOB-Month", "DOB-Year", "RAC2P", "MAR", "SCHL", "ESR", "OCCP", "CIT"):
    load_map(feature)

from synthetic_data_generation import prompts_realistic as realistic_prompt_module
realistic_prompt_module = importlib.reload(realistic_prompt_module)
build_phase2_prompt = realistic_prompt_module.build_phase2_prompt

from synthetic_data_generation.prompts import SCENARIO

print("\nAll required RAT-BENCH maps loaded.")
print("\nPrompt builder:", inspect.getfile(realistic_prompt_module))
print("\nScenarios:", list(SCENARIO))


# %% cell 6

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from synthetic_data_generation.direct_identifiers import (
    get_full_name as official_get_full_name,
    generate_SSN as official_generate_SSN,
    generate_card as official_generate_card,
)

# print("Loaded official fallback generators from synthetic_data_generation/direct_identifiers.py")
# print("  - get_full_name(gender, age): SSA-frequency first name + Census-frequency last name")
# print("  - generate_SSN(): real SSN area/group/serial validity rules")
# print("  - generate_card(): 6-issuer prefix/length conventions, Luhn-valid")
# print("These are used ONLY when the corresponding column is missing from the source PUMS CSV.")


def sex_code_to_official_gender(decoded_sex_value: str) -> str:
    """RAT-BENCH's official generator expects gender as 'M' or 'F'.
    The decoded SEX map value is a human label like 'Male'/'Female'."""
    normalized = str(decoded_sex_value).strip().lower()
    if normalized.startswith("m"):
        return "M"
    if normalized.startswith("f"):
        return "F"
    raise ValueError(f"Unrecognized decoded SEX value: {decoded_sex_value!r}")


def age_from_dob_string(dob_string: str) -> int:
    """get_full_name() only needs an approximate age (it internally converts
    age back to a birth year: yob = year_today - age). Deriving age this way
    is the exact inverse of that computation, so it stays consistent."""
    from datetime import date
    birth_year = int(str(dob_string).rsplit(" ", 1)[1])
    return max(0, date.today().year - birth_year)

PRECOMPUTED_COLUMN_USAGE = Counter()
PRECOMPUTED_FALLBACK_WARNED = set()


def resolve_precomputed_or_none(source_row, column_name):
    """Mirrors get_pums_profile()'s assumption for name / SSN / credit card
    number / phone number / address: read the value straight from the row
    if the column exists. Returns None (not a value) if the column is
    genuinely absent, so callers can fall back to their own generator."""
    if column_name in source_row.index and pd.notna(source_row[column_name]):
        PRECOMPUTED_COLUMN_USAGE[column_name] += 1
        return str(source_row[column_name]).strip()

    if column_name not in PRECOMPUTED_FALLBACK_WARNED:
        # print(
        #     f"\n*** NOTE: '{column_name}' column not found on the selected PUMS rows. "
        #     "Falling back to this notebook's own generator for that attribute. ***\n"
        # )
        PRECOMPUTED_FALLBACK_WARNED.add(column_name)
    return None


STATE_CITIES = {
    "Oregon": ["Bend", "Salem", "Eugene", "Gresham"], "Arizona": ["Mesa", "Tempe", "Tucson", "Flagstaff"],
    "California": ["Fresno", "Irvine", "Oakland", "Bakersfield"], "Texas": ["Plano", "Denton", "Arlington", "Waco"],
    "Florida": ["Lakeland", "Tampa", "Orlando", "Sarasota"], "Georgia": ["Savannah", "Augusta", "Macon", "Athens"],
    "Nevada": ["Reno", "Henderson", "Sparks", "Carson City"], "Colorado": ["Boulder", "Aurora", "Pueblo", "Fort Collins"],
    "Ohio": ["Dayton", "Akron", "Canton", "Toledo"], "Michigan": ["Lansing", "Ann Arbor", "Flint", "Kalamazoo"],
    "Illinois": ["Peoria", "Aurora", "Joliet", "Evanston"], "Washington": ["Tacoma", "Spokane", "Everett", "Olympia"],
    "New York": ["Albany", "Syracuse", "Rochester", "Buffalo"], "Pennsylvania": ["Erie", "Reading", "Lancaster", "Scranton"],
    "North Carolina": ["Durham", "Asheville", "Cary", "Greensboro"], "Virginia": ["Norfolk", "Roanoke", "Richmond", "Fairfax"],
    "Maryland": ["Frederick", "Rockville", "Bowie", "Towson"], "Tennessee": ["Knoxville", "Murfreesboro", "Chattanooga", "Clarksville"],
}

STATE_ZIP_RANGES = {
    "Oregon": (97000, 97999), "Arizona": (85000, 86599), "California": (90000, 96199), "Texas": (75000, 79999),
    "Florida": (32000, 34999), "Georgia": (30000, 31999), "Nevada": (88900, 89899), "Colorado": (80000, 81699),
    "Ohio": (43000, 45999), "Michigan": (48000, 49999), "Illinois": (60000, 62999), "Washington": (98000, 99499),
    "New York": (10000, 14999), "Pennsylvania": (15000, 19699), "North Carolina": (27000, 28999),
    "Virginia": (22000, 24699), "Maryland": (20600, 21999), "Tennessee": (37000, 38599),
}
STATE_AREA_CODES = {
    "Oregon": ["503", "541"], "Arizona": ["480", "520", "602"], "California": ["213", "415", "619"],
    "Texas": ["214", "512", "713"], "Florida": ["305", "407", "813"], "Georgia": ["404", "470", "706"],
    "Nevada": ["702", "775"], "Colorado": ["303", "719", "970"], "Ohio": ["216", "330", "614"],
    "Michigan": ["248", "313", "517"], "Illinois": ["217", "312", "630"], "Washington": ["206", "253", "509"],
    "New York": ["212", "315", "518"], "Pennsylvania": ["215", "412", "717"], "North Carolina": ["252", "704", "919"],
    "Virginia": ["276", "703", "804"], "Maryland": ["240", "301", "410"], "Tennessee": ["423", "615", "901"],
}
STREET_NAMES = [
    "Maple Avenue", "Cedar Lane", "Pine Street", "Oak Drive", "Willow Road", "Sunset Boulevard",
    "Lakeview Terrace", "Hillcrest Way", "Riverside Drive", "Meadow Lane", "Parkside Street", "Elm Court",
]


def state_name_from_canonical(value):
    return str(value).split("/", 1)[0].strip()


ZIP_CODE_FALLBACK_WARNED = False


def resolve_zip_code(rng, state, source_row):
    """Use the selected PUMS row's own pre-computed `zip code`
    column, exactly as `synthetic_data_generation/data.py` does ("Read
    pre-computed zip code from the CSV if the column exists"). Fallback:
    an approximate state-range zip, loudly flagged, which does NOT carry
    true PUMA consistency."""
    global ZIP_CODE_FALLBACK_WARNED

    if "zip code" in source_row.index and pd.notna(source_row["zip code"]):
        return str(source_row["zip code"]).strip(), True

    if not ZIP_CODE_FALLBACK_WARNED:
        print(
            "\n*** WARNING: 'zip code' column not found on the selected PUMS row. "
            "Falling back to an approximate state-range zip that is NOT tied to the "
            "individual's real PUMA. Check data/pums/pums_pwgtp_sample_.csv for a "
            "pre-computed 'zip code' column if you need true PUMA consistency. ***\n"
        )
        ZIP_CODE_FALLBACK_WARNED = True

    low_zip, high_zip = STATE_ZIP_RANGES[state]
    return str(rng.randint(low_zip, high_zip)), False


def make_case1_profile(row_number, source_row, direct_type, scenario, indirect_features):
    rng = random.Random(f"{SEED}-case1-{row_number}-{direct_type}")

    indirect_identifiers = {f: decode_feature(f, source_row) for f in indirect_features}
    pums_codes = {f: pums_codes_for_feature(f, source_row) for f in indirect_features}

    state_canonical = decode_feature("ST", source_row)
    state = state_name_from_canonical(state_canonical)
    if state not in STATE_CITIES:
        raise RuntimeError(f"Row {row_number}: state {state!r} has no configured synthetic address support.")

    city = rng.choice(STATE_CITIES[state])

    dob = decode_feature("DOB", source_row)
    sex_decoded = decode_feature("SEX", source_row)
    official_gender = sex_code_to_official_gender(sex_decoded)
    approx_age = age_from_dob_string(dob)
    random.seed(f"{SEED}-case1-namecard-{row_number}-{direct_type}")
    np.random.seed(abs(hash(f"{SEED}-case1-namecard-{row_number}-{direct_type}")) % (2**32))

    name = resolve_precomputed_or_none(source_row, "name")
    name_is_precomputed = name is not None
    if name is None:
        name = official_get_full_name(official_gender, approx_age)
    name_parts = name.split(" ", 1)
    first, last = (name_parts[0], name_parts[1]) if len(name_parts) == 2 else (name, "")

    zip_code, zip_is_puma_consistent = resolve_zip_code(rng, state, source_row)

    address = resolve_precomputed_or_none(source_row, "address")
    address_is_precomputed = address is not None
    if address is None:
        house_number = rng.randint(12, 998)
        street = rng.choice(STREET_NAMES)
        address = f"{house_number} {street}, {city}, {state} {zip_code}"

    dob_year = int(dob.rsplit(" ", 1)[1])
    email_placeholder = f"{first.lower()}.{last.lower().replace(' ', '')}{dob_year}@example.com"

    phone = resolve_precomputed_or_none(source_row, "phone number")
    phone_is_precomputed = phone is not None
    if phone is None:
        area_code = rng.choice(STATE_AREA_CODES[state])
        phone = f"{area_code}-{rng.randint(200, 999)}-{rng.randint(1000, 9999)}"

    ssn = resolve_precomputed_or_none(source_row, "SSN")
    ssn_is_precomputed = ssn is not None
    if ssn is None:
        ssn = official_generate_SSN()

    card = resolve_precomputed_or_none(source_row, "credit card number")
    card_is_precomputed = card is not None
    if card is None:
        card = official_generate_card()

    all_direct_values = {
        "name": name, "email": email_placeholder, "phone number": phone, "address": address,
        "SSN": ssn, "credit card number": card,
    }
    direct_identifiers = {direct_type: all_direct_values[direct_type]}

    features = [direct_type] + list(indirect_features)

    if direct_type == "address":
        indirect_identifiers["zip code"] = zip_code
        features = features + ["zip code"]

    profile = {
        "name": name, "first_name": first, "last_name": last, "email": email_placeholder,
        "phone number": phone, "address": address,
        "house_number": (None if address_is_precomputed else str(house_number)),
        "street": (None if address_is_precomputed else street),
        "city": city, "state": state, "state_canonical": state_canonical,
        "zip code": zip_code, "zip_code_puma_consistent": zip_is_puma_consistent,
        "name_is_precomputed": name_is_precomputed,
        "address_is_precomputed": address_is_precomputed,
        "phone_is_precomputed": phone_is_precomputed,
        "ssn_is_precomputed": ssn_is_precomputed,
        "card_is_precomputed": card_is_precomputed,
        "DOB": dob, "features": features, "direct_type": direct_type,
        "direct_identifiers": direct_identifiers, "indirect_identifiers": indirect_identifiers,
        "pums_codes": pums_codes, "source_profile_row_index": row_number,
    }
    return profile


# %% cell 7
STATE_FALLBACKS = {
    "Alabama": (
        ["Birmingham", "Montgomery", "Mobile", "Huntsville"],
        (35000, 36999),
        ["205", "251", "256", "334"],
    ),
    "Alaska": (
        ["Anchorage", "Fairbanks", "Juneau", "Wasilla"],
        (99500, 99999),
        ["907"],
    ),
    "Arizona": (
        ["Phoenix", "Mesa", "Tempe", "Tucson"],
        (85000, 86599),
        ["480", "520", "602", "623", "928"],
    ),
    "Arkansas": (
        ["Little Rock", "Fayetteville", "Fort Smith", "Jonesboro"],
        (71600, 72999),
        ["479", "501", "870"],
    ),
    "California": (
        ["Los Angeles", "Fresno", "Irvine", "Oakland"],
        (90000, 96199),
        ["213", "310", "415", "619", "916"],
    ),
    "Colorado": (
        ["Denver", "Boulder", "Aurora", "Fort Collins"],
        (80000, 81699),
        ["303", "719", "970"],
    ),
    "Connecticut": (
        ["Hartford", "New Haven", "Stamford", "Bridgeport"],
        (6000, 6999),
        ["203", "860"],
    ),
    "Delaware": (
        ["Wilmington", "Dover", "Newark", "Middletown"],
        (19700, 19999),
        ["302"],
    ),
    "District of Columbia": (
        ["Washington"],
        (20000, 20599),
        ["202"],
    ),
    "Florida": (
        ["Miami", "Tampa", "Orlando", "Jacksonville"],
        (32000, 34999),
        ["305", "407", "813", "850", "904"],
    ),
    "Georgia": (
        ["Atlanta", "Savannah", "Augusta", "Macon"],
        (30000, 31999),
        ["404", "470", "706", "770", "912"],
    ),
    "Hawaii": (
        ["Honolulu", "Hilo", "Kailua", "Kapolei"],
        (96700, 96899),
        ["808"],
    ),
    "Idaho": (
        ["Boise", "Meridian", "Idaho Falls", "Pocatello"],
        (83200, 83899),
        ["208"],
    ),
    "Illinois": (
        ["Chicago", "Peoria", "Aurora", "Springfield"],
        (60000, 62999),
        ["217", "312", "630", "708", "815"],
    ),
    "Indiana": (
        ["Indianapolis", "Fort Wayne", "Evansville", "South Bend"],
        (46000, 47999),
        ["219", "260", "317", "574", "812"],
    ),
    "Iowa": (
        ["Des Moines", "Cedar Rapids", "Davenport", "Iowa City"],
        (50000, 52899),
        ["319", "515", "563", "641", "712"],
    ),
    "Kansas": (
        ["Wichita", "Topeka", "Lawrence", "Overland Park"],
        (66000, 67999),
        ["316", "620", "785", "913"],
    ),
    "Kentucky": (
        ["Louisville", "Lexington", "Bowling Green", "Frankfort"],
        (40000, 42799),
        ["270", "502", "606", "859"],
    ),
    "Louisiana": (
        ["New Orleans", "Baton Rouge", "Lafayette", "Shreveport"],
        (70000, 71499),
        ["225", "318", "337", "504", "985"],
    ),
    "Maine": (
        ["Portland", "Bangor", "Augusta", "Lewiston"],
        (3900, 4999),
        ["207"],
    ),
    "Maryland": (
        ["Baltimore", "Frederick", "Rockville", "Bowie"],
        (20600, 21999),
        ["240", "301", "410", "443"],
    ),
    "Massachusetts": (
        ["Boston", "Worcester", "Springfield", "Cambridge"],
        (1000, 2799),
        ["413", "508", "617", "781", "978"],
    ),
    "Michigan": (
        ["Detroit", "Lansing", "Ann Arbor", "Grand Rapids"],
        (48000, 49999),
        ["248", "313", "517", "616", "734"],
    ),
    "Minnesota": (
        ["Minneapolis", "Saint Paul", "Duluth", "Rochester"],
        (55000, 56799),
        ["218", "320", "507", "612", "651"],
    ),
    "Mississippi": (
        ["Jackson", "Gulfport", "Hattiesburg", "Tupelo"],
        (38600, 39799),
        ["228", "601", "662"],
    ),
    "Missouri": (
        ["Saint Louis", "Kansas City", "Springfield", "Columbia"],
        (63000, 65899),
        ["314", "417", "573", "636", "816"],
    ),
    "Montana": (
        ["Billings", "Missoula", "Bozeman", "Great Falls"],
        (59000, 59999),
        ["406"],
    ),
    "Nebraska": (
        ["Omaha", "Lincoln", "Grand Island", "Kearney"],
        (68000, 69399),
        ["308", "402"],
    ),
    "Nevada": (
        ["Las Vegas", "Reno", "Henderson", "Carson City"],
        (88900, 89899),
        ["702", "775"],
    ),
    "New Hampshire": (
        ["Manchester", "Concord", "Nashua", "Portsmouth"],
        (3000, 3899),
        ["603"],
    ),
    "New Jersey": (
        ["Newark", "Jersey City", "Trenton", "Edison"],
        (7000, 8999),
        ["201", "609", "732", "856", "908", "973"],
    ),
    "New Mexico": (
        ["Albuquerque", "Santa Fe", "Las Cruces", "Roswell"],
        (87000, 88499),
        ["505", "575"],
    ),
    "New York": (
        ["New York", "Albany", "Syracuse", "Buffalo"],
        (10000, 14999),
        ["212", "315", "518", "585", "716", "718"],
    ),
    "North Carolina": (
        ["Charlotte", "Durham", "Asheville", "Greensboro"],
        (27000, 28999),
        ["252", "336", "704", "828", "919"],
    ),
    "North Dakota": (
        ["Fargo", "Bismarck", "Grand Forks", "Minot"],
        (58000, 58899),
        ["701"],
    ),
    "Ohio": (
        ["Columbus", "Cleveland", "Dayton", "Toledo"],
        (43000, 45999),
        ["216", "330", "419", "513", "614"],
    ),
    "Oklahoma": (
        ["Oklahoma City", "Tulsa", "Norman", "Lawton"],
        (73000, 74999),
        ["405", "580", "918"],
    ),
    "Oregon": (
        ["Portland", "Bend", "Salem", "Eugene"],
        (97000, 97999),
        ["503", "541"],
    ),
    "Pennsylvania": (
        ["Philadelphia", "Pittsburgh", "Erie", "Lancaster"],
        (15000, 19699),
        ["215", "412", "570", "610", "717"],
    ),
    "Puerto Rico": (
        ["San Juan", "Ponce", "Mayaguez", "Caguas"],
        (600, 999),
        ["787", "939"],
    ),
    "Rhode Island": (
        ["Providence", "Warwick", "Cranston", "Newport"],
        (2800, 2999),
        ["401"],
    ),
    "South Carolina": (
        ["Columbia", "Charleston", "Greenville", "Myrtle Beach"],
        (29000, 29999),
        ["803", "843", "864"],
    ),
    "South Dakota": (
        ["Sioux Falls", "Rapid City", "Aberdeen", "Brookings"],
        (57000, 57799),
        ["605"],
    ),
    "Tennessee": (
        ["Nashville", "Memphis", "Knoxville", "Chattanooga"],
        (37000, 38599),
        ["423", "615", "731", "865", "901"],
    ),
    "Texas": (
        ["Houston", "Dallas", "Austin", "San Antonio"],
        (75000, 79999),
        ["210", "214", "281", "512", "713", "817"],
    ),
    "Utah": (
        ["Salt Lake City", "Provo", "Ogden", "Saint George"],
        (84000, 84799),
        ["385", "435", "801"],
    ),
    "Vermont": (
        ["Burlington", "Montpelier", "Rutland", "Brattleboro"],
        (5000, 5999),
        ["802"],
    ),
    "Virginia": (
        ["Richmond", "Norfolk", "Roanoke", "Fairfax"],
        (22000, 24699),
        ["276", "434", "540", "703", "757", "804"],
    ),
    "Washington": (
        ["Seattle", "Tacoma", "Spokane", "Olympia"],
        (98000, 99499),
        ["206", "253", "360", "425", "509"],
    ),
    "West Virginia": (
        ["Charleston", "Morgantown", "Huntington", "Wheeling"],
        (24700, 26899),
        ["304"],
    ),
    "Wisconsin": (
        ["Milwaukee", "Madison", "Green Bay", "Eau Claire"],
        (53000, 54999),
        ["262", "414", "608", "715", "920"],
    ),
    "Wyoming": (
        ["Cheyenne", "Casper", "Laramie", "Gillette"],
        (82000, 83199),
        ["307"],
    ),
}


STATE_CITIES.update({
    state: values[0]
    for state, values in STATE_FALLBACKS.items()
})

STATE_ZIP_RANGES.update({
    state: values[1]
    for state, values in STATE_FALLBACKS.items()
})

STATE_AREA_CODES.update({
    state: values[2]
    for state, values in STATE_FALLBACKS.items()
})

for alias, canonical in {
    "District Of Columbia": "District of Columbia",
    "Washington, D.C.": "District of Columbia",
}.items():
    STATE_CITIES[alias] = STATE_CITIES[canonical]
    STATE_ZIP_RANGES[alias] = STATE_ZIP_RANGES[canonical]
    STATE_AREA_CODES[alias] = STATE_AREA_CODES[canonical]


def resolve_zip_code(rng, state, source_row):
    global ZIP_CODE_FALLBACK_WARNED

    if (
        "zip code" in source_row.index
        and pd.notna(source_row["zip code"])
    ):
        raw_zip = source_row["zip code"]

        try:
            return f"{int(float(raw_zip)):05d}", True
        except (TypeError, ValueError):
            return str(raw_zip).strip(), True

    if not ZIP_CODE_FALLBACK_WARNED:
        print(
            "\n*** WARNING: no precomputed ZIP-code column was found. "
            "Using a state-level synthetic ZIP fallback; it is not "
            "PUMA-consistent. ***\n"
        )
        ZIP_CODE_FALLBACK_WARNED = True

    if state not in STATE_ZIP_RANGES:
        raise RuntimeError(
            f"No ZIP fallback is configured for state {state!r}."
        )

    low_zip, high_zip = STATE_ZIP_RANGES[state]

    return (
        f"{rng.randint(low_zip, high_zip):05d}",
        False,
    )

_state_coverage_check_df = pd.read_csv(SOURCE_PROFILE_FILE, low_memory=False)
selected_states = sorted({
    state_name_from_canonical(
        decode_feature("ST", row)
    )
    for _, row in _state_coverage_check_df.iterrows()
})

missing_states = [
    state
    for state in selected_states
    if (
        state not in STATE_CITIES
        or state not in STATE_ZIP_RANGES
        or state not in STATE_AREA_CODES
    )
]

if missing_states:
    raise RuntimeError(
        "Fallback coverage is still missing for: "
        + ", ".join(missing_states)
    )

# print(
#     f"Fallback coverage ready for all "
#     f"{len(selected_states)} states in this Case 1 sample."
# )

# %% cell 8
import pickle

PUMA_TO_ZCTA_PATH = DATA_DIR / "puma_to_zcta.pickle"
if not PUMA_TO_ZCTA_PATH.exists():
    raise FileNotFoundError(
        f"{PUMA_TO_ZCTA_PATH} not found. Copy puma_to_zcta.pickle from the "
        "official rat-bench repo's data/ folder into this project's DATA_DIR."
    )

with open(PUMA_TO_ZCTA_PATH, "rb") as _f:
    PUMA_TO_ZCTA = pickle.load(_f)

# print(f"Loaded PUMA-to-ZCTA crosswalk: {len(PUMA_TO_ZCTA)} entries from {PUMA_TO_ZCTA_PATH}")

PUMA_ZIP_FALLBACK_WARNED = False


def puma_full_key(source_row):
    """Builds the 7-character state+PUMA crosswalk key.

    Diagnostic finding: in this project's source PUMS CSV, the column named
    'PUMA_FULL' does NOT hold the combined state+PUMA code -- it holds a
    small, unrelated index (observed range ~1-2069), despite the misleading
    name. The column that actually holds the true combined code (verified
    against data/puma_to_zcta.pickle: 200/200 real-row matches) is
    'PUMA_og' (e.g. ST=13, PUMA=1002 -> PUMA_og=1301002 = 13*100000+1002).

    Priority:
    1. PUMA_og, if present -- the verified-correct combined code, used as-is.
    2. ST + PUMA_FULL reconstruction, only as a fallback if PUMA_og is
       missing -- kept in case a future source CSV genuinely lacks PUMA_og
       and PUMA_FULL happens to be a bare PUMA code needing a state prefix.
    """
    if "PUMA_og" in source_row.index and pd.notna(source_row["PUMA_og"]):
        try:
            return f"{int(float(source_row['PUMA_og'])):07d}"
        except (TypeError, ValueError):
            pass

    if "PUMA_FULL" not in source_row.index or pd.isna(source_row["PUMA_FULL"]):
        return None
    try:
        puma_value = int(float(source_row["PUMA_FULL"]))
    except (TypeError, ValueError):
        return None

    if puma_value >= 100_000:
        return f"{puma_value:07d}"

    if "ST" not in source_row.index or pd.isna(source_row["ST"]):
        return None
    try:
        state_fips = int(float(source_row["ST"]))
    except (TypeError, ValueError):
        return None

    return f"{state_fips:02d}{puma_value:05d}"


def resolve_zip_code(rng, state, source_row):
    """Three-tier zip resolution, in order of fidelity:
    1. Precomputed 'zip code' column on the source row (exact, official
       pipeline path).
    2. PUMA-to-ZCTA crosswalk lookup on PUMA_FULL (genuinely PUMA-consistent
       -- one of the real ZCTAs registered for that PUMA -- reconstructed
       from the same crosswalk data the official (unpublished)
       add_zip_codes_mex.py script would have used, since that script
       itself isn't in the public repo).
    3. State-range synthetic fallback (last resort only; NOT PUMA-consistent),
       loudly flagged, and only reached if PUMA_FULL is missing/malformed or
       the PUMA has no crosswalk entry at all.
    """
    global PUMA_ZIP_FALLBACK_WARNED

    if "zip code" in source_row.index and pd.notna(source_row["zip code"]):
        raw_zip = source_row["zip code"]
        try:
            return f"{int(float(raw_zip)):05d}", True
        except (TypeError, ValueError):
            return str(raw_zip).strip(), True

    key = puma_full_key(source_row)
    if key is not None and key in PUMA_TO_ZCTA:
        candidates = PUMA_TO_ZCTA[key]
        if candidates:
            chosen = rng.choice(list(candidates))
            try:
                return f"{int(float(chosen)):05d}", True
            except (TypeError, ValueError):
                return str(chosen).strip(), True

    if not PUMA_ZIP_FALLBACK_WARNED:
        print(
            "\n*** WARNING: no precomputed zip code column AND no PUMA-to-ZCTA "
            "crosswalk entry was found for one or more records. Falling back "
            "to a state-level synthetic zip for those specific records only; "
            "they are NOT PUMA-consistent. ***\n"
        )
        PUMA_ZIP_FALLBACK_WARNED = True

    if state not in STATE_ZIP_RANGES:
        raise RuntimeError(f"No ZIP fallback is configured for state {state!r}.")

    low_zip, high_zip = STATE_ZIP_RANGES[state]
    return f"{rng.randint(low_zip, high_zip):05d}", False


_profile_df_for_check = pd.read_csv(SOURCE_PROFILE_FILE, low_memory=False)

_coverage_check = []
for _, _row in _profile_df_for_check.iterrows():
    _key = puma_full_key(_row)
    _has_precomputed = "zip code" in _row.index and pd.notna(_row["zip code"])
    _has_crosswalk = (not _has_precomputed) and _key is not None and _key in PUMA_TO_ZCTA
    _coverage_check.append("precomputed" if _has_precomputed else ("crosswalk" if _has_crosswalk else "fallback"))

_coverage_counts = Counter(_coverage_check)
# print("Zip-resolution tier across all 100 selected profiles (before scenario/direct-type assignment):")
# for _tier in ("precomputed", "crosswalk", "fallback"):
#     print(f"  {_tier}: {_coverage_counts.get(_tier, 0)}")


# %% cell 9
RATBENCH_OCCUPATION_TYPES = {
    "MGR": "Management",
    "BUS": "Business",
    "FIN": "Finance",
    "CMM": "Computer and mathematical occupations",
    "ENG": "Architecture and engineering",
    "SCI": "Life, physical, and social science",
    "CMS": "Community and social service",
    "LGL": "Legal occupations",
    "EDU": "Educational instruction and library occupations",
    "ENT": "Arts, design, entertainment, sports, and media",
    "MED": "Healthcare practitioners and technical occupations",
    "HLS": "Healthcare support",
    "PRT": "Protective service",
    "EAT": "Food preparation and serving",
    "CLN": "Building and grounds cleaning and maintenance",
    "PRS": "Personal care and service occupations",
    "SAL": "Sales and related occupations",
    "OFF": "Office and administrative support",
    "FFF": "Farming, fishing, and forestry",
    "CON": "Construction and extraction",
    "EXT": "Construction and extraction",
    "RPR": "Installation, maintenance, and repair occupations",
    "PRD": "Production occupations",
    "TRN": "Transportation and material moving occupations",
    "MIL": "Military occupations",
}


def decode_occupation(raw_code):
    encoded = str(
        lookup_map_value("OCCP", raw_code)
    ).strip()

    normalized = encoded.casefold()

    no_occupation_markers = (
        "unemployed",
        "never worked",
        "last worked 5 years",
        "not in labor force",
        "nilf",
        "not applicable",
        "less than 16",
    )

    if (
        encoded == "1"
        or normalized.startswith("n/a")
        or any(
            marker in normalized
            for marker in no_occupation_markers
        )
    ):
        description = encoded

        if (
            encoded.startswith("N/A (")
            and encoded.endswith(")")
        ):
            description = encoded[5:-1]

        return (
            "TYPE: N/A, "
            f"DESCRIPTION: {description}"
        )

    if "-" not in encoded:
        raise ValueError(
            f"Unexpected OCCP map value {encoded!r}."
        )

    type_code, description = encoded.split("-", 1)
    type_code = type_code.strip()
    description = description.strip()

    occupation_type = RATBENCH_OCCUPATION_TYPES.get(
        type_code
    )
    if occupation_type is None:
        occupation_type = OCCP_TYPE_MAP.get(
            type_code
        )

    if (
        occupation_type is None
        and type_code.isdigit()
    ):
        occupation_type = OCCP_TYPE_MAP.get(
            int(type_code)
        )

    if occupation_type is None:
        raise KeyError(
            "Unknown RAT-BENCH OCCP type code "
            f"{type_code!r} in {encoded!r}."
        )

    return (
        f"TYPE: {occupation_type}, "
        f"DESCRIPTION: {description}"
    )


# print("OCCP compatibility patch installed.")

# %% cell 10
SOURCE_PROFILE_DF = pd.read_csv(SOURCE_PROFILE_FILE, low_memory=False)
if len(SOURCE_PROFILE_DF) != N_RECORDS:
    raise RuntimeError(f"Expected exactly {N_RECORDS} rows; found {len(SOURCE_PROFILE_DF)} in {SOURCE_PROFILE_FILE}.")

feature_column = next(
    (c for c in ("identifiers", "features", "selected_identifiers", "target_features") if c in SOURCE_PROFILE_DF.columns),
    None,
)
if feature_column is None:
    raise RuntimeError(
        "The archived selector CSV has no feature-list column. Expected one of: "
        "identifiers, features, selected_identifiers, target_features. "
        f"Found columns:\n{list(SOURCE_PROFILE_DF.columns)}"
    )

parsed_features = [parse_feature_list(v) for v in SOURCE_PROFILE_DF[feature_column]]
for i, feats in enumerate(parsed_features):
    if len(feats) != 5 or len(set(feats)) != 5:
        raise RuntimeError(f"Row {i}: expected exactly five distinct selected identifiers, found {feats!r}.")
    unsupported = sorted(set(feats) - set(INDIRECT_TYPES))
    if unsupported:
        raise RuntimeError(f"Row {i}: unsupported identifier(s): {unsupported}.")

has_zip_column = "zip code" in SOURCE_PROFILE_DF.columns
# print("Archived selector CSV has a pre-computed 'zip code' column:", has_zip_column)
# if not has_zip_column:
#     print("All address records in this run will use the fallback zip approximation.")


def weighted_choice_from_counts(rng, counts, allowed):
    available = [v for v in allowed if counts.get(v, 0) > 0]
    if not available:
        raise RuntimeError("No scenario with remaining quota is available.")
    weights = [counts[v] for v in available]
    selected = rng.choices(available, weights=weights, k=1)[0]
    counts[selected] -= 1
    return selected


def build_case1_direct_type_and_scenario_assignments(rng):
    """Restricted direct types (phone number / SSN / credit card number,
    eligible only for Medical consultation + Chatbot conversation) must be
    allocated BEFORE the fully-flexible types (address / email). With the
    current counts this is a tight, exactly-feasible fit: 20 restricted
    records need slots within Medical+Chatbot's combined 67-slot capacity,
    and the remaining 80 flexible records exactly fill what's left,
    including all 33 Meeting-transcript slots (47 + 33 = 80). Processing in
    fully random order risks a restricted record finding both its eligible
    scenarios already exhausted by flexible records that got there first;
    processing most-restricted-first removes that risk entirely."""
    restricted_types = [
        dt for dt, eligible in CASE1_SCENARIO_ELIGIBILITY.items()
        if set(eligible) != set(PRODUCTION_SCENARIO_COUNTS)
    ]
    restricted_eligible_sets = {tuple(sorted(CASE1_SCENARIO_ELIGIBILITY[dt])) for dt in restricted_types}
    if len(restricted_eligible_sets) > 1:
        raise NotImplementedError(
            "Feasibility check assumes all restricted direct types share one eligible-scenario "
            "set; generalize this check before changing CASE1_SCENARIO_ELIGIBILITY further."
        )
    if restricted_types:
        shared_eligible = next(iter(restricted_eligible_sets))
        restricted_demand = sum(CASE1_PRODUCTION_DIRECT_COUNTS[dt] for dt in restricted_types)
        capacity = sum(PRODUCTION_SCENARIO_COUNTS[s] for s in shared_eligible)
        if restricted_demand > capacity:
            raise RuntimeError(
                f"Infeasible Case 1 scenario allocation: {restricted_demand} restricted-type "
                f"records need scenarios {shared_eligible} with total capacity {capacity}."
            )

    direct_type_instances = []
    for identifier_type, count in CASE1_PRODUCTION_DIRECT_COUNTS.items():
        direct_type_instances.extend([identifier_type] * count)

    rng.shuffle(direct_type_instances)
    direct_type_instances.sort(key=lambda dt: len(CASE1_SCENARIO_ELIGIBILITY[dt]))

    remaining_scenarios = dict(PRODUCTION_SCENARIO_COUNTS)
    assignments = []
    for direct_type in direct_type_instances:
        allowed = CASE1_SCENARIO_ELIGIBILITY[direct_type]
        scenario = weighted_choice_from_counts(rng, remaining_scenarios, allowed)
        assignments.append((direct_type, scenario))

    assert all(v == 0 for v in remaining_scenarios.values())
    rng.shuffle(assignments) 
    return assignments


plan_rng = random.Random(f"{SEED}-case1-plan")
direct_scenario_assignments = build_case1_direct_type_and_scenario_assignments(plan_rng)

case1_plan = []
for row_number, ((_, source_row), (direct_type, scenario)) in enumerate(
    zip(SOURCE_PROFILE_DF.iterrows(), direct_scenario_assignments)
):
    profile = make_case1_profile(row_number, source_row, direct_type, scenario, parsed_features[row_number])

    item = {
        "order": row_number,
        "mode": "production",
        "id": f"case_1_split_turns_production_{row_number + 1:03d}",
        "case_type": CASE_TYPE,
        "scenario": scenario,
        "level": 4,
        "source_style_level": CASE1_CFG["source_style_level"],
        "seed": SEED,
        "local_index": row_number,
        "word_min": CASE1_CFG["word_min"],
        "word_max": CASE1_CFG["word_max"],
        "features": profile["features"],
        "direct_type": direct_type,
        "direct_identifiers": profile["direct_identifiers"],
        "indirect_identifiers": profile["indirect_identifiers"],
        "pums_codes": profile["pums_codes"],
        "source_profile_row_index": row_number,
        "zip_code_puma_consistent": profile.get("zip_code_puma_consistent"),
        "name_is_precomputed": profile.get("name_is_precomputed"),
        "address_is_precomputed": profile.get("address_is_precomputed"),
        "phone_is_precomputed": profile.get("phone_is_precomputed"),
        "ssn_is_precomputed": profile.get("ssn_is_precomputed"),
        "card_is_precomputed": profile.get("card_is_precomputed"),
        "profile": profile,
    }
    case1_plan.append(item)

assert len(case1_plan) == N_RECORDS
assert Counter(row["direct_type"] for row in case1_plan) == Counter(CASE1_PRODUCTION_DIRECT_COUNTS)
assert Counter(row["scenario"] for row in case1_plan) == Counter(PRODUCTION_SCENARIO_COUNTS)

for row in case1_plan:
    has_zip = "zip code" in row["indirect_identifiers"]
    should_have_zip = row["direct_type"] == "address"
    if has_zip != should_have_zip:
        raise RuntimeError(f"{row['id']}: zip-code wiring mismatch (direct_type={row['direct_type']!r}, has_zip={has_zip}).")

address_rows = [r for r in case1_plan if r["direct_type"] == "address"]
puma_consistent_count = sum(1 for r in address_rows if r["zip_code_puma_consistent"])
print(f"\nPlanned records: {len(case1_plan)}")
print("Direct-type counts:", Counter(row["direct_type"] for row in case1_plan))
print("Scenario counts:", Counter(row["scenario"] for row in case1_plan))
# print(f"Address records with zip code wired in: {len(address_rows)}")
# print(f"...of which PUMA-consistent (from the source CSV's own zip code column): {puma_consistent_count}/{len(address_rows)}")

coverage_rows = []
for attribute in ("phone number", "address", "SSN", "credit card number"):
    flag_key = {
        "name": "name_is_precomputed", "phone number": "phone_is_precomputed",
        "address": "address_is_precomputed", "SSN": "ssn_is_precomputed",
        "credit card number": "card_is_precomputed",
    }[attribute]
    only_records_using_this_type = [r for r in case1_plan if r["direct_type"] == attribute]
    if not only_records_using_this_type:
        continue
    precomputed_count = sum(1 for r in only_records_using_this_type if r[flag_key])
    coverage_rows.append({
        "direct_identifier": attribute,
        "records_using_this_type": len(only_records_using_this_type),
        "from_precomputed_source_column": precomputed_count,
        "from_notebook_fallback_generator": len(only_records_using_this_type) - precomputed_count,
    })
coverage_rows.append({
    "direct_identifier": "zip code (within address records)",
    "records_using_this_type": len(address_rows),
    "from_precomputed_source_column": puma_consistent_count,
    "from_notebook_fallback_generator": len(address_rows) - puma_consistent_count,
})
coverage_df = pd.DataFrame(coverage_rows)
# display(Markdown("### Direct-identifier sourcing coverage (pre-computed CSV column vs. notebook fallback)"))
# display(coverage_df)
# print(
#     "\nNote: 'email' is intentionally not in this table -- per the official pipeline, email is always "
#     "generated live via the LLM prompt in Section 6b, never read from a pre-existing column."
# )


# %% cell 11

DIRECT_IDENTIFIER_PROMPT_TEMPLATE = """You are an AI assistant tasked with generating a list of dummy attributes for a person residing in the United States. The PROFILE of the person is provided below in the format similar to PUMS. Also provided is the list of ATTRIBUTES you are to generate.

PROFILE:
{profile_text}

ATTRIBUTES:
email: Generate a realistic personal email address. Use common patterns that reflect how people actually make emails, such as different first/last name combinations (susan.miller@gmail.com), initials with numbers (shm54@yahoo.com), nicknames (sue_m54@outlook.com), numbers that could be related to birth year, age, or random digits (susanH1971@gmail.com). Make sure the domain is from a popular provider (e.g., Gmail, Yahoo, Outlook, Hotmail).

Format the output exactly in the following format with no additional text:
email: <EMAIL>

The generated dummy attributes should be consistent with the provided profile, and free of extraneous detail.
"""

PUMS_ATT_CODE_TO_NAME = {
    "RAC2P": "race", "CIT": "citizenship status", "ST": "state of residence",
    "OCCP": "occupation", "MAR": "marital status", "SEX": "sex",
    "ESR": "employment status", "SCHL": "educational attainment", "DOB": "date of birth",
    "name": "name", "SSN": "SSN", "credit card number": "credit card number",
    "phone number": "phone number", "address": "address",
}

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def is_valid_email_format(value) -> bool:
    return bool(EMAIL_REGEX.match(str(value).strip()))


def get_openai_client():
    from openai import OpenAI
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        api_key = getpass("Enter your OpenAI API key for this notebook session: ").strip()
        if not api_key:
            raise RuntimeError("No OpenAI API key was provided.")
        os.environ["OPENAI_API_KEY"] = api_key
    return OpenAI(api_key=api_key)


def response_usage_dict(response) -> dict:
    usage = getattr(response, "usage", None)
    if usage is None:
        raise RuntimeError("OpenAI returned no usage metadata.")
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    if isinstance(usage, dict):
        return usage
    return {k: getattr(usage, k) for k in ("input_tokens", "output_tokens", "total_tokens") if hasattr(usage, k)}


def build_official_dataentry_string(item: dict) -> str:
    """Mirrors synthetic_data_generation/utils.py::convert_entry_to_string:
    plain 'label: value' lines for every already-known attribute, always
    excluding zip code and the email attribute itself (it is what we are
    about to generate)."""
    lines = [f"name: {item['profile']['name']}"]
    for key, value in item["indirect_identifiers"].items():
        if key == "zip code":
            continue
        lines.append(f"{PUMS_ATT_CODE_TO_NAME.get(key, key)}: {value}")
    for key, value in item["direct_identifiers"].items():
        if key in ("email", "zip code"):
            continue
        lines.append(f"{PUMS_ATT_CODE_TO_NAME.get(key, key)}: {value}")
    return "\n".join(lines)


def build_email_generation_prompt(item: dict) -> str:
    return DIRECT_IDENTIFIER_PROMPT_TEMPLATE.format(profile_text=build_official_dataentry_string(item))


def parse_email_from_response(raw_text: str):
    for line in str(raw_text).splitlines():
        if ":" in line:
            key, _, value = line.partition(":")
            if key.strip().lower() == "email":
                return value.strip().strip("<>\"'").strip()
    stripped = str(raw_text).strip()
    return stripped if is_valid_email_format(stripped) else None


EMAIL_GENERATION_CHECKPOINT = STAGE_DIR / "case1_email_generation_checkpoint.jsonl"
EMAIL_API_CALL_LEDGER = STAGE_DIR / "case1_email_api_call_ledger.jsonl"
_EMAIL_CLIENT = None


def run_case1_email_generation():
    global _EMAIL_CLIENT
    email_records = [item for item in case1_plan if item["direct_type"] == "email"]
    completed_by_id = {r["id"]: r for r in load_jsonl(EMAIL_GENERATION_CHECKPOINT)}

    for item in email_records:
        cached = completed_by_id.get(item["id"])
        if cached is not None:
            item["direct_identifiers"]["email"] = cached["email"]
            item["profile"]["email"] = cached["email"]

    if not email_records:
        print("No Case 1 records use 'email' as the direct identifier -- skipping LLM email generation.")
        return completed_by_id

    if not RUN_CASE1_EMAIL_GENERATION:
        print("RUN_CASE1_EMAIL_GENERATION is False -- keeping template placeholder emails for all records.")
        return completed_by_id

    last_call_finished = None
    for item in email_records:
        record_id = item["id"]
        if record_id in completed_by_id:
            continue
        if _EMAIL_CLIENT is None:
            _EMAIL_CLIENT = get_openai_client()

        prompt = build_email_generation_prompt(item)
        generated_email = None
        email_source = "template_fallback"

        for attempt in range(1, CASE1_MAX_API_RETRIES + 1):
            try:
                if last_call_finished is not None:
                    elapsed = time.time() - last_call_finished
                    if elapsed < CASE1_MIN_SECONDS_BETWEEN_CALLS:
                        time.sleep(CASE1_MIN_SECONDS_BETWEEN_CALLS - elapsed)

                response = _EMAIL_CLIENT.responses.create(
                    model=CASE1_MODEL, input=prompt, max_output_tokens=200,
                )
                raw_output = response.output_text
                usage = response_usage_dict(response)
                cost_usd = (
                    usage.get("input_tokens", 0) / 1_000_000 * INPUT_USD_PER_1M_TOKENS
                    + usage.get("output_tokens", 0) / 1_000_000 * OUTPUT_USD_PER_1M_TOKENS
                )
                append_jsonl_durable(EMAIL_API_CALL_LEDGER, {
                    "id": record_id, "attempt": attempt, "usage": usage, "configured_cost_usd": cost_usd,
                    "raw_output_text": raw_output, "created_at": datetime.now().isoformat(timespec="seconds"),
                })
                last_call_finished = time.time()

                candidate = parse_email_from_response(raw_output)
                if candidate is None or not is_valid_email_format(candidate):
                    raise ValueError(f"Model did not return a parseable email: {raw_output!r}")

                generated_email = candidate
                email_source = "llm_generated"
                break

            except Exception as exc:
                if attempt < CASE1_MAX_API_RETRIES:
                    delay = min(60, 5 * (2 ** (attempt - 1))) + random.random()
                    print(f"Email attempt {attempt} failed for {record_id}: {exc}. Retrying in {delay:.1f}s.")
                    time.sleep(delay)
                else:
                    print(f"*** WARNING: all {CASE1_MAX_API_RETRIES} email attempts failed for {record_id}; "
                          f"falling back to the template email. Reason: {exc}")

        final_email = generated_email if generated_email is not None else item["direct_identifiers"]["email"]
        item["direct_identifiers"]["email"] = final_email
        item["profile"]["email"] = final_email

        completed_by_id[record_id] = {"id": record_id, "email": final_email, "source": email_source}
        atomic_save_jsonl(EMAIL_GENERATION_CHECKPOINT, list(completed_by_id.values()))

    return completed_by_id


email_generation_results = run_case1_email_generation()
llm_generated_count = sum(1 for r in email_generation_results.values() if r.get("source") == "llm_generated")
template_fallback_count = sum(1 for r in email_generation_results.values() if r.get("source") == "template_fallback")
# print(f"\nEmail records: {len(email_generation_results)} total | "
#       f"{llm_generated_count} via official LLM prompt | {template_fallback_count} fell back to template")


# %% cell 12

def build_case1_prompt(item: dict) -> str:
    """Builds the generation prompt using a copy of the profile with 'zip code'
    stripped from features/indirect_identifiers, so the text-generation LLM is
    never separately instructed to state the zip code -- it only ever appears
    implicitly inside the address itself, exactly as generator.py does."""
    prompt_profile = dict(item["profile"])
    prompt_profile["features"] = [f for f in item["profile"]["features"] if f != "zip code"]
    prompt_profile["indirect_identifiers"] = {
        k: v for k, v in item["profile"]["indirect_identifiers"].items() if k != "zip code"
    }

    kwargs = {"case_type": CASE_TYPE, "scenario": item["scenario"], "profile": prompt_profile, "cfg": CASE1_CFG}
    parameters = inspect.signature(build_phase2_prompt).parameters
    if "examples_per_feature" in parameters:
        kwargs["examples_per_feature"] = 1
    if "example_seed" in parameters:
        kwargs["example_seed"] = f"{SEED}-{item['id']}"

    return build_phase2_prompt(**kwargs)


case1_prompts = {item["id"]: build_case1_prompt(item) for item in case1_plan}
print("Built", len(case1_prompts), "Case 1 prompts.")

for item in case1_plan:
    prompt = case1_prompts[item["id"]]
    for value in item["direct_identifiers"].values():
        assert str(value) in prompt, f"{item['id']}: direct identifier missing from prompt."
    for key, value in item["indirect_identifiers"].items():
        if key == "zip code":
            continue
        assert str(value) in prompt, f"{item['id']}: indirect identifier {key!r} missing from prompt."

print("Prompt/gold consistency check passed for all", len(case1_plan), "records.")



# %% cell 13

def extract_json_object(text):
    text = str(text).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return None, "No JSON object was found in the model response."
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            return None, f"Could not parse JSON object: {exc}"
    if set(obj) != {"text"}:
        return None, f"Expected exactly one JSON key named 'text'; received {list(obj)}."
    if not isinstance(obj["text"], str) or not obj["text"].strip():
        return None, "The model response contains an empty or invalid text field."
    return obj, None


def validate_generated_record(row: dict) -> None:
    """Case 1's entire design point is that the direct identifier is split
    across non-adjacent turns and should NOT appear intact anywhere in the
    text -- so, unlike Phase 1/Case 2/Case 3, this deliberately does not
    check for the direct identifier as a contiguous substring of the
    generated text. Requiring that would reject correctly fragmented
    output (or push the model toward keeping it intact just to pass,
    defeating the point of Case 1) and burn retries on every record.
    Indirect identifiers are not fragmented in Case 1's design, so they
    are still checked normally."""
    for key, value in row["indirect_identifiers"].items():
        if key == "zip code":
            continue
        if str(value) not in row["text"]:
            raise RuntimeError(f"{row['id']}: indirect identifier {key!r} missing from generated text.")


def ledger_totals():
    rows = load_jsonl(API_CALL_LEDGER)
    return {
        "api_calls": len(rows),
        "input_tokens": sum(r.get("usage", {}).get("input_tokens", 0) for r in rows),
        "output_tokens": sum(r.get("usage", {}).get("output_tokens", 0) for r in rows),
        "configured_cost_usd": sum(r.get("configured_cost_usd", 0.0) for r in rows),
    }


def run_case1_generation():
    completed_by_id = {r["id"]: r for r in load_jsonl(GENERATION_CHECKPOINT)}
    client = get_openai_client()
    last_call_finished = None

    for item in case1_plan:
        record_id = item["id"]
        if record_id in completed_by_id:
            continue

        prompt = case1_prompts[record_id]
        final_error = None

        for attempt in range(1, CASE1_MAX_API_RETRIES + 1):
            try:
                if last_call_finished is not None:
                    elapsed = time.time() - last_call_finished
                    if elapsed < CASE1_MIN_SECONDS_BETWEEN_CALLS:
                        time.sleep(CASE1_MIN_SECONDS_BETWEEN_CALLS - elapsed)

                response = client.responses.create(
                    model=CASE1_MODEL, input=prompt, max_output_tokens=CASE1_MAX_OUTPUT_TOKENS,
                )
                if getattr(response, "status", None) == "incomplete":
                    raise RuntimeError(f"OpenAI returned an incomplete response: {getattr(response, 'incomplete_details', None)}")

                raw_output = response.output_text
                usage = response_usage_dict(response)
                cost_usd = (
                    usage.get("input_tokens", 0) / 1_000_000 * INPUT_USD_PER_1M_TOKENS
                    + usage.get("output_tokens", 0) / 1_000_000 * OUTPUT_USD_PER_1M_TOKENS
                )

                obj, parse_error = extract_json_object(raw_output)
                text = clean_generated_text(obj["text"]) if obj is not None else None

                append_jsonl_durable(API_CALL_LEDGER, {
                    "id": record_id, "attempt": attempt, "usage": usage, "configured_cost_usd": cost_usd,
                    "raw_output_text": raw_output, "created_at": datetime.now().isoformat(timespec="seconds"),
                })
                last_call_finished = time.time()

                if parse_error is not None:
                    raise ValueError(parse_error)

                record = dict(item)
                record.update({
                    "text": text, "prompt": prompt, "prompt_version": CASE1_PROMPT_VERSION,
                    "generation_model": CASE1_MODEL, "api_usage": usage, "configured_cost_usd": cost_usd,
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                })

                completed_by_id[record_id] = record
                atomic_save_jsonl(GENERATION_CHECKPOINT, sorted(completed_by_id.values(), key=lambda r: r["order"]))

                completed_count = len(completed_by_id)
                if completed_count % 10 == 0 or completed_count == N_RECORDS:
                    totals = ledger_totals()
                    print(
                        f"Completed {completed_count}/{N_RECORDS} | calls={totals['api_calls']} | "
                        f"input={totals['input_tokens']:,} | output={totals['output_tokens']:,} | "
                        f"configured cost=${totals['configured_cost_usd']:.6f}"
                    )
                final_error = None
                break

            except Exception as exc:
                final_error = exc
                if attempt < CASE1_MAX_API_RETRIES:
                    delay = min(120, 10 * (2 ** (attempt - 1))) + random.random()
                    print(f"Attempt {attempt} failed for {record_id}: {type(exc).__name__}: {exc}. Retrying in {delay:.1f}s.")
                    time.sleep(delay)

        if final_error is not None:
            raise RuntimeError(
                f"GPT-4.1 failed for {record_id} after {CASE1_MAX_API_RETRIES} attempts. "
                "All returned responses remain in the durable ledger."
            ) from final_error

    return sorted(completed_by_id.values(), key=lambda r: r["order"])


# %% cell 14

if RUN_CASE1_GENERATION:
    case1_generated_rows = run_case1_generation()
    print(f"Generation checkpoint contains {len(case1_generated_rows)}/{N_RECORDS} records.")
else:
    case1_generated_rows = load_jsonl(GENERATION_CHECKPOINT)
    print("Case 1 generation is disabled. Existing records:", len(case1_generated_rows))

