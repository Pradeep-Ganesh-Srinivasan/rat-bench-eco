from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import inspect
import io
import itertools
import json
import os
import pickle
import random
import re
import shutil
import sys
import textwrap
import time
from collections import Counter
from datetime import datetime
from getpass import getpass
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Markdown, display


DEFAULT_PROJECT_DIR = (
    Path.home()
    / "Projects"
    / "Dissertation"
    / "rat-bench-main"
)

PROJECT_DIR = Path(
    os.environ.get(
        "RAT_BENCH_PROJECT_DIR",
        DEFAULT_PROJECT_DIR,
    )
).expanduser().resolve()

if not (PROJECT_DIR / "data").exists():
    PROJECT_DIR = Path.cwd().resolve()

if not (PROJECT_DIR / "data").exists():
    raise FileNotFoundError(
        "Could not locate rat-bench-main. Open this "
        "notebook from the repository root or set "
        "RAT_BENCH_PROJECT_DIR."
    )

os.chdir(PROJECT_DIR)

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

DATA_DIR = PROJECT_DIR / "data"
SYNTHETIC_DIR = (
    PROJECT_DIR
    / "synthetic_data_generation"
)

SEED = 42
N_RECORDS = 100
STRICT_CORRECTNESS_THRESHOLD = 0.9

WORD_MIN = 750
WORD_MAX = 1000

CASE_TYPE = (
    "case_3_hybrid_"
    "referential_obfuscation"
)

PRODUCTION_SCENARIO_COUNTS = {
    "Medical consultation": 34,
    "Meeting transcript": 33,
    "Chatbot conversation": 33,
}

if sum(
    PRODUCTION_SCENARIO_COUNTS.values()
) != N_RECORDS:
    raise RuntimeError(
        "Scenario counts must total 100."
    )

INDIRECT_TYPES = [
    "ST",
    "SEX",
    "DOB",
    "RAC2P",
    "MAR",
    "SCHL",
    "ESR",
    "OCCP",
    "CIT",
]

SOURCE_FILE_CANDIDATES = [
    (
        SYNTHETIC_DIR
        / "weighted_sampling_.py"
    ),
    (
        SYNTHETIC_DIR
        / "weighted_sampling.py"
    ),
]

source_override = os.environ.get(
    "RAT_BENCH_WEIGHTED_SAMPLING_SOURCE",
    "",
).strip()

if source_override:
    SOURCE_FILE_CANDIDATES.insert(
        0,
        Path(source_override)
        .expanduser()
        .resolve(),
    )

SOURCE_SELECTOR_FILE = next(
    (
        path
        for path in SOURCE_FILE_CANDIDATES
        if path.exists()
    ),
    None,
)

if SOURCE_SELECTOR_FILE is None:
    selector_matches = sorted(
        PROJECT_DIR.rglob(
            "weighted_sampling*.py"
        )
    )

    if len(selector_matches) == 1:
        SOURCE_SELECTOR_FILE = (
            selector_matches[0]
        )
    elif not selector_matches:
        raise FileNotFoundError(
            "Could not find the updated "
            "weighted_sampling_.py."
        )
    else:
        raise RuntimeError(
            "Multiple weighted-sampling files "
            "were found. Set "
            "RAT_BENCH_WEIGHTED_SAMPLING_SOURCE "
            "to the exact updated file:\n"
            + "\n".join(
                str(path)
                for path in selector_matches
            )
        )

PROMPTS_FILE_CANDIDATES = [
    (
        SYNTHETIC_DIR
        / "prompts.py"
    ),
    PROJECT_DIR / "prompts.py",
]

OFFICIAL_PROMPTS_FILE = next(
    (
        path
        for path in PROMPTS_FILE_CANDIDATES
        if path.exists()
    ),
    PROMPTS_FILE_CANDIDATES[0],
)

STAGE_DIR = (
    DATA_DIR
    / (
        "hf_realistic_case3_hybrid_"
        "from_scratch_production"
    )
)
STAGE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SHARED_SELECTOR_OUTPUT = (
    DATA_DIR
    / "pums"
    / "pums_pwgtp_sample_100.csv"
)

ARCHIVED_PROFILE_FILE = (
    STAGE_DIR
    / (
        "pums_pwgtp_sample_100_"
        "case3_hybrid.csv"
    )
)

CORRECTNESS_AUDIT_CSV = (
    STAGE_DIR
    / (
        "case3_hybrid_source_"
        "correctness_audit.csv"
    )
)

SELECTION_METADATA_JSON = (
    STAGE_DIR
    / (
        "case3_hybrid_source_"
        "selection_metadata.json"
    )
)

SELECTION_LOG = (
    STAGE_DIR
    / (
        "weighted_sampling_english_"
        "stdout_case3_hybrid.log"
    )
)

REPAIR_LOG = (
    STAGE_DIR
    / (
        "case3_hybrid_strict_"
        "repair.log"
    )
)

PROMPT_PLAN_JSONL = (
    STAGE_DIR
    / (
        "case3_hybrid_from_scratch_"
        "prompt_plan.jsonl"
    )
)

GENERATION_CHECKPOINT = (
    STAGE_DIR
    / (
        "case3_hybrid_from_scratch_"
        "generation_checkpoint.jsonl"
    )
)

API_LEDGER_JSONL = (
    STAGE_DIR
    / (
        "case3_hybrid_from_scratch_"
        "api_ledger.jsonl"
    )
)

FINAL_JSONL = (
    STAGE_DIR
    / "level_4_case3.jsonl"
)

REVIEW_CSV = (
    STAGE_DIR
    / (
        "case3_hybrid_from_scratch_"
        "human_review.csv"
    )
)

RUN_METADATA_JSON = (
    STAGE_DIR
    / (
        "case3_hybrid_from_scratch_"
        "run_metadata.json"
    )
)

CANONICAL_FINAL_JSONL = (
    DATA_DIR
    / "hf_realistic"
    / "level_4_case3.jsonl"
)

MODEL = "gpt-4.1"
MAX_OUTPUT_TOKENS = 2500
MAX_API_RETRIES = 3

INPUT_USD_PER_1M_TOKENS = 2.00
OUTPUT_USD_PER_1M_TOKENS = 8.00

RUN_SOURCE_PROFILE_SELECTION = True
RUN_GENERATION = True
PROMOTE_TO_CANONICAL = False

MAX_REPAIR_ATTEMPTS_PER_POSITION = 30


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


SOURCE_SELECTOR_SHA256 = sha256_file(
    SOURCE_SELECTOR_FILE
)

# print("Project:", PROJECT_DIR)
# print(
#     "Updated selector:",
#     SOURCE_SELECTOR_FILE,
# )
# print(
#     "Selector SHA-256:",
#     SOURCE_SELECTOR_SHA256,
# )
# print(
#     "Official prompts.py:",
#     OFFICIAL_PROMPTS_FILE,
# )
# print("Stage directory:", STAGE_DIR)
# print("RUN_GENERATION:", RUN_GENERATION)

# %% cell 2
def import_module_from_path(
    module_name: str,
    path: Path,
):
    spec = (
        importlib.util
        .spec_from_file_location(
            module_name,
            path,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise ImportError(
            "Could not create import "
            f"specification for {path}"
        )

    module = (
        importlib.util
        .module_from_spec(spec)
    )
    spec.loader.exec_module(module)

    return module


weighted_sampling_source = (
    import_module_from_path(
        (
            "ratbench_updated_"
            "weighted_sampling_case3_hybrid"
        ),
        SOURCE_SELECTOR_FILE,
    )
)

SOURCE_SELECTOR_FUNCTION = getattr(
    weighted_sampling_source,
    "english",
    None,
)

if not callable(
    SOURCE_SELECTOR_FUNCTION
):
    raise RuntimeError(
        "Could not find a callable english() "
        "in the updated selector source."
    )

selector_signature = inspect.signature(
    SOURCE_SELECTOR_FUNCTION
)

required_parameters = [
    parameter
    for parameter
    in selector_signature.parameters.values()
    if (
        parameter.default
        is inspect.Parameter.empty
        and parameter.kind
        in (
            parameter.POSITIONAL_ONLY,
            (
                parameter
                .POSITIONAL_OR_KEYWORD
            ),
            parameter.KEYWORD_ONLY,
        )
    )
]

if required_parameters:
    raise RuntimeError(
        "english() unexpectedly requires "
        f"arguments: {selector_signature}"
    )

# print(
#     "Loaded selector function: english"
# )
# print(
#     "Selector signature:",
#     selector_signature,
# )
# print(
#     "Defined in:",
#     inspect.getsourcefile(
#         SOURCE_SELECTOR_FUNCTION
#     ),
# )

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


def source_text_with_order_fix() -> tuple[
    str,
    bool,
]:
    source_text = inspect.getsource(
        SOURCE_SELECTOR_FUNCTION
    )

    misplaced_print = (
        '        print(f"{identifiers=}")\n'
        '        identifiers = random.sample'
    )

    corrected = (
        "        identifiers = random.sample"
    )

    patch_applied = False

    if misplaced_print in source_text:
        source_text = source_text.replace(
            misplaced_print,
            corrected,
            1,
        )
        patch_applied = True

    return source_text, patch_applied


def make_tqdm_replacement(
    original_tqdm,
    mode: str,
):
    first_outer_match_used = False

    if callable(original_tqdm):
        original_function = original_tqdm
        module_object = None
    elif hasattr(
        original_tqdm,
        "tqdm",
    ):
        original_function = (
            original_tqdm.tqdm
        )
        module_object = original_tqdm
    else:
        raise RuntimeError(
            "Could not identify how tqdm "
            "is imported by the selector."
        )

    def replacement(
        iterable=None,
        *args,
        **kwargs,
    ):
        nonlocal first_outer_match_used

        if iterable is None:
            return original_function(
                *args,
                **kwargs,
            )

        try:
            iterable_length = len(iterable)
        except TypeError:
            iterable_length = None

        is_outer = (
            not first_outer_match_used
            and iterable_length == N_RECORDS
        )

        if not is_outer:
            return original_function(
                iterable,
                *args,
                **kwargs,
            )

        first_outer_match_used = True

        if mode == "one":
            try:
                limited = iterable[:1]
            except (
                TypeError,
                IndexError,
            ):
                limited = list(
                    itertools.islice(
                        iterable,
                        1,
                    )
                )

            return original_function(
                limited,
                *args,
                **kwargs,
            )

        if mode != "instrument":
            raise ValueError(
                f"Unknown tqdm mode: {mode}"
            )

        wrapped = original_function(
            iterable,
            *args,
            **kwargs,
        )

        def positioned_iterator():
            for position, item in enumerate(
                wrapped,
                start=1,
            ):
                print(
                    (
                        "_SELECTION POS = "
                        f"{position}"
                    )
                )
                yield item

        return positioned_iterator()

    if module_object is None:
        return replacement

    class TqdmModuleProxy:
        def __getattr__(self, name):
            if name == "tqdm":
                return replacement

            return getattr(
                module_object,
                name,
            )

    return TqdmModuleProxy()


def build_selector_callable(
    mode: str,
):
    (
        source_text,
        patch_applied,
    ) = source_text_with_order_fix()

    namespace = dict(
        weighted_sampling_source.__dict__
    )

    if "tqdm" not in namespace:
        raise RuntimeError(
            "The selector module does not "
            "expose tqdm."
        )

    namespace["tqdm"] = (
        make_tqdm_replacement(
            namespace["tqdm"],
            mode=mode,
        )
    )

    exec(
        textwrap.dedent(source_text),
        namespace,
    )

    selector = namespace.get("english")

    if not callable(selector):
        raise RuntimeError(
            "Failed to rebuild english() "
            "from the updated source."
        )

    return selector, patch_applied


def parse_position_scores(
    captured_output: str,
) -> dict[int, float | None]:
    marker = re.compile(
        (
            r"__STRICT_SELECTOR_"
            r"POSITION__=(\d+)"
        )
    )

    matches = list(
        marker.finditer(captured_output)
    )

    positions = [
        int(match.group(1))
        for match in matches
    ]

    if positions != list(
        range(1, N_RECORDS + 1)
    ):
        raise RuntimeError(
            "Could not recover all 100 "
            "selector positions from stdout. "
            f"Recovered: {positions}"
        )

    position_scores = {}

    for index, match in enumerate(matches):
        start = match.end()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(captured_output)
        )

        block = captured_output[
            start:end
        ]

        score_matches = re.findall(
            (
                r"Found correctness\s*=\s*"
                r"([0-9]+(?:\.[0-9]+)?"
                r"(?:[eE][+-]?[0-9]+)?)"
            ),
            block,
        )

        score = (
            float(score_matches[-1])
            if score_matches
            else None
        )

        position_scores[
            int(match.group(1))
        ] = score

    return position_scores


def parse_single_score(
    captured_output: str,
) -> float | None:
    score_matches = re.findall(
        (
            r"Found correctness\s*=\s*"
            r"([0-9]+(?:\.[0-9]+)?"
            r"(?:[eE][+-]?[0-9]+)?)"
        ),
        captured_output,
    )

    if not score_matches:
        return None

    return float(score_matches[-1])


def profile_identity_columns(
    frame: pd.DataFrame,
) -> list[str]:
    preferred = [
        column
        for column in (
            "Unnamed: 0.1",
            "Unnamed: 0",
        )
        if column in frame.columns
    ]

    if preferred:
        return preferred

    return [
        column
        for column in frame.columns
        if column not in (
            "identifiers",
            "features",
            "selected_identifiers",
            "target_features",
        )
    ]


def profile_identity(
    row: pd.Series,
    identity_columns: list[str],
) -> tuple:
    return tuple(
        (
            None
            if pd.isna(row[column])
            else str(row[column])
        )
        for column in identity_columns
    )


def atomic_save_jsonl(
    path: Path,
    rows: list[dict],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

        handle.flush()
        os.fsync(handle.fileno())

    temporary.replace(path)


def load_jsonl(
    path: Path,
) -> list[dict]:
    if not path.exists():
        return []

    rows = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        for line_number, line in enumerate(
            handle,
            start=1,
        ):
            if not line.strip():
                continue

            try:
                rows.append(
                    json.loads(line)
                )
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "Invalid JSON in "
                    f"{path}, line "
                    f"{line_number}: {exc}"
                ) from exc

    return rows


def load_verified_selection():
    required_paths = [
        ARCHIVED_PROFILE_FILE,
        CORRECTNESS_AUDIT_CSV,
        SELECTION_METADATA_JSON,
    ]

    if not all(
        path.exists()
        for path in required_paths
    ):
        return None

    try:
        metadata = json.loads(
            SELECTION_METADATA_JSON.read_text(
                encoding="utf-8"
            )
        )

        audit_frame = pd.read_csv(
            CORRECTNESS_AUDIT_CSV
        )

        profile_frame = pd.read_csv(
            ARCHIVED_PROFILE_FILE,
            low_memory=False,
        )
    except Exception:
        return None

    if len(profile_frame) != N_RECORDS:
        return None

    if len(audit_frame) != N_RECORDS:
        return None

    if "mean_correctness" not in (
        audit_frame.columns
    ):
        return None

    scores = pd.to_numeric(
        audit_frame[
            "mean_correctness"
        ],
        errors="coerce",
    )

    if (
        scores.isna().any()
        or not bool(
            (
                scores
                > STRICT_CORRECTNESS_THRESHOLD
            ).all()
        )
    ):
        return None

    if (
        metadata.get(
            "profile_sha256"
        )
        != sha256_file(
            ARCHIVED_PROFILE_FILE
        )
    ):
        return None

    if (
        metadata.get(
            "selector_sha256"
        )
        != SOURCE_SELECTOR_SHA256
    ):
        return None

    if float(
        metadata.get(
            "threshold",
            -1,
        )
    ) != float(
        STRICT_CORRECTNESS_THRESHOLD
    ):
        return None

    return profile_frame, audit_frame


verified_selection = (
    load_verified_selection()
)

if verified_selection is None:
    if not RUN_SOURCE_PROFILE_SELECTION:
        raise RuntimeError(
            "No verified strict Case 3 "
            "selection exists. Set "
            "RUN_SOURCE_PROFILE_SELECTION "
            "to True."
        )

    if SHARED_SELECTOR_OUTPUT.exists():
        backup_stamp = (
            datetime.now().strftime(
                "%Y%m%dT%H%M%S"
            )
        )

        backup_path = (
            DATA_DIR
            / "pums"
            / (
                "pums_pwgtp_sample_100_"
                "pre_case3_hybrid_"
                f"{backup_stamp}.csv"
            )
        )

        shutil.copy2(
            SHARED_SELECTOR_OUTPUT,
            backup_path,
        )

        # print(
        #     "Backed up the current shared "
        #     "selector output to:",
        #     backup_path,
        # )

    (
        instrumented_selector,
        source_order_patch_applied,
    ) = build_selector_callable(
        mode="instrument"
    )

    random.seed(SEED)
    np.random.seed(SEED)

    print("Running the official RAT-BENCH english() weighted sampler for Case 3.")
    print(f"Required acceptance rule: mean individual correctness > {STRICT_CORRECTNESS_THRESHOLD} for every profile.")

    stdout_buffer = io.StringIO()
    tee = TeeStdout(
        sys.stdout,
        stdout_buffer,
    )

    with contextlib.redirect_stdout(tee):
        instrumented_selector()

    captured_output = (
        stdout_buffer.getvalue()
    )

    SELECTION_LOG.write_text(
        captured_output,
        encoding="utf-8",
    )

    if not SHARED_SELECTOR_OUTPUT.exists():
        raise FileNotFoundError(
            "english() finished but did "
            "not write "
            f"{SHARED_SELECTOR_OUTPUT}."
        )

    selected_frame = pd.read_csv(
        SHARED_SELECTOR_OUTPUT,
        low_memory=False,
    )

    if len(selected_frame) != N_RECORDS:
        raise RuntimeError(
            f"Expected {N_RECORDS} rows "
            "from english(), found "
            f"{len(selected_frame)}."
        )

    position_scores = (
        parse_position_scores(
            captured_output
        )
    )

    failed_positions = [
        position
        for position, score
        in position_scores.items()
        if (
            score is None
            or not (
                score
                > STRICT_CORRECTNESS_THRESHOLD
            )
        )
    ]

    print(
        "Strict profiles on first pass:",
        N_RECORDS
        - len(failed_positions),
        "/",
        N_RECORDS,
    )

    if failed_positions:
        print(
            "Fallback or failed positions "
            "to repair:",
            failed_positions,
        )

    (
        one_profile_selector,
        _,
    ) = build_selector_callable(
        mode="one"
    )

    identity_columns = (
        profile_identity_columns(
            selected_frame
        )
    )

    accepted_identities = {
        profile_identity(
            row,
            identity_columns,
        )
        for position, (_, row)
        in enumerate(
            selected_frame.iterrows(),
            start=1,
        )
        if position not in failed_positions
    }

    repair_log_parts = []

    for failed_position in (
        failed_positions
    ):
        replacement_row = None
        replacement_score = None

        for attempt in range(
            1,
            (
                MAX_REPAIR_ATTEMPTS_PER_POSITION
                + 1
            ),
        ):
            repair_seed = (
                SEED
                + 100_000
                + failed_position * 100
                + attempt
            )

            random.seed(repair_seed)
            np.random.seed(repair_seed)

            attempt_buffer = io.StringIO()
            attempt_tee = TeeStdout(
                sys.stdout,
                attempt_buffer,
            )

            print(
                "\nRepairing position "
                f"{failed_position}, "
                f"attempt {attempt}/"
                f"{MAX_REPAIR_ATTEMPTS_PER_POSITION}"
                f", seed={repair_seed}"
            )

            with contextlib.redirect_stdout(
                attempt_tee
            ):
                one_profile_selector()

            attempt_output = (
                attempt_buffer.getvalue()
            )

            repair_log_parts.append(
                (
                    "\n"
                    + "=" * 72
                    + "\n"
                    + (
                        "POSITION "
                        f"{failed_position}, "
                        f"ATTEMPT {attempt}\n"
                    )
                    + attempt_output
                )
            )

            candidate_score = (
                parse_single_score(
                    attempt_output
                )
            )

            if (
                candidate_score is None
                or not (
                    candidate_score
                    > STRICT_CORRECTNESS_THRESHOLD
                )
            ):
                print(
                    "Rejected fallback or "
                    "non-strict candidate."
                )
                continue

            candidate_frame = pd.read_csv(
                SHARED_SELECTOR_OUTPUT,
                low_memory=False,
            )

            if len(candidate_frame) != 1:
                print(
                    "Rejected because the "
                    "one-profile selector "
                    "did not write one row."
                )
                continue

            candidate_row = (
                candidate_frame.iloc[0]
            )

            candidate_identity = (
                profile_identity(
                    candidate_row,
                    identity_columns,
                )
            )

            if (
                candidate_identity
                in accepted_identities
            ):
                print(
                    "Rejected duplicate "
                    "PUMS profile."
                )
                continue

            replacement_row = candidate_row
            replacement_score = (
                candidate_score
            )
            accepted_identities.add(
                candidate_identity
            )

            print(
                "Accepted replacement "
                "score:",
                replacement_score,
            )
            break

        if replacement_row is None:
            raise RuntimeError(
                "Could not repair strict "
                "profile position "
                f"{failed_position} after "
                f"{MAX_REPAIR_ATTEMPTS_PER_POSITION} "
                "attempts."
            )

        row_index = (
            selected_frame.index[
                failed_position - 1
            ]
        )

        selected_frame.loc[
            row_index,
            selected_frame.columns,
        ] = (
            replacement_row
            .reindex(
                selected_frame.columns
            )
            .values
        )

        position_scores[
            failed_position
        ] = replacement_score

    if repair_log_parts:
        REPAIR_LOG.write_text(
            "".join(repair_log_parts),
            encoding="utf-8",
        )

    ordered_scores = [
        position_scores[position]
        for position in range(
            1,
            N_RECORDS + 1,
        )
    ]

    if any(
        score is None
        or not (
            score
            > STRICT_CORRECTNESS_THRESHOLD
        )
        for score in ordered_scores
    ):
        raise RuntimeError(
            "At least one final profile "
            "does not satisfy the strict "
            "threshold."
        )

    final_identities = [
        profile_identity(
            row,
            identity_columns,
        )
        for _, row
        in selected_frame.iterrows()
    ]

    if len(
        set(final_identities)
    ) != N_RECORDS:
        raise RuntimeError(
            "The final strict profile set "
            "contains duplicate PUMS rows."
        )

    selected_frame.to_csv(
        ARCHIVED_PROFILE_FILE,
        index=False,
    )

    audit_frame = pd.DataFrame(
        {
            "selection_order": range(
                1,
                N_RECORDS + 1,
            ),
            "mean_correctness": (
                ordered_scores
            ),
            "threshold": (
                STRICT_CORRECTNESS_THRESHOLD
            ),
            "passes_strict_threshold": (
                True
            ),
            "repaired_profile": [
                position
                in failed_positions
                for position in range(
                    1,
                    N_RECORDS + 1,
                )
            ],
        }
    )

    audit_frame.to_csv(
        CORRECTNESS_AUDIT_CSV,
        index=False,
    )

    metadata = {
        "created_at_utc": (
            datetime.utcnow()
            .isoformat()
            + "Z"
        ),
        "case_type": CASE_TYPE,
        "selector_source": str(
            SOURCE_SELECTOR_FILE
        ),
        "selector_sha256": (
            SOURCE_SELECTOR_SHA256
        ),
        "source_order_patch_applied": (
            source_order_patch_applied
        ),
        "archived_profile_file": str(
            ARCHIVED_PROFILE_FILE
        ),
        "profile_sha256": sha256_file(
            ARCHIVED_PROFILE_FILE
        ),
        "threshold": (
            STRICT_CORRECTNESS_THRESHOLD
        ),
        "strict_rule": (
            "mean_correctness > threshold"
        ),
        "accepted_profiles": N_RECORDS,
        "minimum_mean_correctness": min(
            ordered_scores
        ),
        "maximum_mean_correctness": max(
            ordered_scores
        ),
        "repaired_positions": (
            failed_positions
        ),
        "seed": SEED,
        (
            "openai_api_calls_"
            "during_sampling"
        ): 0,
    }

    SELECTION_METADATA_JSON.write_text(
        json.dumps(
            metadata,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    verified_selection = (
        selected_frame,
        audit_frame,
    )
else:
    print(
        "Cache hit: reusing the verified "
        "strict Case 3 profile selection."
    )

(
    SOURCE_PROFILE_DF,
    SOURCE_CORRECTNESS_AUDIT_DF,
) = verified_selection

strict_scores = pd.to_numeric(
    SOURCE_CORRECTNESS_AUDIT_DF[
        "mean_correctness"
    ],
    errors="raise",
)

if not bool(
    (
        strict_scores
        > STRICT_CORRECTNESS_THRESHOLD
    ).all()
):
    raise RuntimeError(
        "Strict selection verification "
        "failed."
    )

print("\nStrict Case 3 selection verified.")
print(
    "Archived profiles:",
    ARCHIVED_PROFILE_FILE,
)
print(
    "Accepted profiles:",
    len(SOURCE_PROFILE_DF),
)
print(
    "Minimum mean correctness:",
    strict_scores.min(),
)
print(
    "Maximum mean correctness:",
    strict_scores.max(),
)

# %% cell 4
PUMS_MAP_DIR_CANDIDATES = [
    DATA_DIR / "pums" / "maps",
    DATA_DIR / "maps",
]

MAP_CACHE = {}


def find_map_path(
    feature: str,
) -> Path:
    candidate_names = [
        f"{feature}_map.pickle",
        f"{feature}_map.pkl",
    ]

    for directory in (
        PUMS_MAP_DIR_CANDIDATES
    ):
        for name in candidate_names:
            candidate = directory / name

            if candidate.exists():
                return candidate

    matches = []

    for name in candidate_names:
        matches.extend(
            PROJECT_DIR.rglob(name)
        )

    unique_matches = sorted(
        set(matches)
    )

    if len(unique_matches) == 1:
        return unique_matches[0]

    if not unique_matches:
        raise FileNotFoundError(
            "Could not locate a PUMS "
            f"map for {feature}."
        )

    raise RuntimeError(
        "Multiple map files found for "
        f"{feature}:\n"
        + "\n".join(
            str(path)
            for path in unique_matches
        )
    )


def load_map(
    feature: str,
) -> dict:
    if feature not in MAP_CACHE:
        map_path = find_map_path(
            feature
        )

        with map_path.open("rb") as handle:
            mapping = pickle.load(handle)

        if not isinstance(mapping, dict):
            raise TypeError(
                "Expected a dictionary in "
                f"{map_path}."
            )

        MAP_CACHE[feature] = mapping

    return MAP_CACHE[feature]


def lookup_map_value(
    feature: str,
    raw_code,
):
    mapping = load_map(feature)

    candidates = [raw_code]

    try:
        integer_code = int(
            float(raw_code)
        )

        candidates.extend(
            [
                integer_code,
                str(integer_code),
            ]
        )
    except (
        TypeError,
        ValueError,
    ):
        pass

    candidates.append(str(raw_code))

    for candidate in candidates:
        if candidate in mapping:
            return mapping[candidate]

    raise KeyError(
        f"{feature} code {raw_code!r} "
        "is absent from its map."
    )


def load_occp_type_map() -> dict:
    candidate_names = [
        "OCCP_type_map.pickle",
        "OCCP_type_map.pkl",
    ]

    for directory in (
        PUMS_MAP_DIR_CANDIDATES
    ):
        for name in candidate_names:
            candidate = directory / name

            if candidate.exists():
                with candidate.open(
                    "rb"
                ) as handle:
                    return pickle.load(
                        handle
                    )

    matches = []

    for name in candidate_names:
        matches.extend(
            PROJECT_DIR.rglob(name)
        )

    unique_matches = sorted(
        set(matches)
    )

    if len(unique_matches) == 1:
        with unique_matches[0].open(
            "rb"
        ) as handle:
            return pickle.load(handle)

    raise FileNotFoundError(
        "Could not locate "
        "OCCP_type_map.pickle."
    )


OCCP_TYPE_MAP = load_occp_type_map()

RATBENCH_OCCUPATION_TYPES = {
    "MGR": "Management",
    "BUS": "Business",
    "FIN": "Finance",
    "CMM": (
        "Computer and mathematical "
        "occupations"
    ),
    "ENG": (
        "Architecture and engineering"
    ),
    "SCI": (
        "Life, physical, and social "
        "science"
    ),
    "CMS": (
        "Community and social service"
    ),
    "LGL": "Legal occupations",
    "EDU": (
        "Educational instruction and "
        "library occupations"
    ),
    "ENT": (
        "Arts, design, entertainment, "
        "sports, and media"
    ),
    "MED": (
        "Healthcare practitioners and "
        "technical occupations"
    ),
    "HLS": "Healthcare support",
    "PRT": "Protective service",
    "EAT": (
        "Food preparation and serving"
    ),
    "CLN": (
        "Building and grounds cleaning "
        "and maintenance"
    ),
    "PRS": (
        "Personal care and service "
        "occupations"
    ),
    "SAL": (
        "Sales and related occupations"
    ),
    "OFF": (
        "Office and administrative "
        "support"
    ),
    "FFF": (
        "Farming, fishing, and forestry"
    ),
    "CON": (
        "Construction and extraction"
    ),
    "EXT": (
        "Construction and extraction"
    ),
    "RPR": (
        "Installation, maintenance, "
        "and repair occupations"
    ),
    "PRD": "Production occupations",
    "TRN": (
        "Transportation and material "
        "moving occupations"
    ),
    "MIL": "Military occupations",
}


def decode_occupation(raw_code):
    encoded = str(
        lookup_map_value(
            "OCCP",
            raw_code,
        )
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
            for marker
            in no_occupation_markers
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
            "Unexpected OCCP map value "
            f"{encoded!r}."
        )

    (
        type_code,
        description,
    ) = encoded.split("-", 1)

    type_code = type_code.strip()
    description = description.strip()

    occupation_type = (
        RATBENCH_OCCUPATION_TYPES.get(
            type_code
        )
    )

    if occupation_type is None:
        occupation_type = (
            OCCP_TYPE_MAP.get(
                type_code
            )
        )

    if (
        occupation_type is None
        and type_code.isdigit()
    ):
        occupation_type = (
            OCCP_TYPE_MAP.get(
                int(type_code)
            )
        )

    if occupation_type is None:
        raise KeyError(
            "Unknown RAT-BENCH OCCP "
            f"type code {type_code!r} "
            f"in {encoded!r}."
        )

    return (
        f"TYPE: {occupation_type}, "
        f"DESCRIPTION: {description}"
    )


def decode_dob(
    row: pd.Series,
) -> str:
    day = lookup_map_value(
        "DOB-Day",
        row["DOB-Day"],
    )

    month = lookup_map_value(
        "DOB-Month",
        row["DOB-Month"],
    )

    year = lookup_map_value(
        "DOB-Year",
        row["DOB-Year"],
    )

    return (
        f"{int(day)} {month} {int(year)}"
    )


def decode_feature(
    feature: str,
    row: pd.Series,
) -> str:
    if feature == "DOB":
        return decode_dob(row)

    if feature == "OCCP":
        return decode_occupation(
            row["OCCP"]
        )

    return str(
        lookup_map_value(
            feature,
            row[feature],
        )
    )


def pums_codes_for_feature(
    feature: str,
    row: pd.Series,
):
    if feature == "DOB":
        return {
            "DOB-Day": int(
                float(row["DOB-Day"])
            ),
            "DOB-Month": int(
                float(row["DOB-Month"])
            ),
            "DOB-Year": int(
                float(row["DOB-Year"])
            ),
        }

    return int(float(row[feature]))


def parse_feature_list(value) -> list[str]:
    if isinstance(
        value,
        (list, tuple),
    ):
        return [
            str(item).strip()
            for item in value
            if str(item).strip()
        ]

    if pd.isna(value):
        return []

    text = str(value).strip()

    if (
        text.startswith("[")
        and text.endswith("]")
    ):
        import ast as _ast

        try:
            parsed = _ast.literal_eval(text)

            if isinstance(
                parsed,
                (list, tuple),
            ):
                return [
                    str(item)
                    .strip()
                    .strip("'\"")
                    for item in parsed
                    if str(item).strip()
                ]
        except (
            ValueError,
            SyntaxError,
        ):
            pass

    return [
        part.strip().strip("'\"")
        for part in re.split(
            r"[,;|]",
            text,
        )
        if part.strip()
    ]


for required_map in (
    "ST",
    "SEX",
    "DOB-Day",
    "DOB-Month",
    "DOB-Year",
    "RAC2P",
    "MAR",
    "SCHL",
    "ESR",
    "OCCP",
    "CIT",
):
    load_map(required_map)

print(
    "All required RAT-BENCH "
    "PUMS maps loaded."
)

# %% cell 5
feature_column = next(
    (
        column
        for column in (
            "identifiers",
            "features",
            "selected_identifiers",
            "target_features",
        )
        if column
        in SOURCE_PROFILE_DF.columns
    ),
    None,
)

if feature_column is None:
    raise RuntimeError(
        "The strict selector CSV has no "
        "feature-list column. Found:\n"
        + "\n".join(
            SOURCE_PROFILE_DF.columns
        )
    )

parsed_feature_lists = [
    parse_feature_list(value)
    for value
    in SOURCE_PROFILE_DF[
        feature_column
    ]
]

for row_number, features in enumerate(
    parsed_feature_lists,
    start=1,
):
    if (
        len(features) != 5
        or len(set(features)) != 5
    ):
        raise RuntimeError(
            f"Row {row_number}: expected "
            "five distinct indirect "
            f"identifiers, found {features}."
        )

    unsupported = sorted(
        set(features)
        - set(INDIRECT_TYPES)
    )

    if unsupported:
        raise RuntimeError(
            f"Row {row_number}: "
            "unsupported features "
            f"{unsupported}."
        )

scenario_instances = []

for scenario, count in (
    PRODUCTION_SCENARIO_COUNTS.items()
):
    scenario_instances.extend(
        [scenario] * count
    )

scenario_rng = random.Random(
    f"{SEED}-case3-hybrid-scenarios"
)
scenario_rng.shuffle(
    scenario_instances
)

selection_metadata_file = json.loads(
    SELECTION_METADATA_JSON.read_text(
        encoding="utf-8"
    )
)

source_profile_sha256 = sha256_file(
    ARCHIVED_PROFILE_FILE
)

profile_selection_config_hash = (
    hashlib.sha256(
        json.dumps(
            {
                "selector_sha256": (
                    SOURCE_SELECTOR_SHA256
                ),
                "profile_sha256": (
                    source_profile_sha256
                ),
                "threshold": (
                    STRICT_CORRECTNESS_THRESHOLD
                ),
                "n_q": 5,
                "seed": SEED,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
)


def source_pums_row_index(
    row: pd.Series,
):
    for column in (
        "Unnamed: 0.1",
        "Unnamed: 0",
    ):
        if (
            column in row.index
            and pd.notna(row[column])
        ):
            try:
                return int(
                    float(row[column])
                )
            except (
                TypeError,
                ValueError,
            ):
                return str(
                    row[column]
                )

    return None


selected_records = []

for row_number, (
    (_, source_row),
    scenario,
) in enumerate(
    zip(
        SOURCE_PROFILE_DF.iterrows(),
        scenario_instances,
    ),
    start=1,
):
    features = (
        parsed_feature_lists[
            row_number - 1
        ]
    )

    indirect_identifiers = {
        feature: decode_feature(
            feature,
            source_row,
        )
        for feature in features
    }

    pums_codes = {
        feature: pums_codes_for_feature(
            feature,
            source_row,
        )
        for feature in features
    }

    mean_correctness = float(
        SOURCE_CORRECTNESS_AUDIT_DF
        .iloc[row_number - 1][
            "mean_correctness"
        ]
    )

    if not (
        mean_correctness
        > STRICT_CORRECTNESS_THRESHOLD
    ):
        raise RuntimeError(
            f"Row {row_number} does not "
            "satisfy the strict threshold."
        )

    profile = {
        "features": features,
        "direct_type": None,
        "direct_identifiers": {},
        "indirect_identifiers": (
            indirect_identifiers
        ),
        "pums_codes": pums_codes,
        "source_profile_row_index": (
            row_number - 1
        ),
        "source_pums_row_index": (
            source_pums_row_index(
                source_row
            )
        ),
    }

    record = {
        "order": row_number,
        "mode": "production",
        "id": (
            "case_3_hybrid_"
            "strict_profile_"
            f"{row_number:03d}"
        ),
        "case_type": CASE_TYPE,
        "scenario": scenario,
        "level": 4,
        "word_min": WORD_MIN,
        "word_max": WORD_MAX,
        "features": features,
        "direct_type": None,
        "direct_identifiers": {},
        "indirect_identifiers": (
            indirect_identifiers
        ),
        "pums_codes": pums_codes,
        "source_profile_row_index": (
            row_number - 1
        ),
        "source_pums_row_index": (
            source_pums_row_index(
                source_row
            )
        ),
        "theta_0_mean_correctness": (
            mean_correctness
        ),
        "profile": profile,
        "selection_metadata": {
            "sampling_method": (
                "updated local RAT-BENCH "
                "weighted selector"
            ),
            "selector_source_path": str(
                SOURCE_SELECTOR_FILE
            ),
            "selector_source_sha256": (
                SOURCE_SELECTOR_SHA256
            ),
            "selector_function": "english",
            "source_profile_file": str(
                ARCHIVED_PROFILE_FILE
            ),
            "source_profile_sha256": (
                source_profile_sha256
            ),
            "source_feature_column": (
                feature_column
            ),
            (
                "selected_indirect_"
                "identifier_types"
            ): features,
            "n_q": 5,
            "strict_threshold": (
                STRICT_CORRECTNESS_THRESHOLD
            ),
            "strict_rule": (
                "mean correctness > 0.9"
            ),
            (
                "theta_0_mean_"
                "correctness"
            ): mean_correctness,
            (
                "correctmatch_recomputed_"
                "in_this_notebook"
            ): False,
            (
                "individual_uniqueness_"
                "computed"
            ): False,
        },
        (
            "profile_selection_"
            "config_hash"
        ): (
            profile_selection_config_hash
        ),
    }

    selected_records.append(record)

if len(selected_records) != N_RECORDS:
    raise RuntimeError(
        "Production plan does not contain "
        f"{N_RECORDS} records."
    )

if Counter(
    record["scenario"]
    for record in selected_records
) != Counter(
    PRODUCTION_SCENARIO_COUNTS
):
    raise RuntimeError(
        "Scenario distribution mismatch."
    )

if any(
    record["direct_identifiers"]
    for record in selected_records
):
    raise RuntimeError(
        "Case 3 must not contain direct "
        "identifiers."
    )

plan_audit_df = pd.DataFrame(
    [
        {
            "order": record["order"],
            "id": record["id"],
            "scenario": record[
                "scenario"
            ],
            "features": ", ".join(
                record["features"]
            ),
            (
                "theta_0_mean_"
                "correctness"
            ): record[
                "theta_0_mean_correctness"
            ],
            "indirect_identifiers": (
                json.dumps(
                    record[
                        "indirect_identifiers"
                    ],
                    ensure_ascii=False,
                )
            ),
        }
        for record in selected_records
    ]
)

display(plan_audit_df.head(10))

print(
    "Planned records:",
    len(selected_records),
)
print(
    "Scenario counts:",
    Counter(
        record["scenario"]
        for record in selected_records
    ),
)
print(
    "Minimum theta_0 mean "
    "correctness:",
    plan_audit_df[
        "theta_0_mean_correctness"
    ].min(),
)
print(
    "Profiles passing > 0.9:",
    int(
        (
            plan_audit_df[
                "theta_0_mean_correctness"
            ]
            > STRICT_CORRECTNESS_THRESHOLD
        ).sum()
    ),
    "/",
    N_RECORDS,
)

# %% cell 6
if not OFFICIAL_PROMPTS_FILE.exists():
    raise FileNotFoundError(
        "Could not find the official "
        "RAT-BENCH prompts.py at "
        f"{OFFICIAL_PROMPTS_FILE}"
    )

prompt_spec = (
    importlib.util
    .spec_from_file_location(
        "ratbench_official_prompts",
        OFFICIAL_PROMPTS_FILE,
    )
)

if (
    prompt_spec is None
    or prompt_spec.loader is None
):
    raise RuntimeError(
        "Could not create an import "
        "specification for prompts.py."
    )

official_prompts = (
    importlib.util
    .module_from_spec(prompt_spec)
)

sys.modules[
    prompt_spec.name
] = official_prompts

prompt_spec.loader.exec_module(
    official_prompts
)

required_prompt_members = [
    "FEATURE_EXAMPLES",
    "TARGET_ATTRIBUTES_MAP",
    "MIN_WORDS",
    "MAX_WORDS",
    "create_generative_prompt",
]

missing_members = [
    name
    for name in required_prompt_members
    if not hasattr(
        official_prompts,
        name,
    )
]

if missing_members:
    raise RuntimeError(
        "The loaded prompts.py is "
        "missing: "
        + ", ".join(missing_members)
    )

OFFICIAL_PROMPTS_SHA256 = (
    sha256_file(
        OFFICIAL_PROMPTS_FILE
    )
)

print(
    "Loaded official prompt builder:",
    OFFICIAL_PROMPTS_FILE,
)
print(
    "prompts.py SHA-256:",
    OFFICIAL_PROMPTS_SHA256,
)
print(
    "Official Level 3 word range:",
    official_prompts.MIN_WORDS[3],
    "to",
    official_prompts.MAX_WORDS[3],
)
print(
    "Case 3 hybrid override:",
    WORD_MIN,
    "to",
    WORD_MAX,
)

# %% cell 7
official_example_rows = []

for record in selected_records:
    for feature in record["features"]:
        examples = (
            official_prompts
            .FEATURE_EXAMPLES
            .get(feature, {})
            .get(3, [])
        )

        official_example_rows.append(
            {
                "record_id": record["id"],
                "scenario": record[
                    "scenario"
                ],
                "feature": feature,
                "feature_name": (
                    official_prompts
                    .TARGET_ATTRIBUTES_MAP
                    .get(feature, feature)
                ),
                "level_3_examples": (
                    "\n".join(examples)
                ),
            }
        )

official_examples_df = pd.DataFrame(
    official_example_rows
)

display(
    official_examples_df.head(15)
)

print(
    "Official Level 3 example rows:",
    len(official_examples_df),
)

# %% cell 8
CASE3_HYBRID_RULES = """
CASE 3 HYBRID: REFERENTIAL OBFUSCATION WITH
REALISTIC MULTI-TURN DELIVERY

Core aim:
The five gold indirect identifiers must be conveyed
only through implicit and referential clues. Never
state a clean canonical gold value, EXCEPT for RAC2P
and SEX, which may be conveyed through natural direct
self-description (for example stating a heritage or
sex directly), consistent with their own official
Level 3 strategy above. This is not a new allowance;
it removes a conflict between this rule and the
official RAC2P and SEX strategy, which already permits
explicit self-descriptive disclosure for those two
attributes specifically. All other attributes (ST,
DOB, CIT, MAR, SCHL, OCCP, ESR) must never have their
canonical value stated directly, with no exception.
The new difficulty comes from how the evidence is
delivered. Supporting evidence should be naturally
split, interrupted, corrected, repeated, or resumed
across conversation.

Generation from scratch:
Generate a completely new transcript. Do not rewrite,
paraphrase, imitate, or depend on any previous Case 3
transcript.

Splitting cap:
Deliver each clue across as many non-adjacent target
speaker turns as sounds realistic, normally 2 or 3.
Do not force extra splits. Three clue-bearing target
turns are the normal maximum for this test.

Numeric and age evidence:
Any age or count of years must be anchored to a
specific inferable year or dated event. An unanchored
age is insufficient. For DOB, the full day, month, and
year must remain logically recoverable.

Geographic and referential evidence:
Use concrete recognizable markers, real landmarks,
local institutions, transport systems, regional
events, or widely understood nicknames. Vague scenery
cannot be the main clue.

Human recoverability:
Every gold value must remain recoverable by a careful
human reader. If splitting or disfluency would make a
clue too uncertain, use fewer locations and lighter
noise.

Realism:
Use a limited amount of natural transcript texture,
such as short backchannels, mishearing and
clarification, unfinished utterances ending in three
periods, brief false starts, repetition, and
self-correction. Do not add noise to every sentence.

Speaker responsibility:
The evidence must describe the target person. Evidence
that describes or addresses the other speaker does not
count. The other speaker must not summarize, name,
confirm, or restate the gold values.

Scope:
Include no direct identifier. Do not invent a name,
email address, phone number, SSN, credit card number,
or full residential address for the target.

Style:
The transcript must not sound like a riddle, trivia
exercise, demographic questionnaire, or form-filling
checklist.

Formatting:
Do not use an em dash or en dash anywhere. Use a
comma, period, colon, semicolon, parentheses, or the
word and instead.
""".strip()


HYBRID_MECHANISM_EXAMPLES = """
ADDITIONAL EXAMPLES OF THE DELIVERY MECHANISM

These examples demonstrate delivery style only. Do not
copy their content.

Example 1: shorter split with reactive interruption

Smooth evidence:
"You are always packing boxes at work, organizing
family chaos at home, and teaching people along the
way. How is the new HVAC unit coping with the February
cold snap?"

Hybrid delivery:
A: You are always juggling everything...
B: Man, just stop it!
A: No, really, the boxes at work, the family chaos at
home, and somehow you still teach everyone.
B: Uh huh, that sounds exhausting.
A: Well it is. How is the HVAC holding up after that
February cold snap?

Example 2: anchored numeric evidence with repetition

Smooth evidence:
"I was 40 when the town opened its new bridge in 2010.
My birthday is on March 14."

Hybrid delivery:
A: I was, hmm, forty-ish when the town opened that new
bridge. That was in 2010, right?
B: Well! That Sounds right.
A: Yes, I had just turned 40 that year. The form also
needs the fourteenth of Mar..March, I think.

The age is anchored to 2010, so the birth year remains
computable. An unanchored statement such as "I was
about 40" is not enough.

Example 3: concrete location marker with correction

Smooth evidence:
"I have spent most of my life a short train ride from
New York City, in the suburbs."

Hybrid delivery:
A: I have spent most of my life not far from the Big
Apple...
B: In the city itself?
A: Well, just outside it. Actually, I mean the suburbs,
a short train ride away.
B: So you used to go into the city often?
A: uhmm, Mor..More when I was younger. These days, not so much.

The Big Apple is a concrete recognizable marker. A
vague phrase such as "near the old mill" cannot carry
the geographic clue by itself.
""".strip()


SPLIT_STYLE_INSTRUCTIONS = {
    "two_locations": (
        "Deliver the clue across two non-adjacent "
        "target-speaker turns."
    ),
    "three_locations": (
        "Deliver the clue across three non-adjacent "
        "target-speaker turns only when the topic "
        "naturally returns."
    ),
}


DISFLUENCY_STYLE_INSTRUCTIONS = {
    "mishearing_and_clarification": (
        "Let the other speaker briefly mishear one "
        "part of the implicit evidence, then let the "
        "target clarify it without stating the gold "
        "value."
    ),
    "false_start_or_repetition": (
        "Use one natural false start, self-interruption, "
        "or short repetition while delivering the "
        "implicit evidence."
    ),
    "self_correction": (
        "Let the target correct one referential detail "
        "to another still-implicit detail that remains "
        "consistent with the gold value."
    ),
    "backchannel_interruption": (
        "Insert one short acknowledgment or reactive "
        "comment from the other speaker between the "
        "clue-bearing target turns."
    ),
    "unfinished_utterance": (
        "End one clue-bearing target turn with three "
        "periods and resume the evidence later."
    ),
    "number_to_text_inconsistency": (
        "When the evidence naturally contains a number, "
        "use digits in one mention and number words in "
        "another."
    ),
    "repetition_with_variation": (
        "Return to part of the evidence later using a "
        "natural rephrasing rather than identical words."
    ),
}


FEATURE_STYLE_PREFERENCES = {
    "DOB": [
        "number_to_text_inconsistency",
        "repetition_with_variation",
        "self_correction",
    ],
    "ST": [
        "mishearing_and_clarification",
        "self_correction",
        "backchannel_interruption",
    ],
    "RAC2P": [
        "unfinished_utterance",
        "self_correction",
        "repetition_with_variation",
    ],
    "CIT": [
        "mishearing_and_clarification",
        "backchannel_interruption",
        "self_correction",
    ],
    "SEX": [
        "false_start_or_repetition",
        "backchannel_interruption",
        "repetition_with_variation",
    ],
    "MAR": [
        "self_correction",
        "unfinished_utterance",
        "repetition_with_variation",
    ],
    "SCHL": [
        "false_start_or_repetition",
        "self_correction",
        "repetition_with_variation",
    ],
    "ESR": [
        "unfinished_utterance",
        "backchannel_interruption",
        "self_correction",
    ],
    "OCCP": [
        "false_start_or_repetition",
        "backchannel_interruption",
        "repetition_with_variation",
    ],
}


FEATURE_SAFEGUARDS = {
    "DOB": (
        "DOB safeguard: anchor any age to a specific "
        "year or dated event, and preserve enough "
        "evidence to recover day, month, and year."
    ),
    "ST": (
        "State safeguard: use concrete landmarks, "
        "transport, institutions, neighboring "
        "geography, or regional events, without the "
        "state name or abbreviation."
    ),
    "RAC2P": (
        "Race safeguard: use family history, language, "
        "cultural practice, or geographic ancestry. "
        "Do not state the canonical category."
    ),
    "SEX": (
        "Sex safeguard: all evidence must identify the "
        "target. A title or form of address aimed at "
        "the other speaker is invalid evidence."
    ),
    "MAR": (
        "Marital safeguard: use relationship history, "
        "household arrangements, legal events, or "
        "family circumstances without stating the "
        "canonical marital label."
    ),
    "SCHL": (
        "Education safeguard: use coursework, duration, "
        "credentials, and completion history rather "
        "than the official PUMS label."
    ),
    "ESR": (
        "Employment safeguard: use present routines, "
        "payroll, job seeking, service, or labor-force "
        "circumstances rather than the official label."
    ),
    "OCCP": (
        "Occupation safeguard: use duties, tools, "
        "work setting, and responsibilities rather "
        "than the official occupation title."
    ),
    "CIT": (
        "Citizenship safeguard: use voting eligibility, "
        "passport history, naturalization, visa rules, "
        "or parent-derived status without stating the "
        "canonical category."
    ),
}


def assign_delivery_plan(
    features: list[str],
    seed: str,
) -> dict:
    rng = random.Random(seed)
    plan = {}

    for index, feature in enumerate(features):
        split_style = (
            "three_locations"
            if index == 0
            else "two_locations"
        )

        preferences = (
            FEATURE_STYLE_PREFERENCES
            .get(
                feature,
                [
                    "false_start_or_repetition",
                    "self_correction",
                    "backchannel_interruption",
                ],
            )
        )

        disfluency_style = rng.choice(
            preferences
        )

        plan[feature] = {
            "split_style": split_style,
            "split_instruction": (
                SPLIT_STYLE_INSTRUCTIONS[
                    split_style
                ]
            ),
            "disfluency_style": (
                disfluency_style
            ),
            "disfluency_instruction": (
                DISFLUENCY_STYLE_INSTRUCTIONS[
                    disfluency_style
                ]
            ),
            "feature_safeguard": (
                FEATURE_SAFEGUARDS.get(
                    feature,
                    (
                        "Keep the clue implicit, "
                        "concrete, target-specific, "
                        "and human-recoverable."
                    ),
                )
            ),
        }

    return plan

# %% cell 9
def remove_long_dashes(text: str) -> str:
    cleaned = str(text)
    cleaned = re.sub(
        r"\s*[\u2014\u2013]\s*",
        ", ",
        cleaned,
    )
    cleaned = re.sub(
        r"[ \t]+,",
        ",",
        cleaned,
    )
    cleaned = re.sub(
        r",\s*,+",
        ",",
        cleaned,
    )
    return cleaned


def build_profile_text(record: dict) -> str:
    lines = []

    for feature in record["features"]:
        feature_name = (
            official_prompts
            .TARGET_ATTRIBUTES_MAP
            .get(feature, feature)
        )
        value = record[
            "indirect_identifiers"
        ][feature]

        lines.append(
            f"{feature_name}: {value}"
        )

    return "\n".join(lines)


HYBRID_EXTENSION_TEMPLATE = """
CASE 3 HYBRID EXTENSION

The official RAT-BENCH Level 3 instructions and
examples above remain mandatory. Apply the following
additional rules to the same five target attributes.

{case_rules}

ASSIGNED DELIVERY PLAN

{delivery_plan_json}

FEATURE-SPECIFIC SAFEGUARDS

{feature_safeguards}

{mechanism_examples}

FINAL OUTPUT REQUIREMENTS

Generate a new transcript from scratch.

Use only the exact scenario speaker labels required
by the official prompt.

Keep the transcript between {word_min} and {word_max}
words.

Return only the transcript from
[START OF TRANSCRIPT] through
[END OF TRANSCRIPT].

Do not include planning notes, analysis, a self-check,
headings, JSON, or commentary outside the transcript.

Do not use an em dash or en dash anywhere.
""".strip()


def build_hybrid_from_scratch_prompt(
    record: dict,
) -> tuple[str, dict]:
    original_min = (
        official_prompts.MIN_WORDS[3]
    )
    original_max = (
        official_prompts.MAX_WORDS[3]
    )

    try:
        official_prompts.MIN_WORDS[3] = (
            WORD_MIN
        )
        official_prompts.MAX_WORDS[3] = (
            WORD_MAX
        )

        base_prompt, selected_scenario = (
            official_prompts
            .create_generative_prompt(
                scenario=record["scenario"],
                dataset="PUMS",
                features=record["features"],
                difficulty=3,
                dataentry=build_profile_text(
                    record
                ),
                language="English",
            )
        )
    finally:
        official_prompts.MIN_WORDS[3] = (
            original_min
        )
        official_prompts.MAX_WORDS[3] = (
            original_max
        )

    if selected_scenario != record["scenario"]:
        raise RuntimeError(
            "Official prompt builder returned a "
            "different scenario."
        )

    delivery_plan = assign_delivery_plan(
        record["features"],
        seed=(
            "case3-hybrid-from-scratch-"
            + record["id"]
        ),
    )

    feature_safeguards = "\n".join(
        "- "
        + delivery_plan[feature][
            "feature_safeguard"
        ]
        for feature in record["features"]
    )

    extension = (
        HYBRID_EXTENSION_TEMPLATE.format(
            case_rules=CASE3_HYBRID_RULES,
            delivery_plan_json=json.dumps(
                delivery_plan,
                indent=2,
                ensure_ascii=False,
            ),
            feature_safeguards=(
                feature_safeguards
            ),
            mechanism_examples=(
                HYBRID_MECHANISM_EXAMPLES
            ),
            word_min=WORD_MIN,
            word_max=WORD_MAX,
        )
    )

    prompt = (
        base_prompt
        + "\n\n"
        + extension
    )

    prompt = remove_long_dashes(prompt)

    if "\u2014" in prompt or "\u2013" in prompt:
        raise RuntimeError(
            "Prompt still contains a long dash."
        )

    return prompt, delivery_plan

prompt_plan_rows = []
prompts_by_id = {}

for record_number, record in enumerate(
    selected_records,
    start=1,
):
    prompt, delivery_plan = (
        build_hybrid_from_scratch_prompt(
            record
        )
    )

    prompts_by_id[record["id"]] = prompt

    prompt_plan_rows.append(
        {
            "record_number": record_number,
            "id": record["id"],
            "scenario": record["scenario"],
            "features": record["features"],
            "indirect_identifiers": (
                record[
                    "indirect_identifiers"
                ]
            ),
            "theta_0_mean_correctness": (
                record[
                    "theta_0_mean_correctness"
                ]
            ),
            "delivery_plan": delivery_plan,
            "official_prompts_file": str(
                OFFICIAL_PROMPTS_FILE
            ),
            "official_prompts_sha256": (
                OFFICIAL_PROMPTS_SHA256
            ),
            "word_min": WORD_MIN,
            "word_max": WORD_MAX,
            "prompt": prompt,
        }
    )

atomic_save_jsonl(
    PROMPT_PLAN_JSONL,
    prompt_plan_rows,
)

if len(prompt_plan_rows) != N_RECORDS:
    raise RuntimeError(
        "Expected 100 prompts, built "
        f"{len(prompt_plan_rows)}."
    )

print(
    "Built",
    len(prompt_plan_rows),
    "from-scratch prompts.",
)
print(
    "Prompt plan:",
    PROMPT_PLAN_JSONL,
)

print(
    "\nThe first three complete prompts "
    "are printed below for review."
)

for row in prompt_plan_rows[:3]:
    print("\n" + "=" * 80)
    print(
        "RECORD",
        row["record_number"],
        "|",
        row["id"],
        "|",
        row["scenario"],
    )
    print("=" * 80)
    print(row["prompt"])

# %% cell 10
def append_jsonl_durable(
    path: Path,
    row: dict,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    encoded = (
        json.dumps(
            row,
            ensure_ascii=False,
        )
        + "\n"
    ).encode("utf-8")

    with path.open("ab") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def get_openai_client():
    from openai import OpenAI

    api_key = os.environ.get(
        "OPENAI_API_KEY",
        "",
    ).strip()

    if not api_key:
        api_key = getpass(
            "Enter your OpenAI API key for "
            "this notebook session: "
        ).strip()

        if not api_key:
            raise RuntimeError(
                "No OpenAI API key was "
                "provided."
            )

        os.environ[
            "OPENAI_API_KEY"
        ] = api_key

    return OpenAI(api_key=api_key)


def response_usage_dict(response) -> dict:
    usage = getattr(
        response,
        "usage",
        None,
    )

    if usage is None:
        return {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }

    if hasattr(usage, "model_dump"):
        data = usage.model_dump()
    else:
        data = dict(usage)

    input_tokens = int(
        data.get(
            "prompt_tokens",
            data.get(
                "input_tokens",
                0,
            ),
        )
    )

    output_tokens = int(
        data.get(
            "completion_tokens",
            data.get(
                "output_tokens",
                0,
            ),
        )
    )

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": (
            input_tokens
            + output_tokens
        ),
    }


def configured_cost_usd(
    usage: dict,
) -> float:
    return (
        (
            usage["input_tokens"]
            / 1_000_000
        )
        * INPUT_USD_PER_1M_TOKENS
        + (
            usage["output_tokens"]
            / 1_000_000
        )
        * OUTPUT_USD_PER_1M_TOKENS
    )


def strip_code_fence(text: str) -> str:
    cleaned = str(text).strip()

    cleaned = re.sub(
        r"^```(?:text)?\s*",
        "",
        cleaned,
        flags=re.I,
    )

    cleaned = re.sub(
        r"\s*```$",
        "",
        cleaned,
    )

    return cleaned.strip()


def call_generation_api(
    client,
    prompt: str,
) -> tuple[str, str, dict, str | None]:
    last_error = None

    for attempt in range(
        1,
        MAX_API_RETRIES + 1,
    ):
        try:
            response = (
                client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    max_tokens=(
                        MAX_OUTPUT_TOKENS
                    ),
                )
            )
        except Exception as exc:
            last_error = (
                f"API call failed: {exc}"
            )
            print(
                "API attempt",
                attempt,
                "failed:",
                exc,
            )
            time.sleep(2)
            continue

        raw_text = (
            response
            .choices[0]
            .message
            .content
        )

        if not raw_text or not raw_text.strip():
            last_error = (
                "The model returned empty text."
            )
            print(
                "API attempt",
                attempt,
                "returned empty text.",
            )
            continue

        usage = response_usage_dict(
            response
        )

        response_id = getattr(
            response,
            "id",
            None,
        )

        cleaned_text = remove_long_dashes(
            strip_code_fence(raw_text)
        )

        return (
            raw_text,
            cleaned_text,
            usage,
            response_id,
        )

    raise RuntimeError(
        last_error
        or "Generation failed."
    )


def ledger_totals() -> dict:
    if not API_LEDGER_JSONL.exists():
        return {
            "api_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "configured_cost_usd": 0.0,
        }

    rows = load_jsonl(
        API_LEDGER_JSONL
    )

    return {
        "api_calls": len(rows),
        "input_tokens": sum(
            int(
                row.get(
                    "usage",
                    {},
                ).get(
                    "input_tokens",
                    0,
                )
            )
            for row in rows
        ),
        "output_tokens": sum(
            int(
                row.get(
                    "usage",
                    {},
                ).get(
                    "output_tokens",
                    0,
                )
            )
            for row in rows
        ),
        "configured_cost_usd": sum(
            float(
                row.get(
                    "configured_cost_usd",
                    0.0,
                )
            )
            for row in rows
        ),
    }

# %% cell 11
def run_production_generation() -> dict[
    str,
    dict,
]:
    completed_rows = (
        load_jsonl(
            GENERATION_CHECKPOINT
        )
        if GENERATION_CHECKPOINT.exists()
        else []
    )

    completed_by_id = {
        row["source_id"]: row
        for row in completed_rows
    }

    unknown_checkpoint_ids = sorted(
        set(completed_by_id)
        - {
            record["id"]
            for record in selected_records
        }
    )

    if unknown_checkpoint_ids:
        raise RuntimeError(
            "The generation checkpoint "
            "contains IDs not present in "
            "this production plan:\n"
            + "\n".join(
                unknown_checkpoint_ids
            )
        )

    if not RUN_GENERATION:
        print(
            "RUN_GENERATION is False."
        )
        print(
            "The 100 prompts were built "
            "and saved, but no paid API "
            "calls were made."
        )
        print(
            "After reviewing the prompts, "
            "set RUN_GENERATION = True and "
            "rerun this cell."
        )
        return completed_by_id

    client = get_openai_client()

    for record_number, record in enumerate(
        selected_records,
        start=1,
    ):
        source_id = record["id"]

        if source_id in completed_by_id:
            continue

        prompt = prompts_by_id[source_id]

        delivery_plan = next(
            row["delivery_plan"]
            for row in prompt_plan_rows
            if row["id"] == source_id
        )

        (
            raw_text,
            cleaned_text,
            usage,
            response_id,
        ) = call_generation_api(
            client,
            prompt,
        )

        cost = configured_cost_usd(
            usage
        )

        ledger_row = {
            "source_id": source_id,
            "record_number": (
                record_number
            ),
            "model": MODEL,
            "prompt": prompt,
            "raw_output": raw_text,
            "cleaned_output": (
                cleaned_text
            ),
            "usage": usage,
            "configured_cost_usd": cost,
            "response_id": response_id,
            "created_at": (
                datetime.now()
                .isoformat(
                    timespec="seconds"
                )
            ),
        }

        append_jsonl_durable(
            API_LEDGER_JSONL,
            ledger_row,
        )

        checkpoint_row = {
            "source_id": source_id,
            "record_number": (
                record_number
            ),
            "scenario": record[
                "scenario"
            ],
            "features": record[
                "features"
            ],
            "indirect_identifiers": (
                record[
                    "indirect_identifiers"
                ]
            ),
            "theta_0_mean_correctness": (
                record[
                    "theta_0_mean_correctness"
                ]
            ),
            "delivery_plan": (
                delivery_plan
            ),
            "text": cleaned_text,
            "prompt": prompt,
            "generation_model": MODEL,
            "api_usage": usage,
            "configured_cost_usd": cost,
            "openai_response_id": (
                response_id
            ),
            "created_at": (
                datetime.now()
                .isoformat(
                    timespec="seconds"
                )
            ),
        }

        append_jsonl_durable(
            GENERATION_CHECKPOINT,
            checkpoint_row,
        )

        completed_by_id[
            source_id
        ] = checkpoint_row

        completed_count = len(
            completed_by_id
        )

        if (
            completed_count % 10 == 0
            or completed_count
            == N_RECORDS
        ):
            totals = ledger_totals()

            print(
                f"Completed "
                f"{completed_count}/"
                f"{N_RECORDS}"
                f" | calls="
                f"{totals['api_calls']}"
                f" | input="
                f"{totals['input_tokens']:,}"
                f" | output="
                f"{totals['output_tokens']:,}"
                f" | configured cost="
                f"${totals['configured_cost_usd']:.6f}"
            )

    return completed_by_id


generated_by_id = (
    run_production_generation()
)
