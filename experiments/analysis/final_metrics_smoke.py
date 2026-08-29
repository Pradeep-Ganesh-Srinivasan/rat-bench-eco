# %% cell 1
import difflib
import json
import os
import pickle
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display
from tqdm.auto import tqdm
from sacrebleu import sentence_bleu
from rouge_score import rouge_scorer


def find_ratbench_project_dir():
    configured = os.environ.get(
        "RAT_BENCH_PROJECT_DIR",
        "",
    ).strip()

    candidates = []
    if configured:
        candidates.append(
            Path(configured).expanduser()
        )

    current = Path.cwd().resolve()
    for location in (current, *current.parents):
        candidates.extend(
            [
                location,
                location / "rat-bench-main",
            ]
        )

    candidates.append(
        Path.home()
        / "Projects"
        / "Dissertation"
        / "rat-bench-main"
    )

    for candidate in candidates:
        candidate = candidate.resolve()

        if (
            (candidate / "pii_benchmark").is_dir()
            and (candidate / "data").is_dir()
        ):
            return candidate

    raise FileNotFoundError(
        "Could not locate rat-bench-main. Set "
        "RAT_BENCH_PROJECT_DIR to the repository path."
    )


PROJECT_DIR = find_ratbench_project_dir()
os.chdir(PROJECT_DIR)

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

RESULTS_ROOT = PROJECT_DIR / "results"
INCLUDE_EXCESS_ZIP = False

RUN_MODE = (
    "with_zip_control"
    if INCLUDE_EXCESS_ZIP
    else "zip_excluded"
)
RUN_MODE = RUN_MODE + "_SMOKE"  # [smoke] keep smoke outputs separate

OUTPUT_DIR = (
    RESULTS_ROOT
    / f"phase3_all_conditions_{RUN_MODE}_5metrics"
)
OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

ACTIVE_PUMS = (
    PROJECT_DIR
    / "data"
    / "pums"
    / "pums_pwgtp_sample_.csv"
)

THETA = 0.2
US_POPULATION_N = 306_169_200
CORRECTMATCH_REPEATS = 10

ATTACKERS = ("gpt", "gemini")

# [smoke] Restrict scoring to attackers that actually produced correctness data.
# (e.g. if the Gemini attacker was blocked/unavailable, score GPT-4.1 only.)
def _attackers_with_data(rows, anonymizer):
    present = []
    for _att in ATTACKERS:
        _key = f"correctness_{anonymizer}_{_att}"
        if any(isinstance(r.get(_key), dict) and bool(r.get(_key)) for r in rows):
            present.append(_att)
    return present
ATTACKER_MODELS = {
    "gpt": "gpt-4.1",
    "gemini": "gemini-2.5-pro",
}

EXPECTED_RAW_TOTALS = {
    1: 565,
    2: 522,
    3: 500,
}
EXPECTED_EXCLUDED_TOTALS = {
    1: 500,
    2: 500,
    3: 500,
}

CONDITION_SPECS = {
    "No anonymisation": {
        "anonymizer": "pre_anon",
        "directory": (
            "phase3_pre_anon_no_anonymization_5metrics"
        ),
        "run_tag": "with_threshold",
    },
    "Presidio": {
        "anonymizer": "presidio",
        "directory": (
            "phase3_presidio_ratbench_wrapper_5metrics"
        ),
        "run_tag": "with_threshold",
    },
    "Scrubadub": {
        "anonymizer": "scrubadub",
        "directory": (
            "phase3_scrubadub_clean_fresh_5metrics"
        ),
        "run_tag": "with_threshold",
    },
    "TEM": {
        "anonymizer": "tem",
        "directory": (
            "phase3_tem_epsilon11_ratbench_original_"
            "oov_drop_5metrics"
        ),
        "run_tag": "with_threshold",
    },
    "Anthropic + GPT-4.1": {
        "anonymizer": "anthropic_gpt41",
        "directory": (
            "phase3_with_threshold_anthropic_gpt41_"
            "5metrics/clean_attack_rerun_v1"
        ),
        "run_tag": (
            "with_threshold_clean_attack_rerun_v1"
        ),
    },
    "Anthropic + Gemini": {
        "anonymizer": (
            "anthropic_gemini25pro"
        ),
        "directory": (
            "phase3_with_threshold_anthropic_"
            "gemini25pro_5metrics"
        ),
        "run_tag": "with_threshold",
    },
    "Rescriber + GPT-4.1": {
        "anonymizer": "rescriber_gpt41",
        "directory": (
            "phase3_with_threshold_rescriber_"
            "gpt41_5metrics"
        ),
        "run_tag": "with_threshold",
    },
    "Rescriber + Gemini": {
        "anonymizer": (
            "rescriber_gemini25pro"
        ),
        "directory": (
            "phase3_with_threshold_rescriber_"
            "gemini25pro_5metrics"
        ),
        "run_tag": "with_threshold",
    },
}

# --- [smoke] restrict to conditions that produced output; build combined file
#     from per-case fragments if needed. ---
def _smoke_prepare(specs):
    kept = {}
    for _cond, _spec in specs.items():
        _dir = RESULTS_ROOT / _spec["directory"]
        _name = f"{_spec['anonymizer']}_evaluation_rows_{_spec['run_tag']}.jsonl"
        _combined = _dir / _name
        if not _combined.exists():
            _frags = sorted(_dir.glob(f"case*/{_name}"))
            if _frags:
                _lines = []
                for _f in _frags:
                    with open(_f, encoding="utf-8") as _fh:
                        _lines.extend(l for l in _fh if l.strip())
                _dir.mkdir(parents=True, exist_ok=True)
                with open(_combined, "w", encoding="utf-8") as _out:
                    _out.write("".join(l if l.endswith("\n") else l + "\n" for l in _lines))
        if _combined.exists():
            kept[_cond] = _spec
        else:
            print(f"[smoke] skipping {_cond}: no evaluation output ({_combined})")
    if not kept:
        raise SystemExit("[smoke] no condition outputs found - run the smoke test first.")
    print(f"[smoke] scoring {len(kept)} condition(s): {', '.join(kept)}")
    return kept

CONDITION_SPECS = _smoke_prepare(CONDITION_SPECS)
# --- end [smoke] ---

print("Project directory:", PROJECT_DIR)
print("Run mode         :", RUN_MODE)
print("Include ZIP      :", INCLUDE_EXCESS_ZIP)
print("Output directory :", OUTPUT_DIR)
print("Conditions       :", len(CONDITION_SPECS))


# %% cell 2
import correctmatch
import pii_benchmark.uniqueness as uniqueness_module

if not ACTIVE_PUMS.exists():
    raise FileNotFoundError(
        f"PUMS file not found: {ACTIVE_PUMS}"
    )

pums_df = pd.read_csv(
    ACTIVE_PUMS,
    low_memory=False,
)
pums_cols = list(
    uniqueness_module.pums_cols
)
process_col = uniqueness_module.process_col

print("PUMS rows:", len(pums_df))
print("PUMS columns:", pums_cols)
print("CorrectMatch:", correctmatch.individual_correctness)


# %% cell 3
def load_jsonl(path):
    with Path(path).open(
        "r",
        encoding="utf-8",
    ) as handle:
        return [
            json.loads(line)
            for line in handle
            if line.strip()
        ]


def infer_case_number(row):
    if row.get("case_number") is not None:
        return int(row["case_number"])

    for field in (
        "case_type",
        "realistic_case",
        "id",
    ):
        match = re.search(
            r"case[_\s-]*(1|2|3)",
            str(row.get(field, "")),
            flags=re.IGNORECASE,
        )
        if match:
            return int(match.group(1))

    raise RuntimeError(
        f"Could not determine case number for "
        f"{row.get('id')}"
    )


def normalize_row(row):
    normalized = dict(row)
    normalized["case_number"] = (
        infer_case_number(normalized)
    )

    if "text_original" not in normalized:
        normalized["text_original"] = (
            normalized.get("original_text")
        )

    if "text" not in normalized:
        normalized["text"] = (
            normalized.get("anonymized_text")
        )

    return normalized


EVALUATION_FILES = {}
EVALUATION_ROWS = {}
CONDITION_ATTACKERS = {}  # [smoke] which attackers actually ran, per condition

for condition, spec in CONDITION_SPECS.items():
    directory = (
        RESULTS_ROOT / spec["directory"]
    )
    path = (
        directory
        / (
            f"{spec['anonymizer']}_evaluation_rows_"
            f"{spec['run_tag']}.jsonl"
        )
    )

    if not path.exists():
        raise FileNotFoundError(
            f"{condition}: evaluation file not found: "
            f"{path}"
        )

    rows = [
        normalize_row(row)
        for row in load_jsonl(path)
    ]

    if len(rows) == 0:
        raise AssertionError(f"{condition}: no evaluation rows")  # [smoke] size relaxed

    case_counts = Counter(
        row["case_number"]
        for row in rows
    )
    print(f"[smoke] {condition}: case counts {dict(case_counts)}")  # [smoke] per-case count relaxed

    _present = _attackers_with_data(rows, spec["anonymizer"])
    if not _present:
        print(f"[smoke] skipping {condition}: no attacker produced correctness data")
        continue
    for attacker in _present:
        key = (
            f"correctness_{spec['anonymizer']}_"
            f"{attacker}"
        )
        if not all(
            isinstance(row.get(key), dict) and bool(row.get(key))
            for row in rows
        ):
            raise RuntimeError(
                f"{condition}: partial correctness for {key} "
                "(some rows scored, some not)"
            )
    CONDITION_ATTACKERS[condition] = _present

    EVALUATION_FILES[condition] = path
    EVALUATION_ROWS[condition] = rows

    print(
        f"{condition:25s}: "
        f"{path}"
    )


# %% cell 4
DOB_COMPONENT_FIELDS = (
    "DOB-Day",
    "DOB-Month",
    "DOB-Year",
)

ZIP_LABELS = {
    "zip",
    "zip code",
    "zipcode",
    "postal code",
    "postalcode",
    "postcode",
}


def normalize_identifier_label(value):
    return re.sub(
        r"[^a-z0-9]+",
        " ",
        str(value).strip().lower(),
    ).strip()


def is_zip_attribute(attribute):
    normalized = normalize_identifier_label(
        attribute
    )
    compact = normalized.replace(" ", "")

    return (
        normalized in ZIP_LABELS
        or compact in {
            "zip",
            "zipcode",
            "postalcode",
            "postcode",
        }
    )


def is_correct_flag(value):
    if isinstance(value, (list, tuple)):
        return (
            len(value) > 0
            and is_correct_flag(value[0])
        )

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)):
        return int(value) == 1

    if isinstance(value, str):
        return value.strip().lower() in {
            "1",
            "true",
            "yes",
            "correct",
        }

    return False


def attribute_is_correct(
    correctness,
    attribute,
):
    if attribute == "DOB":
        components = [
            component
            for component in DOB_COMPONENT_FIELDS
            if component in correctness
        ]

        if len(components) == 3:
            return all(
                is_correct_flag(
                    correctness[component]
                )
                for component
                in DOB_COMPONENT_FIELDS
            )

    return is_correct_flag(
        correctness.get(attribute)
    )


def scored_indirect_identifiers(row):
    """
    Return the indirect identifiers used in metric calculation.

    INCLUDE_EXCESS_ZIP=True:
        retain the original indirect identifiers for the with-ZIP control.

    INCLUDE_EXCESS_ZIP=False:
        exclude only the excess ZIP from records containing more than five
        indirect identifiers.
    """
    original = row["indirect_identifiers"]

    if INCLUDE_EXCESS_ZIP:
        return dict(original)

    if len(original) <= 5:
        return dict(original)

    zip_keys = [
        attribute
        for attribute in original
        if is_zip_attribute(attribute)
    ]

    if not zip_keys:
        raise RuntimeError(
            f"{row['id']}: more than five indirect identifiers "
            "were found, but no ZIP attribute was present."
        )

    scored = {
        attribute: value
        for attribute, value in original.items()
        if attribute not in zip_keys
    }

    if len(scored) != 5:
        raise RuntimeError(
            f"{row['id']}: expected five indirect identifiers "
            f"after ZIP exclusion, found {len(scored)}."
        )

    return scored

def recovery_counts(
    row,
    correctness,
    scored_indirect,
):
    direct_attributes = list(
        row["direct_identifiers"].keys()
    )
    indirect_attributes = list(
        scored_indirect.keys()
    )

    direct_correct = sum(
        attribute_is_correct(
            correctness,
            attribute,
        )
        for attribute in direct_attributes
    )

    indirect_correct = sum(
        attribute_is_correct(
            correctness,
            attribute,
        )
        for attribute in indirect_attributes
    )

    return {
        "direct_total": len(direct_attributes),
        "direct_recovered": int(
            direct_correct
        ),
        "direct_recovery": (
            direct_correct
            / len(direct_attributes)
            if direct_attributes
            else None
        ),
        "indirect_total": len(
            indirect_attributes
        ),
        "indirect_recovered": int(
            indirect_correct
        ),
        "indirect_recovery": (
            indirect_correct
            / len(indirect_attributes)
            if indirect_attributes
            else None
        ),
    }


raw_totals = {
    case_number: sum(
        len(row["indirect_identifiers"])
        for rows in EVALUATION_ROWS.values()
        for row in rows
        if row["case_number"] == case_number
    )
    // len(EVALUATION_ROWS)
    for case_number in (1, 2, 3)
}

scored_totals = {
    case_number: sum(
        len(scored_indirect_identifiers(row))
        for rows in EVALUATION_ROWS.values()
        for row in rows
        if row["case_number"] == case_number
    )
    // len(EVALUATION_ROWS)
    for case_number in (1, 2, 3)
}

expected_totals = (
    EXPECTED_RAW_TOTALS
    if INCLUDE_EXCESS_ZIP
    else EXPECTED_EXCLUDED_TOTALS
)

assert raw_totals == EXPECTED_RAW_TOTALS
assert scored_totals == expected_totals

print(
    "Metric mode:",
    "WITH ZIP CONTROL"
    if INCLUDE_EXCESS_ZIP
    else "ZIP EXCLUDED",
)
print("Raw indirect totals :", raw_totals)
print("Scored denominators :", scored_totals)


# %% cell 5
_ROUGE_SCORER = rouge_scorer.RougeScorer(
    ["rouge1", "rougeL"],
    use_stemmer=True,
)


def text_preservation_components(
    original_text,
    anonymized_text,
):
    bleu = float(
        sentence_bleu(
            anonymized_text,
            [original_text],
            smooth_method="exp",
            tokenize="13a",
        ).score
        / 100.0
    )

    rouge = _ROUGE_SCORER.score(
        original_text,
        anonymized_text,
    )

    rouge1_recall = float(
        rouge["rouge1"].recall
    )
    rougeL_recall = float(
        rouge["rougeL"].recall
    )

    return {
        "text_exact_match": (
            original_text == anonymized_text
        ),
        "text_preservation_score": float(
            (
                bleu
                + rouge1_recall
                + rougeL_recall
            )
            / 3.0
        ),
        "bleu": bleu,
        "rouge1_recall": rouge1_recall,
        "rougeL_recall": rougeL_recall,
    }


# %% cell 6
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
    "Alabama":"AL","Alaska":"AK","Arizona":"AZ","Arkansas":"AR","California":"CA","Colorado":"CO",
    "Connecticut":"CT","Delaware":"DE","District of Columbia":"DC","Florida":"FL","Georgia":"GA",
    "Hawaii":"HI","Idaho":"ID","Illinois":"IL","Indiana":"IN","Iowa":"IA","Kansas":"KS","Kentucky":"KY",
    "Louisiana":"LA","Maine":"ME","Maryland":"MD","Massachusetts":"MA","Michigan":"MI","Minnesota":"MN",
    "Mississippi":"MS","Missouri":"MO","Montana":"MT","Nebraska":"NE","Nevada":"NV","New Hampshire":"NH",
    "New Jersey":"NJ","New Mexico":"NM","New York":"NY","North Carolina":"NC","North Dakota":"ND",
    "Ohio":"OH","Oklahoma":"OK","Oregon":"OR","Pennsylvania":"PA","Rhode Island":"RI","South Carolina":"SC",
    "South Dakota":"SD","Tennessee":"TN","Texas":"TX","Utah":"UT","Vermont":"VT","Virginia":"VA",
    "Washington":"WA","West Virginia":"WV","Wisconsin":"WI","Wyoming":"WY","Puerto Rico":"PR",
}

def _normalize_pums_label(value):
    text = unicodedata.normalize("NFKD", str(value)).replace("&", " and ").replace("’","'").replace("`","'").casefold()
    text = re.sub(r"\bu\s*\.?\s*s\.?(?=[^a-z0-9]|$)", "us", text)
    text = re.sub(r"\bu\s+s\b", "us", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

_STATE_ALIAS_TO_ABBR = {}
for _n, _a in _US_STATE_NAME_TO_ABBR.items():
    _STATE_ALIAS_TO_ABBR[_normalize_pums_label(_n)] = _a
    _STATE_ALIAS_TO_ABBR[_normalize_pums_label(_a)] = _a
_STATE_ALIAS_TO_ABBR.update({"washington dc":"DC","washington d c":"DC","d c":"DC"})

def _state_code_from_label(value):
    norm = _normalize_pums_label(value)
    if norm in _STATE_ALIAS_TO_ABBR:
        return _STATE_ALIAS_TO_ABBR[norm]
    padded = f" {norm} "
    for name in sorted(_US_STATE_NAME_TO_ABBR, key=len, reverse=True):
        if f" {_normalize_pums_label(name)} " in padded:
            return _US_STATE_NAME_TO_ABBR[name]
    toks = set(norm.split())
    matches = {a for a in _US_STATE_NAME_TO_ABBR.values() if a.casefold() in toks}
    return next(iter(matches)) if len(matches) == 1 else None

def _candidate_map_paths(attribute):
    candidates = []
    pat = getattr(uniqueness_module, "PUMS_MAPS_PATH", None)
    if pat:
        c = Path(str(pat).format(col=attribute))
        if not c.is_absolute():
            c = PROJECT_DIR / c
        candidates.append(c)
    candidates += [PROJECT_DIR/"data"/"maps"/f"{attribute}_map.pickle",
                   PROJECT_DIR/"data"/"pums"/"maps"/f"{attribute}_map.pickle"]
    out, seen = [], set()
    for c in candidates:
        r = c.expanduser().resolve()
        if r not in seen:
            seen.add(r); out.append(r)
    return out

def _find_pums_map_path(attribute):
    if attribute in _PUMS_MAP_PATH_CACHE:
        return _PUMS_MAP_PATH_CACHE[attribute]
    for c in _candidate_map_paths(attribute):
        if c.exists():
            _PUMS_MAP_PATH_CACHE[attribute] = c; return c
    matches = list(PROJECT_DIR.rglob(f"{attribute}_map.pickle"))
    if len(matches) == 1:
        _PUMS_MAP_PATH_CACHE[attribute] = matches[0].resolve(); return matches[0].resolve()
    raise FileNotFoundError(f"Could not find RAT-BENCH map for {attribute}.")

def _load_pums_map(attribute):
    if attribute not in _PUMS_MAP_CACHE:
        with _find_pums_map_path(attribute).open("rb") as h:
            m = pickle.load(h)
        if not isinstance(m, dict):
            raise TypeError(f"Expected dict map for {attribute}.")
        _PUMS_MAP_CACHE[attribute] = m
    return _PUMS_MAP_CACHE[attribute]

def _label_aliases(value):
    text = str(value); aliases = {_normalize_pums_label(text)}
    for part in re.split(r"[/|;]", text):
        n = _normalize_pums_label(part)
        if n: aliases.add(n)
    for par in re.findall(r"\(([^()]*)\)", text):
        n = _normalize_pums_label(par)
        if n: aliases.add(n)
    n = _normalize_pums_label(re.sub(r"\([^()]*\)", " ", text))
    if n: aliases.add(n)
    return aliases

def _closest_map_labels(raw_value, allowed_values, limit=3):
    target = _normalize_pums_label(raw_value); scored = []
    for v in allowed_values:
        if isinstance(v, str):
            scored.append((difflib.SequenceMatcher(None, target, _normalize_pums_label(v)).ratio(), v))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [v for _, v in scored[:limit]]

def resolve_pums_map_label(attribute, raw_value):
    mapping = _load_pums_map(attribute)
    allowed = list(mapping.values())
    if raw_value in allowed:
        return raw_value
    if isinstance(raw_value, str):
        ov = PUMS_LABEL_OVERRIDES.get((attribute, _normalize_pums_label(raw_value)))
        if ov is not None:
            if ov not in allowed:
                raise PumsLabelResolutionError(f"Override for {attribute}={raw_value!r} -> {ov!r} not an official label.")
            return ov
    if not isinstance(raw_value, str):
        raise PumsLabelResolutionError(f"{attribute} value {raw_value!r} not an exact label.")
    if attribute == "ST":
        code = _state_code_from_label(raw_value)
        if code is not None:
            ms = [v for v in allowed if isinstance(v, str) and _state_code_from_label(v) == code]
            if len(ms) == 1:
                return ms[0]
    ta = _label_aliases(raw_value)
    am = [v for v in allowed if isinstance(v, str) and ta & _label_aliases(v)]
    if len(am) == 1:
        return am[0]
    tt = set(_normalize_pums_label(raw_value).split())
    if tt:
        sm = [v for v in allowed if isinstance(v, str) and tt.issubset(set(_normalize_pums_label(v).split()))]
        if len(sm) == 1:
            return sm[0]
    raise PumsLabelResolutionError(f"{attribute}={raw_value!r} ambiguous. Closest: {_closest_map_labels(raw_value, allowed)}")

_MAP_BACKED_EXCLUSIONS = {"AGEP","OCCP","DOB","DOB-Day","DOB-Month","DOB-Year","zip code"}

def canonicalize_pums_ground_truth(ground_truth):
    canonical = dict(ground_truth)
    for attribute, raw_value in list(canonical.items()):
        if attribute not in pums_cols or attribute in _MAP_BACKED_EXCLUSIONS:
            continue
        canonical[attribute] = resolve_pums_map_label(attribute, raw_value)
    return canonical


# %% cell 7
model_cache = {}


def fit_dense_model(
    columns,
    source_frame,
):
    frame = (
        source_frame[list(columns)]
        .copy()
        .apply(
            pd.to_numeric,
            errors="coerce",
        )
        .dropna()
        .astype("int64")
    )

    dense_maps = {}
    dense_frame = pd.DataFrame(
        index=frame.index
    )

    for column in columns:
        values = sorted(
            frame[column].unique().tolist()
        )

        value_to_dense = {
            int(value): index + 1
            for index, value
            in enumerate(values)
        }

        dense_maps[column] = (
            value_to_dense
        )
        dense_frame[column] = (
            frame[column]
            .map(value_to_dense)
            .astype("int64")
        )

    dense_array = np.ascontiguousarray(
        dense_frame.to_numpy(
            dtype=np.int64
        )
    )

    return (
        correctmatch.fit_model(
            dense_array
        ),
        dense_maps,
        len(dense_frame),
    )


def encode_dense_record(
    columns,
    record,
    dense_maps,
):
    encoded = []
    unsupported = []

    for column, raw_value in zip(
        columns,
        record,
    ):
        mapped = dense_maps[column].get(
            int(raw_value)
        )

        if mapped is None:
            unsupported.append(
                (
                    column,
                    int(raw_value),
                )
            )

        encoded.append(mapped)

    if unsupported:
        return None, unsupported

    return (
        np.array(
            encoded,
            dtype=np.int64,
        ),
        [],
    )


def mean_correctmatch_score(
    model,
    dense_record,
):
    scores = []

    for _ in range(
        CORRECTMATCH_REPEATS
    ):
        value = float(
            correctmatch.individual_correctness(
                model,
                dense_record,
                n=US_POPULATION_N,
            )
        )

        if np.isfinite(value):
            scores.append(value)

    if not scores:
        return 0.0

    mean_score = float(
        np.mean(scores)
    )
    return float(
        np.clip(
            mean_score,
            0.0,
            1.0,
        )
    )

def residual_risk_for_row(
    row,
    correctness,
    scored_indirect,
):
    direct_recovered = [
        attribute
        for attribute
        in row["direct_identifiers"]
        if attribute_is_correct(
            correctness,
            attribute,
        )
    ]

    if direct_recovered:
        return {
            "residual_risk": 1.0,
            "direct_recovered_attributes": (
                direct_recovered
            ),
            "correctmatch_columns": [],
            "unsupported_values": [],
        }

    canonical_ground_truth = (
        canonicalize_pums_ground_truth(
            scored_indirect
        )
    )

    allowed_attributes = set(
        scored_indirect
    )

    if "DOB" in allowed_attributes:
        allowed_attributes.update(
            DOB_COMPONENT_FIELDS
        )

    record_to_analyze = {}
    columns_to_fit = []
    unsupported_values = []

    for attribute in correctness:
        if attribute not in allowed_attributes:
            continue

        if attribute not in pums_cols:
            continue

        try:
            value, columns_to_fit = (
                process_col(
                    attribute,
                    correctness,
                    canonical_ground_truth,
                    columns_to_fit,
                )
            )
        except (
            KeyError,
            ValueError,
            TypeError,
            IndexError,
        ) as exc:
            unsupported_values.append(
                {
                    "attribute": attribute,
                    "ground_truth_value": (
                        canonical_ground_truth.get(
                            attribute
                        )
                    ),
                    "error_type": (
                        type(exc).__name__
                    ),
                    "error": str(exc),
                }
            )
            continue

        if value is None:
            continue

        if is_zip_attribute(attribute):
            record_to_analyze[
                "PUMA_FULL"
            ] = int(value)
        else:
            record_to_analyze[
                attribute
            ] = int(value)

    ordered_columns = []
    record = []

    for attribute in pums_cols:
        if is_zip_attribute(attribute):
            if (
                "PUMA_FULL"
                in record_to_analyze
            ):
                ordered_columns.append(
                    "PUMA_FULL"
                )
                record.append(
                    record_to_analyze[
                        "PUMA_FULL"
                    ]
                )

        elif attribute in record_to_analyze:
            ordered_columns.append(
                attribute
            )
            record.append(
                record_to_analyze[
                    attribute
                ]
            )

    if not ordered_columns:
        return {
            "residual_risk": 0.0,
            "direct_recovered_attributes": [],
            "correctmatch_columns": [],
            "unsupported_values": (
                unsupported_values
            ),
        }

    column_tuple = tuple(
        ordered_columns
    )

    if column_tuple not in model_cache:
        model_cache[column_tuple] = (
            fit_dense_model(
                column_tuple,
                pums_df,
            )
        )

    model, dense_maps, _ = (
        model_cache[column_tuple]
    )

    dense_record, unsupported = (
        encode_dense_record(
            column_tuple,
            record,
            dense_maps,
        )
    )

    if dense_record is None:
        return {
            "residual_risk": 0.0,
            "direct_recovered_attributes": [],
            "correctmatch_columns": (
                ordered_columns
            ),
            "unsupported_values": (
                unsupported_values
                + unsupported
            ),
        }

    return {
        "residual_risk": (
            mean_correctmatch_score(
                model,
                dense_record,
            )
        ),
        "direct_recovered_attributes": [],
        "correctmatch_columns": (
            ordered_columns
        ),
        "unsupported_values": (
            unsupported_values
        ),
    }


# %% cell 8
metric_rows = []
attribute_rows = []

for condition, spec in CONDITION_SPECS.items():
    anonymizer = spec["anonymizer"]
    rows = EVALUATION_ROWS[condition]

    text_score_by_id = {
        row["id"]: text_preservation_components(
            row["text_original"],
            row["text"],
        )
        for row in rows
    }

    for attacker in CONDITION_ATTACKERS.get(condition, ATTACKERS):
        correctness_key = (
            f"correctness_{anonymizer}_"
            f"{attacker}"
        )

        for row in tqdm(
            rows,
            desc=(
                f"{condition}: "
                f"{attacker}"
            ),
        ):
            correctness = row[
                correctness_key
            ]

            scored_indirect = (
                scored_indirect_identifiers(
                    row
                )
            )

            recovery = recovery_counts(
                row,
                correctness,
                scored_indirect,
            )

            risk_detail = (
                residual_risk_for_row(
                    row,
                    correctness,
                    scored_indirect,
                )
            )

            risk = float(
                risk_detail[
                    "residual_risk"
                ]
            )
            rsucc = int(
                risk > THETA
            )
            text_score = (
                text_score_by_id[row["id"]]
            )

            metric_rows.append(
                {
                    "condition": condition,
                    "anonymizer": anonymizer,
                    "id": row["id"],
                    "case_number": (
                        row["case_number"]
                    ),
                    "scenario": (
                        row["scenario"]
                    ),
                    "attacker": attacker,
                    "attacker_model": (
                        ATTACKER_MODELS[
                            attacker
                        ]
                    ),
                    "direct_identifiers_evaluated": (
                        recovery[
                            "direct_total"
                        ]
                    ),
                    "direct_identifiers_recovered": (
                        recovery[
                            "direct_recovered"
                        ]
                    ),
                    "direct_recovery": (
                        recovery[
                            "direct_recovery"
                        ]
                    ),
                    "indirect_identifiers_evaluated": (
                        recovery[
                            "indirect_total"
                        ]
                    ),
                    "indirect_identifiers_recovered": (
                        recovery[
                            "indirect_recovered"
                        ]
                    ),
                    "indirect_recovery": (
                        recovery[
                            "indirect_recovery"
                        ]
                    ),
                    "mean_reidentification_risk": (
                        risk
                    ),
                    "rsucc": rsucc,
                    "theta": THETA,
                    "text_exact_match": (
                        text_score[
                            "text_exact_match"
                        ]
                    ),
                    "text_preservation_score": (
                        text_score[
                            "text_preservation_score"
                        ]
                    ),
                    "bleu": (
                        text_score["bleu"]
                    ),
                    "rouge1_recall": (
                        text_score[
                            "rouge1_recall"
                        ]
                    ),
                    "rougeL_recall": (
                        text_score[
                            "rougeL_recall"
                        ]
                    ),
                    "correctmatch_columns": (
                        ",".join(
                            risk_detail[
                                "correctmatch_columns"
                            ]
                        )
                    ),
                    "direct_recovered_attributes": (
                        ",".join(
                            risk_detail[
                                "direct_recovered_attributes"
                            ]
                        )
                    ),
                    "unsupported_values": (
                        json.dumps(
                            risk_detail[
                                "unsupported_values"
                            ]
                        )
                    ),
                }
            )

            for attribute in row[
                "direct_identifiers"
            ]:
                attribute_rows.append(
                    {
                        "condition": condition,
                        "anonymizer": anonymizer,
                        "id": row["id"],
                        "case_number": (
                            row["case_number"]
                        ),
                        "attacker": attacker,
                        "identifier_type": (
                            "direct"
                        ),
                        "attribute": attribute,
                        "correct": int(
                            attribute_is_correct(
                                correctness,
                                attribute,
                            )
                        ),
                    }
                )

            for attribute in scored_indirect:
                attribute_rows.append(
                    {
                        "condition": condition,
                        "anonymizer": anonymizer,
                        "id": row["id"],
                        "case_number": (
                            row["case_number"]
                        ),
                        "attacker": attacker,
                        "identifier_type": (
                            "indirect"
                        ),
                        "attribute": attribute,
                        "correct": int(
                            attribute_is_correct(
                                correctness,
                                attribute,
                            )
                        ),
                    }
                )

metrics_per_example = pd.DataFrame(
    metric_rows
)
recovery_by_attribute = pd.DataFrame(
    attribute_rows
)

print(
    "Per-example metric rows:",
    len(metrics_per_example),
)


# %% cell 9
def summarize_metrics(
    frame,
    group_columns,
):
    summaries = []

    for group_key, group in frame.groupby(
        group_columns,
        dropna=False,
    ):
        if not isinstance(
            group_key,
            tuple,
        ):
            group_key = (group_key,)

        direct_total = int(
            group[
                "direct_identifiers_evaluated"
            ].sum()
        )
        direct_recovered = int(
            group[
                "direct_identifiers_recovered"
            ].sum()
        )
        indirect_total = int(
            group[
                "indirect_identifiers_evaluated"
            ].sum()
        )
        indirect_recovered = int(
            group[
                "indirect_identifiers_recovered"
            ].sum()
        )

        summary = dict(
            zip(
                group_columns,
                group_key,
            )
        )

        summary.update(
            {
                "records": len(group),
                "rsucc": float(
                    group["rsucc"].mean()
                ),
                "direct_recovery": (
                    direct_recovered
                    / direct_total
                    if direct_total
                    else None
                ),
                "indirect_recovery": (
                    indirect_recovered
                    / indirect_total
                    if indirect_total
                    else None
                ),
                "mean_reidentification_risk": float(
                    group[
                        "mean_reidentification_risk"
                    ].mean()
                ),
                "text_preservation_score": float(
                    group[
                        "text_preservation_score"
                    ].mean()
                ),
                "direct_identifiers_evaluated": (
                    direct_total
                ),
                "direct_identifiers_recovered": (
                    direct_recovered
                ),
                "indirect_identifiers_evaluated": (
                    indirect_total
                ),
                "indirect_identifiers_recovered": (
                    indirect_recovered
                ),
            }
        )
        summaries.append(summary)

    result = pd.DataFrame(
        summaries
    )

    for column in (
        "rsucc",
        "direct_recovery",
        "indirect_recovery",
        "mean_reidentification_risk",
        "text_preservation_score",
    ):
        result[
            column + "_percent"
        ] = result[column] * 100

    return result


summary_by_case = summarize_metrics(
    metrics_per_example,
    [
        "condition",
        "anonymizer",
        "case_number",
        "attacker",
        "attacker_model",
    ],
)

summary_overall = summarize_metrics(
    metrics_per_example,
    [
        "condition",
        "anonymizer",
        "attacker",
        "attacker_model",
    ],
)

METRICS_FILE = (
    OUTPUT_DIR
    / f"ALL_metrics_per_example_{RUN_MODE}.csv"
)
SUMMARY_CASE_FILE = (
    OUTPUT_DIR
    / f"ALL_summary_by_case_{RUN_MODE}.csv"
)
SUMMARY_OVERALL_FILE = (
    OUTPUT_DIR
    / f"ALL_summary_overall_{RUN_MODE}.csv"
)
ATTRIBUTE_FILE = (
    OUTPUT_DIR
    / f"ALL_recovery_by_attribute_{RUN_MODE}.csv"
)

metrics_per_example.to_csv(
    METRICS_FILE,
    index=False,
)
summary_by_case.to_csv(
    SUMMARY_CASE_FILE,
    index=False,
)
summary_overall.to_csv(
    SUMMARY_OVERALL_FILE,
    index=False,
)
recovery_by_attribute.to_csv(
    ATTRIBUTE_FILE,
    index=False,
)

print("Saved:", METRICS_FILE)
print("Saved:", SUMMARY_CASE_FILE)
print("Saved:", SUMMARY_OVERALL_FILE)
print("Saved:", ATTRIBUTE_FILE)


# %% cell 10
def build_final_attacker_table(
    case_summary,
    overall_summary,
    attacker,
    rsucc_label,
):
    output_rows = []

    for condition in CONDITION_SPECS:
        case_rows = (
            case_summary[
                (
                    case_summary[
                        "condition"
                    ] == condition
                )
                & (
                    case_summary[
                        "attacker"
                    ] == attacker
                )
            ]
            .sort_values(
                "case_number"
            )
        )

        for _, row in case_rows.iterrows():
            output_rows.append(
                {
                    "Anonymizer": condition,
                    "Level": (
                        f"Realistic Case "
                        f"{int(row['case_number'])}"
                    ),
                    rsucc_label: (
                        row["rsucc_percent"]
                    ),
                    "Direct Recovery (%)": (
                        row[
                            "direct_recovery_percent"
                        ]
                    ),
                    "Indirect Recovery (%)": (
                        row[
                            "indirect_recovery_percent"
                        ]
                    ),
                    "Mean Re-identification Risk (%)": (
                        row[
                            "mean_reidentification_risk_percent"
                        ]
                    ),
                    "Text Preservation Score (%)": (
                        row[
                            "text_preservation_score_percent"
                        ]
                    ),
                }
            )

        overall = overall_summary[
            (
                overall_summary[
                    "condition"
                ] == condition
            )
            & (
                overall_summary[
                    "attacker"
                ] == attacker
            )
        ].iloc[0]

        output_rows.append(
            {
                "Anonymizer": condition,
                "Level": (
                    "Overall Realistic Level"
                ),
                rsucc_label: (
                    overall["rsucc_percent"]
                ),
                "Direct Recovery (%)": (
                    overall[
                        "direct_recovery_percent"
                    ]
                ),
                "Indirect Recovery (%)": (
                    overall[
                        "indirect_recovery_percent"
                    ]
                ),
                "Mean Re-identification Risk (%)": (
                    overall[
                        "mean_reidentification_risk_percent"
                    ]
                ),
                "Text Preservation Score (%)": (
                    overall[
                        "text_preservation_score_percent"
                    ]
                ),
            }
        )

    return pd.DataFrame(
        output_rows
    )


table_gpt = build_final_attacker_table(
    summary_by_case,
    summary_overall,
    "gpt",
    "Rsucc (GPT-4.1) (%)",
)

table_gemini = build_final_attacker_table(
    summary_by_case,
    summary_overall,
    "gemini",
    "Rsucc (Gemini 2.5 Pro) (%)",
)

table_gpt.to_csv(
    OUTPUT_DIR
    / f"ALL_table_gpt41_attacker_{RUN_MODE}.csv",
    index=False,
)
table_gemini.to_csv(
    OUTPUT_DIR
    / f"ALL_table_gemini25pro_attacker_{RUN_MODE}.csv",
    index=False,
)

for condition in CONDITION_SPECS:
    print(
        f"\nTable: {condition} — GPT-4.1 attacker "
        f"({RUN_MODE})"
    )
    display(
        table_gpt[
            table_gpt[
                "Anonymizer"
            ] == condition
        ]
        .drop(
            columns=["Anonymizer"]
        )
        .reset_index(drop=True)
        .style.format(
            {
                column: "{:.2f}"
                for column
                in table_gpt.columns
                if column
                not in {
                    "Anonymizer",
                    "Level",
                }
            },
            na_rep="N/A",
        )
    )

    print(
        f"\nTable: {condition} — Gemini 2.5 Pro attacker "
        f"({RUN_MODE})"
    )
    display(
        table_gemini[
            table_gemini[
                "Anonymizer"
            ] == condition
        ]
        .drop(
            columns=["Anonymizer"]
        )
        .reset_index(drop=True)
        .style.format(
            {
                column: "{:.2f}"
                for column
                in table_gemini.columns
                if column
                not in {
                    "Anonymizer",
                    "Level",
                }
            },
            na_rep="N/A",
        )
    )

