"""
Merge per-case evaluation fragments into the combined per-condition file.

The per-case wrappers (scripts_realistic/anonymise/case_N.sh + attack/case_N.sh)
write a 100-row evaluation file into a per-case subfolder, e.g.

    results/<condition>/case1/<anonymizer>_evaluation_rows_<run_tag>.jsonl   (100 rows)
    results/<condition>/case2/<anonymizer>_evaluation_rows_<run_tag>.jsonl   (100 rows)
    results/<condition>/case3/<anonymizer>_evaluation_rows_<run_tag>.jsonl   (100 rows)

final_metrics.py, however, reads ONE combined 300-row file in the condition's
base folder:

"""

from pathlib import Path
import sys


def find_results_root():
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        candidate = parent / "results"
        if candidate.is_dir() and parent.name == "rat-bench-main":
            return candidate
    for parent in here.parents:
        candidate = parent / "results"
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("Could not locate a results/ directory.")


def read_lines(path):
    with path.open("r", encoding="utf-8") as handle:
        return [line for line in handle if line.strip()]


def main():
    results_root = find_results_root()
    case_names = ("case1", "case2", "case3")

    merged = 0
    skipped = 0

    for condition_dir in sorted(p for p in results_root.iterdir() if p.is_dir()):
        if condition_dir.name == "bootstrap_outputs":
            continue

        case_dirs = [condition_dir / name for name in case_names]
        if not all(d.is_dir() for d in case_dirs):
            continue 

        eval_names = sorted(p.name for p in case_dirs[0].glob("*_evaluation_rows_*.jsonl"))
        if not eval_names:
            continue

        for name in eval_names:
            fragments = [d / name for d in case_dirs]
            if not all(f.exists() for f in fragments):
                print(f"[skip] {condition_dir.name}/{name}: fragments missing "
                      f"({', '.join(d.name for d, f in zip(case_dirs, fragments) if not f.exists())})")
                skipped += 1
                continue

            lines = []
            per_case_counts = []
            for frag in fragments:
                frag_lines = read_lines(frag)
                per_case_counts.append(len(frag_lines))
                lines.extend(frag_lines)

            combined_path = condition_dir / name
            text = "".join(
                line if line.endswith("\n") else line + "\n" for line in lines
            )
            combined_path.write_text(text, encoding="utf-8")

            total = len(lines)
            flag = "" if total == 300 and per_case_counts == [100, 100, 100] else "  <-- WARNING: expected 100/100/100 = 300"
            print(f"[merge] {condition_dir.name}/{name}: "
                  f"{per_case_counts[0]}+{per_case_counts[1]}+{per_case_counts[2]} = {total} rows{flag}")
            merged += 1

    print(f"\nMerge complete: {merged} combined file(s) written, {skipped} skipped.")
    if merged == 0:
        print("Nothing to merge (no complete case1/case2/case3 fragment sets found). "
              "If you ran the full CASE-unset pipeline, the combined files already exist.")


if __name__ == "__main__":
    sys.exit(main())
