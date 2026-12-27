#!/usr/bin/env python3
"""Check whether local artifacts needed for the main table are present."""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_BUNDLE_ROOT = REPO_ROOT / "artifacts/data"
EVAL_ROOT = REPO_ROOT / "artifacts/Overall_Performance"
MODEL_ROOT = REPO_ROOT / "artifacts/model_save/partialdiff"
APP_BMAO_ROOT = REPO_ROOT / "third_party/App-BMao-tlimited_main_table"


def _check_group(label: str, alternatives: list[Path]) -> bool:
    for candidate in alternatives:
        if candidate.exists():
            print(f"[OK]      {label}: {candidate}")
            return True
    print(f"[MISSING] {label}: expected one of {[str(p) for p in alternatives]}")
    return False


def main() -> int:
    print(f"REPO_ROOT={REPO_ROOT}")
    checks = [
        ("ogbg-molhiv train", [DATA_BUNDLE_ROOT / "train/ogbg-molhiv/benchmark_train_pairs.jsonl", EVAL_ROOT / "direct_data/json_data/ogbg-molhiv"]),
        ("ogbg-molpcba train", [DATA_BUNDLE_ROOT / "train/ogbg-molpcba/benchmark_train_pairs.jsonl", EVAL_ROOT / "direct_data/json_data/ogbg-molpcba"]),
        ("ogbg-code2 train", [DATA_BUNDLE_ROOT / "train/ogbg-code2-ast97-ref/benchmark_train_pairs.jsonl", EVAL_ROOT / "direct_data/json_data/ogbg-code2-ast97-ref"]),
        ("IMDB train", [DATA_BUNDLE_ROOT / "imdb_native/json_data/IMDB", EVAL_ROOT / "direct_data/json_data/IMDB"]),
        ("ogbg-molhiv test", [DATA_BUNDLE_ROOT / "test/ogbg-molhiv/benchmark_test_pairs.jsonl", EVAL_ROOT / "fixed_pairs/ogbg-molhiv/test"]),
        ("ogbg-molpcba test", [DATA_BUNDLE_ROOT / "test/ogbg-molpcba/benchmark_test_pairs.jsonl", EVAL_ROOT / "fixed_pairs/ogbg-molpcba/test"]),
        ("ogbg-code2 test", [DATA_BUNDLE_ROOT / "test/ogbg-code2-ast97-ref/benchmark_test_pairs.jsonl", EVAL_ROOT / "fixed_pairs/ogbg-code2-ast97-ref/test"]),
        ("IMDB test", [DATA_BUNDLE_ROOT / "test/IMDB/benchmark_test_pairs.jsonl", EVAL_ROOT / "fixed_pairs/IMDB/test"]),
        ("ogbg-molhiv test graphs", [DATA_BUNDLE_ROOT / "test/ogbg-molhiv/test/solver_graphs", EVAL_ROOT / "graph_sources/no_same_formula_test_graphs/ogbg-molhiv/graphs"]),
        ("ogbg-molpcba test graphs", [DATA_BUNDLE_ROOT / "test/ogbg-molpcba/test/solver_graphs", EVAL_ROOT / "graph_sources/no_same_formula_test_graphs/ogbg-molpcba/graphs"]),
        ("ogbg-code2 test graphs", [DATA_BUNDLE_ROOT / "test/ogbg-code2-ast97-ref/test/solver_graphs", EVAL_ROOT / "graph_sources/no_same_formula_test_graphs_ast97/ogbg-code2-ast97-ref/graphs"]),
        ("IMDB test graphs", [DATA_BUNDLE_ROOT / "test/IMDB/train/graphs", EVAL_ROOT / "fixed_pairs/IMDB/synthetic"]),
        ("ogbg-molhiv App-BMao k100", [EVAL_ROOT / "app_bmao_per_dataset_wall/k100/ogbg-molhiv/pairs.jsonl"]),
        ("ogbg-molpcba App-BMao k100", [EVAL_ROOT / "app_bmao_per_dataset_wall/k100/ogbg-molpcba/pairs.jsonl"]),
        ("ogbg-code2 App-BMao k100", [EVAL_ROOT / "app_bmao_per_dataset_wall/k100/ogbg-code2-ast97-ref/pairs.jsonl"]),
        ("IMDB App-BMao k100", [EVAL_ROOT / "app_bmao_per_dataset_wall/k100/IMDB/pairs.jsonl"]),
        ("ogbg-molhiv checkpoint", [MODEL_ROOT / "ogbg-molhiv/ogbg-molhiv_10_PartialDiff_ogbg-molhiv.pt"]),
        ("ogbg-molpcba checkpoint", [MODEL_ROOT / "ogbg-molpcba/ogbg-molpcba_10_PartialDiff_ogbg-molpcba.pt"]),
        ("ogbg-code2 checkpoint", [MODEL_ROOT / "code2_ast97/ogbg-code2-ast97-ref_21_PartialDiff_code2_ast97.pt"]),
        ("IMDB checkpoint", [MODEL_ROOT / "IMDB_fixed_pairs/IMDB_5_PartialDiff_IMDB_fixed_pairs.pt"]),
        ("App-BMao ged binary", [APP_BMAO_ROOT / "ged"]),
    ]
    missing = sum(0 if _check_group(label, alts) else 1 for label, alts in checks)
    if missing:
        print(f"\nMissing {missing} required items.")
        return 1
    print("\nAll required main-table artifacts are present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
