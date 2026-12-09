"""Aggregate only complete five-fold/fixed-seed benchmark runs."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from smell.evaluate import aggregate_fold_metrics

REQUIRED_SEEDS = (0, 1)
REQUIRED_FOLDS = (0, 1, 2, 3, 4)


def _expected_runs(seed: int | None) -> set[tuple[int, int]]:
    seeds = (seed,) if seed is not None else REQUIRED_SEEDS
    return {(fold, value) for value in seeds for fold in REQUIRED_FOLDS}


def _format_metric(value: dict) -> str:
    if value["mean"] is None:
        return "Not run"
    return f"{value['mean']:.5f} ± {value['std']:.5f}"


def _write_aggregate(destination: Path, stem: str, result: dict, aggregation: dict | None) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    (destination / f"{stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if aggregation is None:
        lines = [f"# {stem}", "", "**Status: Not run**", "",
                 result.get("reason", "Required folds and seeds are incomplete."), "",
                 f"Completed runs: {result.get('completed_run_count', 0)} / {result.get('required_run_count', 0)}", "",
                 "Missing runs: " + ", ".join(result.get("missing_runs", []))]
    else:
        lines = [f"# {stem}", "", "**Status: completed**", "",
                 "Means and sample standard deviations are computed only after all required folds/seeds have completed.", "",
                 "| Metric | Mean ± SD | Valid folds |", "|---|---:|---:|"]
        for name, metric in aggregation["metrics"].items():
            lines.append(f"| {name} | {_format_metric(metric)} | {metric['n_valid_folds']} |")
        lines.extend(["", "## Support buckets", "", "| Bucket | AUROC mean ± SD | AUPRC mean ± SD | Valid labels per fold |",
                      "|---|---:|---:|---|"])
        for bucket, values in aggregation["bucket_metrics"].items():
            lines.append(f"| {bucket} | {_format_metric(values['auroc'])} | {_format_metric(values['auprc'])} | {values['valid_label_counts_by_fold']} |")
        lines.extend(["", "## Per-label metrics", "", "See the companion per-label JSON for fold values and valid-fold counts."])
        (destination / f"{stem}_per_label.json").write_text(
            json.dumps(aggregation["per_label"], indent=2), encoding="utf-8"
        )
    (destination / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _complete_or_not(
    runs: dict[tuple[int, int], dict], expected: set[tuple[int, int]], name: str,
) -> tuple[dict | None, dict]:
    missing = sorted(expected - set(runs))
    extras = sorted(set(runs) - expected)
    if missing or extras:
        result = {
            "status": "Not run",
            "reason": "Benchmark publication is withheld until every required fold and seed is present exactly once.",
            "completed_run_count": len(set(runs) & expected),
            "required_run_count": len(expected),
            "missing_runs": [f"fold={fold},seed={seed}" for fold, seed in missing],
            "unexpected_runs": [f"fold={fold},seed={seed}" for fold, seed in extras],
        }
        return None, result
    ordered_keys = sorted(expected, key=lambda item: (item[1], item[0]))
    metrics = [runs[key] for key in ordered_keys]
    manifest_hashes = {item.get("dataset_manifest_sha256") for item in metrics}
    if None in manifest_hashes or len(manifest_hashes) != 1:
        result = {
            "status": "Not run",
            "reason": "Fold reports do not share one recorded dataset manifest SHA-256; refusing to aggregate mixed or unidentified datasets.",
            "completed_run_count": len(expected), "required_run_count": len(expected),
            "missing_runs": [], "dataset_manifest_hashes": sorted(str(value) for value in manifest_hashes),
        }
        return None, result
    source_hashes = {item.get("source_csv_sha256") for item in metrics}
    if None in source_hashes or len(source_hashes) != 1:
        result = {
            "status": "Not run",
            "reason": "Fold reports have inconsistent or missing source CSV SHA-256 values.",
            "completed_run_count": len(expected), "required_run_count": len(expected),
            "missing_runs": [], "source_csv_hashes": sorted(str(value) for value in source_hashes),
        }
        return None, result
    ids = [f"fold={fold},seed={seed}" for fold, seed in ordered_keys]
    aggregation = aggregate_fold_metrics(metrics, ids)
    result = {"status": "completed", "run_identity": name, "aggregation": aggregation}
    return aggregation, result


def generate_reports(report_dir: Path, split: str, seed: int | None = None) -> dict:
    """Aggregate MPNN and classical baseline folds, withholding claims on incomplete CV."""
    expected = _expected_runs(seed)
    run_pattern = re.compile(rf"^{re.escape(split)}_f(\d+)_s(\d+)\.json$")
    mpnn_runs: dict[tuple[int, int], dict] = {}
    for path in sorted(report_dir.glob(f"{split}_f*_s*.json")):
        match = run_pattern.match(path.name)
        if not match:
            continue
        key = (int(match.group(1)), int(match.group(2)))
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "macro" in payload and "per_label" in payload:
            if key in mpnn_runs:
                raise ValueError(f"Duplicate MPNN report for fold={key[0]}, seed={key[1]}.")
            mpnn_runs[key] = payload

    output_seed = str(seed) if seed is not None else "all-seeds"
    destination = report_dir / "aggregated"
    aggregation, result = _complete_or_not(mpnn_runs, expected, f"single_mpnn_{split}_{output_seed}")
    result.update({"split": split, "seed": seed, "model": "single_mpnn"})
    _write_aggregate(destination, f"{split}_{output_seed}_aggregate", result, aggregation)
    if aggregation is not None:
        bucket_result = {
            "status": "completed", "split": split, "seed": seed,
            "support_bucket_definition": {"head": ">200", "mid": "50-200 inclusive", "tail": "20-49"},
            "buckets": aggregation["bucket_metrics"],
        }
    else:
        bucket_result = {"status": "Not run", "split": split, "seed": seed,
                         "buckets": {name: {"auroc": "Not run", "auprc": "Not run"}
                                     for name in ("head", "mid", "tail")}}
    (destination / f"{split}_{output_seed}_bucketed.json").write_text(
        json.dumps(bucket_result, indent=2), encoding="utf-8"
    )

    baseline_models = ("prior", "morgan_lr", "morgan_lightgbm")
    baseline_results = {}
    baseline_root = report_dir / "baselines" if list((report_dir / "baselines").glob(f"*_{split}_f*_s*.json")) else report_dir
    for model_name in baseline_models:
        runs: dict[tuple[int, int], dict] = {}
        if baseline_root.exists():
            for path in sorted(baseline_root.glob(f"{model_name}_{split}_f*_s*.json")):
                match = re.match(rf"^{re.escape(model_name)}_{re.escape(split)}_f(\d+)_s(\d+)\.json$", path.name)
                if not match:
                    continue
                key = (int(match.group(1)), int(match.group(2)))
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if "metrics" in payload and "macro" in payload["metrics"]:
                    if key in runs:
                        raise ValueError(f"Duplicate {model_name} report for {key}.")
                    metric_payload = dict(payload["metrics"])
                    metric_payload["dataset_manifest_sha256"] = payload.get("dataset_manifest_sha256")
                    metric_payload["source_csv_sha256"] = payload.get("source_csv_sha256")
                    runs[key] = metric_payload
        base_aggregation, base_result = _complete_or_not(
            runs, expected, f"{model_name}_{split}_{output_seed}"
        )
        base_result.update({"split": split, "seed": seed, "model": model_name})
        _write_aggregate(destination, f"{model_name}_{split}_{output_seed}_aggregate", base_result, base_aggregation)
        baseline_results[model_name] = base_result

    combined = {
        "status": "completed" if result["status"] == "completed" and all(
            item["status"] == "completed" for item in baseline_results.values()
        ) else "Not run",
        "split": split, "seed": seed,
        "mpnn": result,
        "baselines": baseline_results,
        "publication_rule": "Do not update public benchmark values until every required run for each model is completed.",
    }
    (destination / f"{split}_{output_seed}_benchmark_status.json").write_text(
        json.dumps(combined, indent=2), encoding="utf-8"
    )
    return combined


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", type=Path, default=Path("artifacts/reports"))
    parser.add_argument("--split", choices=["random", "scaffold"], required=True)
    parser.add_argument("--seed", type=int, help="Omit to require both configured seeds.")
    args = parser.parse_args()
    print(json.dumps(generate_reports(args.reports, args.split, args.seed), indent=2))


if __name__ == "__main__":
    main()
