"""Build and verify a portable index from the recorded training curves."""

import argparse
import csv
import hashlib
import io
from pathlib import Path

import h5py
import numpy as np

from plot_training_results import METHODS, load_curve


ROOT = Path(__file__).resolve().parents[2]
TABLE_II_TARGETS = (
    ("Cifar10", "resnet", 0.60),
    ("Cifar100", "resnet", 0.35),
    ("Cifar10", "VGG11", 0.70),
    ("Cifar100", "VGG11", 0.40),
    ("Shakespeare", "lstm", 0.50),
    ("Shakespeare", "Transformer", 0.50),
)


def table_ii_rows(data):
    distribution = "d=0.2"
    methods = [method for method in METHODS if method != "FedCEO"]
    for dataset, model, target in TABLE_II_TARGETS:
        for method in methods:
            path = data / "main_table" / dataset / model / distribution / method / "curves.h5"
            rounds, percent = load_curve(path, "accuracy")
            with h5py.File(path) as handle:
                selected, privacy, energy = np.asarray([
                    handle["round_selected_count"][:], handle["round_privacy_cost"][:],
                    handle["round_energy_cost"][:],
                ], dtype=float)
                if handle.attrs.get("cost_timing") != "post_aggregation":
                    raise ValueError(f"Expected post-aggregation costs: {path}")
                archive_target = float(handle.attrs["target_accuracy"])
            for values in (selected, privacy, energy):
                if values.shape != rounds.shape or not np.isfinite(values).all() or (values < 0).any():
                    raise ValueError(f"Invalid round cost inputs: {path}")
            model_cost = selected * np.maximum(0.0, target - percent / 100)
            total = float((model_cost + privacy + energy).sum())
            yield dict(dataset=dataset, model=model, distribution=distribution, algorithm=method,
                       rounds=len(rounds), archive_target_accuracy=archive_target, target_accuracy=target,
                       model_cost=float(model_cost.sum()), privacy_cost=float(privacy.sum()),
                       energy_cost=float(energy.sum()), total_cost=total, table_ii_value=f"{total / 1000:.2f}")


def training_rows(data):
    for path in sorted((data / "main_table").glob("*/*/*/*/curves.h5"), key=lambda path: path.as_posix()):
        dataset, model, distribution, method, _ = path.relative_to(data / "main_table").parts
        rounds, percent = load_curve(path, "accuracy")
        accuracy = percent / 100
        with h5py.File(path) as handle:
            arrays = {name: np.asarray(handle[name], dtype=float) for name in (
                "rs_test_loss", "round_model_cost", "round_privacy_cost",
                "round_energy_cost", "round_total_cost")}
            if any(values.shape != accuracy.shape or not np.isfinite(values).all()
                   for values in arrays.values()):
                raise ValueError(f"Incomplete or nonfinite training data: {path}")
            if not np.allclose(arrays["round_total_cost"], arrays["round_model_cost"]
                               + arrays["round_privacy_cost"] + arrays["round_energy_cost"]):
                raise ValueError(f"Cost component sum mismatch: {path}")
            target = float(handle.attrs["target_accuracy"])
            reached = np.flatnonzero(accuracy >= target)
            row = dict(dataset=dataset, model=model, distribution=distribution, algorithm=method,
                       seed=int(handle.attrs["seed"]), rounds=len(rounds),
                       learning_rate=float(handle.attrs["local_learning_rate"]),
                       final_accuracy=float(accuracy[-1]), best_accuracy=float(accuracy.max()),
                       best_round=int(rounds[accuracy.argmax()]), target_accuracy=target,
                       convergence_round=int(rounds[reached[0]]) if len(reached) else -1,
                       final_test_loss=float(arrays["rs_test_loss"][-1]))
        row.update({name + "_cost": float(arrays["round_" + name + "_cost"].sum())
                    for name in ("model", "privacy", "energy", "total")})
        for column, source in (("curves_h5", path), ("training_log", path.with_name("training.log"))):
            if not source.is_file():
                raise FileNotFoundError(source)
            row[column] = source.relative_to(ROOT).as_posix() if source.is_relative_to(ROOT) else source.as_posix()
            row[column + "_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "results/training")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--table-ii", action="store_true", help="Recompute the manuscript's 800-round costs")
    parser.add_argument("--check", action="store_true", help="Verify the saved CSV without rewriting it")
    args = parser.parse_args()
    data = args.data_dir.resolve()
    output = args.output or data / ("table_ii_costs.csv" if args.table_ii else "summary.csv")
    rows = list(table_ii_rows(data) if args.table_ii else training_rows(data))
    if not rows:
        parser.error(f"No training curves found in {data / 'main_table'}")
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if args.check:
        if not output.is_file() or output.read_text(encoding="utf-8") != text.getvalue():
            raise ValueError(f"Saved CSV is missing or stale; rerun this script without --check: {output}")
        print(f"PASS: {len(rows)} records match {output}")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text.getvalue(), encoding="utf-8", newline="\n")
        print(f"Saved {len(rows)} records: {output}")


if __name__ == "__main__":
    main()
