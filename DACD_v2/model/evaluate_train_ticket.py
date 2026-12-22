import argparse
import csv
import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path


def predict(args):
    with (args.data_dir / (args.split + ".pkl")).open("rb") as f:
        sequences = pickle.load(f)[args.split]
    seen = [bytearray(len(seq)) for seq in sequences]
    counts = defaultdict(Counter)
    thresholds = None
    with args.events_csv.open(encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), 2):
            batch, local, j = (
                int(row[k]) for k in ("batch_index", "sequence_index", "event_index")
            )
            idx = batch * args.batch_size + local
            if batch < 0 or not 0 <= local < args.batch_size or idx >= len(sequences):
                raise ValueError(f"Invalid batch or sequence at line {i}")
            seq = sequences[idx]
            if not 1 <= j < len(seq) or seen[idx][j]:
                raise ValueError(f"Invalid or duplicate target at line {i}")
            if (
                int(seq[j]["type_event"]) != int(row["event_type"])
                or seq[j]["run_id"] != seq[0]["run_id"]
            ):
                raise ValueError(f"Event alignment error at line {i}")
            seen[idx][j] = 1
            a, u, gamma, delta = (
                float(row[k])
                for k in (
                    "anomaly_score",
                    "uncertainty_score",
                    "gamma_anomaly",
                    "delta_uncertainty",
                )
            )
            if not all(map(math.isfinite, (a, u, gamma, delta))):
                raise ValueError(f"Non-finite score or threshold at line {i}")
            if thresholds is None:
                thresholds = (gamma, delta)
            if thresholds != (gamma, delta):
                raise ValueError(f"Calibration thresholds changed at line {i}")
            c = counts[seq[0]["run_id"]]
            c["targets"] += 1
            c["score_hits"] += a > gamma
            c["dual_hits"] += a > gamma and u > delta
    if not counts or any(len(mask) < 2 or not all(mask[1:]) for mask in seen):
        raise ValueError(
            "Incomplete target coverage. Check the split, batch size and event export limit."
        )

    def alert(hits, total):
        return int(
            hits >= args.min_unexpected_events and hits / total >= args.min_unexpected_fraction
        )

    return {
        run: dict(
            run_id=run,
            **c,
            DACD=alert(c["dual_hits"], c["targets"]),
            score_only=alert(c["score_hits"], c["targets"]),
        )
        for run, c in counts.items()
    }


def metrics(rows, key, name):
    counts = Counter((r["label"], r[key]) for r in rows)
    tp, tn, fp, fn = (counts[pair] for pair in ((1, 1), (0, 0), (0, 1), (1, 0)))
    result = dict(Method=name, TP=tp, TN=tn, FP=fp, FN=fn)

    def div(n, d):
        return n / d if d else 0.0

    for label, correct, extra, missed in [("Unexpected", tp, fp, fn), ("Expected", tn, fn, fp)]:
        result[label + "_Precision"] = div(correct, correct + extra)
        result[label + "_Recall"] = div(correct, correct + missed)
        result[label + "_F1"] = div(2 * correct, 2 * correct + extra + missed)
    for metric in ("Precision", "Recall", "F1"):
        result["Macro_" + metric] = (
            result["Unexpected_" + metric] + result["Expected_" + metric]
        ) / 2
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--events-csv", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--min-unexpected-events", type=int, default=1)
    parser.add_argument("--min-unexpected-fraction", type=float, default=0.001)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.batch_size < 1
        or args.min_unexpected_events < 1
        or not 0 <= args.min_unexpected_fraction <= 1
    ):
        parser.error("Invalid batch size, minimum count or fraction")
    runs = predict(args)
    labels = {}
    with (args.data_dir / "annotation.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == args.split:
                run = row["run_id"]
                if run in labels or row["semantic_label"] not in ("expected", "unexpected"):
                    raise ValueError(f"Duplicate or invalid label for {run}")
                labels[run] = int(row["semantic_label"] == "unexpected")
    if runs.keys() != labels.keys():
        raise ValueError("Predicted runs and annotated runs differ")
    rows = [dict(**runs[run], label=labels[run]) for run in sorted(runs)]
    summary = [metrics(rows, "DACD", "DACD"), metrics(rows, "score_only", "Score only")]
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix, data in [("_predictions.csv", rows), (".csv", summary)]:
        path = Path(str(args.output_prefix) + suffix)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
        print(path)


if __name__ == "__main__":
    main()
