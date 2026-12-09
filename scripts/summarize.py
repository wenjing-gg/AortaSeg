import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import PermutationMethod, false_discovery_control, wilcoxon

SEG = [
    f"{metric}_{label}"
    for label in ("TL", "FL")
    for metric in ("dice", "iou", "sensitivity", "ppv", "hd95", "assd")
]
GEO = ["FLRE", "FLVE", "MFLDE", "MFLPE", "TAVE"]


def interval(values, rng):
    values = np.asarray(values, dtype=float)
    n = len(values)
    if not n:
        return np.nan, np.nan, np.nan
    if n <= 4:
        indices = np.array(list(product(range(n), repeat=n)))
    else:
        indices = rng.integers(n, size=(10000, n))
    limits = np.percentile(values[indices].mean(axis=1), [2.5, 97.5])
    return values.mean(), *limits


def paired_p(diff):
    diff = np.asarray(diff)
    diff = diff[diff != 0]
    if not diff.size:
        return 1.0
    method = PermutationMethod(n_resamples=np.inf) if len(diff) <= 12 else "approx"
    return wilcoxon(diff, alternative="two-sided", method=method).pvalue


def read_cases(path, metrics):
    cases = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            case = row["case_id"]
            if case in cases:
                raise ValueError(f"Duplicate case {case} in {path}")
            cases[case] = {k: float(row[k]) for k in metrics}
    if not cases:
        raise ValueError(f"No cases in {path}")
    return cases


def write(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_groups(inputs, metrics):
    cohorts = defaultdict(dict)
    for cohort, model, path in inputs:
        if model in cohorts[cohort] or cohort == "pooled":
            raise ValueError(f"Duplicate model or reserved cohort name: {cohort}/{model}")
        cohorts[cohort][model] = read_cases(path, metrics)
    return cohorts


def summarize(inputs, output, reference=None, seed=42, geometry_inputs=None):
    rng = np.random.default_rng(seed)
    cohorts = read_groups(inputs, SEG if geometry_inputs else SEG + GEO)
    geometry = read_groups(geometry_inputs, GEO) if geometry_inputs else cohorts
    models = sorted(next(iter(cohorts.values())))
    if cohorts.keys() != geometry.keys() or any(
        sorted(group) != models for groups in (cohorts, geometry) for group in groups.values()
    ):
        raise ValueError("Cohort or model mismatch")
    if reference is not None and (reference not in models or len(models) < 2):
        raise ValueError(f"Invalid reference or missing comparator: {reference}")
    estimates, comparisons, exclusions = [], [], []
    pooled = defaultdict(list)

    def report(cohort, metric, values):
        for name, data in zip(models, values.T):
            mean, low, high = interval(data, rng)
            estimates.append(
                dict(
                    cohort=cohort,
                    model=name,
                    metric=metric,
                    n=len(data),
                    mean=mean,
                    low=low,
                    high=high,
                )
            )

    for cohort in sorted(cohorts):
        seg = cohorts[cohort]
        geo = geometry[cohort]
        ids = set().union(*seg.values())
        if not set().union(*geo.values()).issubset(ids):
            raise ValueError(f"Unknown geometry cases in {cohort}")
        for group, metrics, scope in ((seg, SEG, "segmentation"), (geo, GEO, "geometry")):
            complete = []
            for case in sorted(ids):
                missing = [name for name in models if case not in group[name]]
                if missing:
                    exclusions.append(dict(
                        cohort=cohort, case_id=case, metric=scope,
                        reason="missing case", models=",".join(missing),
                    ))
                else:
                    complete.append(case)
            if not complete:
                raise ValueError(f"No shared {scope} cases in {cohort}")
            for metric in metrics:
                values = np.array([
                    [group[name][case][metric] for name in models] for case in complete
                ])
                finite = np.isfinite(values)
                for case, valid in zip(complete, finite):
                    if valid.all():
                        continue
                    names = ",".join(np.array(models)[~valid])
                    if scope == "geometry":
                        raise ValueError(f"Undefined {cohort}/{case}/{metric}: {names}")
                    exclusions.append(dict(
                        cohort=cohort, case_id=case, metric=metric,
                        reason="undefined", models=names,
                    ))
                values = values[finite.all(axis=1)]
                if not len(values):
                    raise ValueError(f"No paired values for {cohort}/{metric}")
                report(cohort, metric, values)
                if scope == "geometry":
                    pooled[metric].append(values)
                elif reference is not None:
                    means = values.mean(axis=0)
                    candidates = [i for i, name in enumerate(models) if name != reference]
                    select = min if metric.startswith(("hd95_", "assd_")) else max
                    best = select(candidates, key=means.__getitem__)
                    diff = values[:, models.index(reference)] - values[:, best]
                    comparisons.append(dict(
                        cohort=cohort, reference=reference, comparator=models[best],
                        metric=metric, n=len(diff), difference=diff.mean(), p=paired_p(diff),
                    ))
    for metric, groups in pooled.items():
        report("pooled", metric, np.concatenate(groups))
    if comparisons:
        for row, q in zip(comparisons, false_discovery_control([r["p"] for r in comparisons])):
            row["q"] = q
    output.mkdir(parents=True, exist_ok=True)
    write(output / "estimates.csv", list(estimates[0]), estimates)
    write(
        output / "exclusions.csv", ["cohort", "case_id", "metric", "reason", "models"], exclusions
    )
    write(
        output / "comparisons.csv",
        ["cohort", "reference", "comparator", "metric", "n", "difference", "p", "q"],
        comparisons,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", nargs=3, action="append", required=True, metavar=("COHORT", "MODEL", "CSV")
    )
    parser.add_argument(
        "--geometry_input", nargs=3, action="append", metavar=("COHORT", "MODEL", "CSV")
    )
    parser.add_argument("--reference", default="AortaSeg")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summarize(args.input, args.output_dir, args.reference, args.seed, args.geometry_input)
