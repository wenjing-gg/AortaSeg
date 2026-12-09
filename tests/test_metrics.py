import csv

import numpy as np
import pytest

from aortaseg.evaluation import restore_volume
from aortaseg.metrics import case_metrics
from scripts.summarize import SEG, GEO, interval, paired_p, summarize


def test_nested_surfaces_and_missed_lumen():
    target = np.ones((5, 5, 6), np.uint8)
    target[:, :, 5] = 2
    pred = restore_volume(
        np.ones((1, 1, 1), np.uint8),
        dict(original_image_shape=target.shape, crop_bbox=[2, 2, 2, 2, 2, 2]),
    )
    row = case_metrics(pred, target, (1, 1, 1))
    assert row["assd_TL"] > 2
    assert row["dice_FL"] == 0 and row["FLVE"] == 100
    assert np.isnan(row["hd95_FL"]) and np.isnan(row["MFLPE"])


def test_geometry_and_spacing():
    g = np.ones((5, 5, 5), np.uint8)
    p = g.copy()
    g[2, 2, 1] = p[2, 2, 3] = 2
    row = case_metrics(p, g, (1, 1, 3))
    assert row["hd95_FL"] == row["assd_FL"] == 6
    assert row["MFLPE"] == 50
    assert all(row[key] == 0 for key in GEO if key != "MFLPE")


def test_exact_percentiles_and_pairing():
    mean, low, high = interval([0, 0, 0, 8], np.random.default_rng(0))
    assert (mean, low, high) == (2, 0, 6)
    assert paired_p([1, 2, 3, 4]) == pytest.approx(0.125)


def test_summary_matches_ids_and_reports_exclusions(tmp_path):
    inputs = []
    for model, ids in (("a", [1, 2, 3]), ("b", [2, 1])):
        path = tmp_path / f"{model}.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["case_id", *SEG, *GEO])
            writer.writeheader()
            for case in ids:
                writer.writerow(dict(case_id=case, **dict.fromkeys(SEG + GEO, case)))
        inputs.append(("test", model, path))
    summarize(inputs, tmp_path, "a")
    with (tmp_path / "comparisons.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12 and all(float(row["q"]) == 1 and row["n"] == "2" for row in rows)
    assert "missing case,b" in (tmp_path / "exclusions.csv").read_text()


def test_best_baseline_and_fixed_geometry_cases(tmp_path):
    inputs, geometry = [], []
    for cohort in ("a", "b", "c", "d"):
        for model, value in (("ref", 0.7), ("high", 0.8), ("low", 0.4)):
            for target, fields, cases in ((inputs, SEG, [1, 2]), (geometry, GEO, [2])):
                path = tmp_path / f"{cohort}-{model}-{fields[0]}.csv"
                with path.open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["case_id", *fields])
                    writer.writeheader()
                    for case in cases:
                        writer.writerow(dict(case_id=case, **dict.fromkeys(fields, value)))
                target.append((cohort, model, path))
    summarize(inputs, tmp_path, "ref", geometry_inputs=geometry)
    with (tmp_path / "comparisons.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 48
    for row in rows:
        distance = row["metric"].startswith(("hd95_", "assd_"))
        assert row["comparator"] == ("low" if distance else "high")
        assert row["n"] == "2"
    with (tmp_path / "estimates.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["metric"] in GEO:
                assert row["n"] == ("4" if row["cohort"] == "pooled" else "1")
    geometry[0][2].write_text("case_id," + ",".join(GEO) + "\n2,0,0,0,nan,0\n")
    with pytest.raises(ValueError, match="MFLPE"):
        summarize(inputs, tmp_path, "ref", geometry_inputs=geometry)
