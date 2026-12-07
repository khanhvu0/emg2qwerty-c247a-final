"""Read back the exported workbook and reconcile cells and native chart caches."""

import argparse
from math import ceil, isclose
from pathlib import Path
from zipfile import ZipFile

from openpyxl import load_workbook
from PIL import Image

from build_charts import ROOT, RATES, load


def equal(actual, expected):
    if isinstance(expected, (float, int)):
        assert isinstance(actual, (float, int)) and isclose(actual, expected, rel_tol=1e-13), (
            actual, expected)
    else:
        assert actual == expected, (actual, expected)


def check_ref(ref, address, values, cache_kind="numCache"):
    assert ref.f == address, ref.f
    cache = getattr(ref, cache_kind)
    assert cache.ptCount == len(values)
    assert [point.idx for point in cache.pt] == [
        index for index, value in enumerate(values) if value is not None]
    for point in cache.pt:
        equal(point.v, values[point.idx])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results/part_e")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    results, epochs = load(args.results_dir)
    path = args.output_dir / "ECE247A_Part_E_Final_Results.xlsx"
    with ZipFile(path) as package:
        assert package.testzip() is None
    cached = load_workbook(path, data_only=True)
    formulas = load_workbook(path)
    assert len(cached.worksheets) == 6
    assert not any(cell.data_type == "e" for sheet in cached for row in sheet.rows for cell in row)
    assert formulas["Epoch Data"].freeze_panes == "A7"
    baseline_test = results[0]["test"]
    for index, point in enumerate(results, 8):
        rate = point["rate"]
        for column, value in {
            "B": rate, "C": 2000 / rate, "D": 1 - rate / 2000, "E": point["val"],
            "F": point["val"] - results[0]["val"], "G": point["test"], "H": point["best"],
            "I": point["checkpoint"], "J": point["test_origin"],
        }.items():
            equal(cached["Results"][f"{column}{index}"].value, value)
        equal(cached["Runtime and Parameters"][f"C{index}"].value, point["runtime"])
        equal(cached["Runtime and Parameters"][f"E{index}"].value, point["exact"])
        equal(cached["Runtime and Parameters"][f"H{index}"].value, point["fir_taps"])
        equal(cached["Runtime and Parameters"][f"I{index}"].value, point["fir_stopband_gain_db"])
        equal(formulas["Results"][f"K{index}"].value,
              f'=IF(OR(G{index}="",$G$8=""),"",G{index}-$G$8)')
        delta = cached["Results"][f"K{index}"].value
        if point["test"] is None or baseline_test is None:
            assert delta in (None, "")
        else:
            equal(delta, point["test"] - baseline_test)
    raw = cached["Epoch Data"]
    expected_rows = [(rate, *record) for rate in RATES[1:] for record in epochs[rate]]
    assert raw.max_row == 126
    for actual, expected in zip(raw.iter_rows(min_row=7, max_row=126, min_col=2,
                                              max_col=7, values_only=True), expected_rows):
        for value, truth in zip(actual, expected):
            equal(value, truth)
    [validator] = formulas["Results"].data_validations.dataValidation
    assert str(validator.sqref) == "G9:G11" and validator.type == "decimal"
    assert validator.showErrorMessage and validator.allowBlank and validator.formula1 == "0"
    [scatter] = formulas["Accuracy"]._charts
    assert scatter.scatterStyle == "marker" and scatter.display_blanks == "gap"
    assert len(scatter.series) == 4
    for series, (key, start, stop, col) in zip(scatter.series, (
        ("val", 0, 1, "E"), ("val", 1, 4, "E"), ("test", 0, 1, "G"), ("test", 1, 4, "G"),
    )):
        assert series.marker.symbol == ("circle" if key == "val" else "diamond")
        selected = results[start:stop]
        check_ref(series.xVal.numRef, f"'Results'!$D${8+start}:$D${7+stop}",
                  [1 - point["rate"] / 2000 for point in selected])
        check_ref(series.yVal.numRef, f"'Results'!${col}${8+start}:${col}${7+stop}",
                  [point[key] for point in selected])
    assert len(formulas["Learning Curves"]._charts) == 2
    for chart, offset, start in zip(formulas["Learning Curves"]._charts, (0, 9), (49, 58)):
        assert len(chart.series) == 3 and chart.y_axis.scaling.min == 0
        step = 10 if offset else 100
        maximum = max(row[3] for rows in epochs.values() for row in rows[offset:])
        equal(chart.y_axis.scaling.max, ceil(maximum / step) * step)
        for series, rate, column in zip(chart.series, RATES[1:], "CDE"):
            selected = epochs[rate][offset:]
            assert chart.y_axis.scaling.max >= max(row[3] for row in selected)
            check_ref(series.cat.strRef, f"'Learning Curves'!$B${start}:$B$88",
                      [str(row[0]) for row in selected], "strCache")
            check_ref(series.val.numRef, f"'Learning Curves'!${column}${start}:${column}$88",
                      [row[3] for row in selected])
    for name in ("accuracy_vs_sample_reduction", *(
        f"validation_learning_curves_{kind}" for kind in ("full", "zoomed", "combined")
    )):
        with Image.open(args.output_dir / f"{name}.png") as image:
            assert image.width == 2475 and abs(image.info["dpi"][0] - 450) < 0.1
            image.verify()
        assert (args.output_dir / f"{name}.pdf").read_bytes().startswith(b"%PDF-")
    print("Verified 120 rows, summary formula values, three editable charts and their data caches,")
    print("blank test handling, Excel validation, and four PNG/PDF pairs.")


if __name__ == "__main__":
    main()
