"""Build Part E tables and figures from the archived CSVs."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

RATES = (2000, 1000, 500, 250)
COLORS = {1000: "#1768a0", 500: "#a84d10", 250: "#18755a"}
STYLES = ("-", "--", "-.")
ROOT = Path(__file__).resolve().parents[2]


def read_csv(evidence, name):
    with (evidence / name).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def by_rate(rows):
    indexed = {}
    for row in rows:
        rate = int(field(row, "sampling_rate_hz", "rate_hz", "rate"))
        if rate not in RATES or rate in indexed:
            raise ValueError(f"Unknown or duplicate rate: {rate}")
        indexed[rate] = row
    return indexed


def field(row, *names):
    for name in names:
        value = (row.get(name) or "").strip()
        if value:
            return value
    return ""


def number(value):
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"Invalid measurement: {value!r}")
    return result


def load(evidence):
    summary = by_rate(read_csv(evidence, "original_part_e_results.csv"))
    historical = {row["split"]: row for row in read_csv(evidence, "historical_part_b_final.csv")
                  if row["run"] == "batchnorm"}
    baseline = summary[2000]
    for split, key in (("val", "best_val_cer_pct"), ("test", "historical_test_cer_pct")):
        if (number(historical[split]["CER"]) != number(baseline[key])
                or Path(historical[split]["best_checkpoint"]).name != baseline["best_checkpoint"]):
            raise ValueError(f"Historical Part B {split} result differs from the archive summary")
    tests = by_rate(read_csv(evidence, "final_test_results.csv"))
    parameters = by_rate(read_csv(evidence, "parameter_counts.csv"))
    filters = by_rate(read_csv(evidence, "fir_verification.csv"))
    results, epochs = [], {}
    for rate in RATES:
        source = summary[rate]
        val = number(source["best_val_cer_pct"])
        best = int(source["best_epoch"])
        checkpoint = source["best_checkpoint"]
        match = re.search(r"epoch=(\d+)-step=(\d+)\.ckpt$", checkpoint)
        if int(match[1]) + 1 != best or int(match[2]) != 120 * best:
            raise ValueError(f"Unexpected checkpoint identity: {checkpoint}")
        runtime = None
        historical_test = source["historical_test_cer_pct"]
        if rate != 2000:
            tag = f"hz{rate}"
            rows = read_csv(evidence, f"epoch_metrics_{tag}.csv")
            series = [[int(row["epoch"]), *(number(row[key]) for key in
                        ("train_loss", "val_loss", "val_cer_pct", "epoch_seconds"))]
                      for row in rows]
            if [row[0] for row in series] != list(range(1, 41)):
                raise ValueError(f"Missing, duplicate or unordered epochs: {tag}")
            selected = min(series, key=lambda row: row[3])
            archived = [source[key] for key in
                        ("train_loss_at_best_epoch", "val_loss_at_best_epoch",
                         "best_val_cer_pct", "final_train_loss", "final_val_loss",
                         "final_val_cer_pct")]
            if selected[0] != best or selected[1:4] + series[-1][1:4] != list(map(float, archived)):
                raise ValueError(f"Summary and epoch data disagree: {tag}")
            runtime = int(source["runtime_seconds"])
            epochs[rate] = series
        test_row = tests[rate]
        if number(test_row["validation_cer_pct"]) != val:
            raise ValueError(f"Validation CER mismatch at {rate} Hz")
        if test_row["checkpoint"] != checkpoint:
            raise ValueError(f"Test checkpoint mismatch at {rate} Hz")
        test = number(test_row["test_cer_pct"])
        if historical_test and test != number(historical_test):
            raise ValueError("Historical test CSV differs from the reconciled Part B result")
        test_origin = "Historical Part B CSV" if historical_test else "final_test_results.csv"
        param_row = parameters[rate]
        exact = int(param_row["trainable_parameters"])
        if exact <= 0:
            raise ValueError(f"Invalid parameter count at {rate} Hz")
        logged_size = param_row["logged_estimated_size_mb"]
        if logged_size and abs(exact * 4 / 1_000_000 - number(logged_size)) > 0.0005:
            raise ValueError(f"Parameter count does not match the logged 32-bit size at {rate} Hz")
        approx = number(param_row["approx_trainable_m"])
        fir = filters.get(rate)
        taps = int(fir["fir_coefficients"]) if fir else None
        stopband_gain = float(fir["worst_stopband_gain_db"]) if fir else None
        if fir and (rate == 2000 or taps < 1 or not math.isfinite(stopband_gain) or stopband_gain >= 0):
            raise ValueError(f"Invalid FIR verification at {rate} Hz")
        results.append(dict(rate=rate, val=val, best=best, checkpoint=checkpoint,
                            runtime=runtime, test=test, test_origin=test_origin,
                            fir_taps=taps, fir_stopband_gain_db=stopband_gain,
                            exact=exact, approx=approx,
                            parameter_origin=param_row["status"]))
    return results, epochs


def export_figures(out, results, epochs, full_max, zoom_max):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    def save(fig, name):
        for suffix in ("png", "pdf"):
            fig.savefig(out / f"{name}.{suffix}", dpi=450, facecolor="white")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.15), layout="constrained")
    for point in results:
        rate = point["rate"]
        x = 100 * (1 - rate / 2000)
        color = COLORS.get(rate, "#303942")
        fill = "white" if rate == 2000 else color
        ax.scatter(x, point["val"], color=fill, edgecolor=color, zorder=3, s=34,
                   label="Historical validation" if rate == 2000 else
                   ("Part E validation" if rate == 1000 else None))
        test_below = point["test"] is not None and point["test"] < point["val"]
        val_offset = (0, 8) if test_below else ((5, -12) if rate == 2000 else (0, -13))
        ax.annotate(f'{point["val"]:.2f}%', (x, point["val"]),
                    xytext=val_offset, textcoords="offset points", ha="center", color=color)
        if point["test"] is not None:
            ax.scatter(x, point["test"], marker="D", color=fill, edgecolor=color, s=31,
                       zorder=3, label="Historical test" if rate == 2000 else None)
            ax.annotate(f'{point["test"]:.2f}%', (x, point["test"]),
                        xytext=(0, -13 if test_below else 8), textcoords="offset points", ha="center", color=color)
    if any(point["test"] is not None for point in results[1:]):
        ax.scatter([], [], marker="D", color="#303942", label="Part E test", s=31)
    x_ticks = [100 * (1 - rate / 2000) for rate in RATES]
    ax.set_xticks(x_ticks, [f"{x:g}%\n{rate:,} Hz" for x, rate in zip(x_ticks, RATES)])
    ax.set(xlim=(-8, 100), xlabel="Raw samples removed relative to 2,000 Hz",
           ylabel="Character error rate (%)")
    values = [p[k] for p in results for k in ("val", "test") if p[k] is not None]
    span = max(12, max(values) - min(values))
    ax.set_ylim(max(0, min(values) - 0.23 * span), max(values) + 0.27 * span)
    ax.grid(axis="y", color="#e3e8ed")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    save(fig, "accuracy_vs_sample_reduction")

    def curve(ax, zoom):
        start, maximum = (10, zoom_max) if zoom else (1, full_max)
        for rate, style in zip(RATES[1:], STYLES):
            rows = epochs[rate][start - 1:]
            ax.plot([r[0] for r in rows], [r[3] for r in rows], style,
                    color=COLORS[rate], linewidth=1.45, label=f"{rate:,} Hz")
            point = next(p for p in results if p["rate"] == rate)
            ax.scatter(point["best"], point["val"], color=COLORS[rate], s=14, zorder=3)
        ax.set(xlim=(start, 41), ylim=(0, maximum), xlabel="Epoch",
               ylabel="Validation CER (%)")
        ax.set_xticks(([1] if not zoom else []) + [10, 20, 30, 40])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.grid(axis="y", color="#e3e8ed")

    for zoom, name in ((False, "full"), (True, "zoomed")):
        fig, ax = plt.subplots(figsize=(5.5, 3.05), layout="constrained")
        curve(ax, zoom)
        ax.legend(frameon=False)
        save(fig, f"validation_learning_curves_{name}")
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.65), layout="constrained")
    for ax, zoom, title in zip(axes, (False, True), ("(a) Epochs 1–40", "(b) Epochs 10–40")):
        curve(ax, zoom)
        ax.set_title(title, loc="left", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7)
    save(fig, "validation_learning_curves_combined")


def export_table(out, results):
    baseline = results[0]
    rows = []
    for result in results:
        rows.append({
            "rate_hz": result["rate"],
            "source": "Historical Part B" if result["rate"] == 2000 else "Part E",
            "validation_cer_pct": f'{result["val"]:.2f}',
            "test_cer_pct": f'{result["test"]:.2f}',
            "test_delta_vs_reference_pp": f'{result["test"] - baseline["test"]:.2f}',
            "samples_removed_pct": 100 * (1 - result["rate"] / baseline["rate"]),
            "trainable_parameters": result["exact"],
            "parameters_reduced_pct": f'{100 * (1 - result["exact"] / baseline["exact"]):.2f}',
            "training_runtime_seconds": result["runtime"],
            "best_epoch_one_based": result["best"],
            "checkpoint": result["checkpoint"],
        })
    with (out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results/part_e")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workbook-deps", type=Path,
                        help="Optional workspace runtime with node/bin/node and node/node_modules")
    parser.add_argument("--previews", type=Path, help="Optional output for workbook previews")
    args = parser.parse_args()
    if args.output_dir.resolve().is_relative_to(args.results_dir.resolve()):
        parser.error("Choose an output directory outside the archived results")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results, epochs = load(args.results_dir)
    export_table(args.output_dir, results)
    full_max = math.ceil(max(row[3] for rows in epochs.values() for row in rows) / 100) * 100
    zoom_max = math.ceil(max(row[3] for rows in epochs.values() for row in rows[9:]) / 10) * 10
    export_figures(args.output_dir, results, epochs, full_max, zoom_max)
    for point in results[1:]:
        rate = point["rate"]
        print(f"{rate} Hz: 40 epochs, epoch 20 CER {epochs[rate][19][3]}, "
              f'best {point["val"]} at epoch {point["best"]}, runtime {point["runtime"]} s')
    print(f"Full CER maximum {full_max}%; zoom maximum {zoom_max}% across epochs 10–40")
    if args.workbook_deps is None:
        return
    deps = args.workbook_deps.resolve()
    target = args.output_dir / "ECE247A_Part_E_Final_Results.xlsx"
    with TemporaryDirectory(prefix="part-e-workbook-") as scratch:
        scratch = Path(scratch)
        (scratch / "node_modules").symlink_to(deps / "node/node_modules", target_is_directory=True)
        script = scratch / "build_charts_workbook.mjs"
        script.write_bytes(Path(__file__).with_name(script.name).read_bytes())
        data = scratch / "measurements.json"
        data.write_text(json.dumps(dict(results=results, epochs=epochs,
                                       archive=args.results_dir.name,
                                       fullMax=full_max, zoomMax=zoom_max)))
        staged_target = scratch / target.name
        command = [str(deps / "node/bin/node"), str(script), str(data), str(staged_target)]
        if args.previews:
            command.append(str(args.previews.resolve()))
        subprocess.run(command, check=True)
        repaired = scratch / "verified.xlsx"
        finalize_workbook(staged_target, repaired, results, epochs, full_max, zoom_max)
        repaired.replace(target)


def finalize_workbook(source, target, results, epochs, full_max, zoom_max):
    """Populate native chart caches and export scatter markers unsupported by the writer."""
    chart_ns = "http://schemas.openxmlformats.org/drawingml/2006/chart"
    drawing_ns = "http://schemas.openxmlformats.org/drawingml/2006/main"
    book_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ET.register_namespace("c", chart_ns)
    ET.register_namespace("a", drawing_ns)
    ET.register_namespace("", book_ns)
    ns = {"c": chart_ns}

    def add(parent, tag, value=None, **attrs):
        node = ET.SubElement(parent, f"{{{chart_ns}}}{tag}", attrs)
        node.text = value
        return node

    def cache(reference, values, kind="num", fmt="General"):
        for child in list(reference)[1:]:
            reference.remove(child)
        block = add(reference, f"{kind}Cache")
        if kind == "num":
            add(block, "formatCode", fmt)
        add(block, "ptCount", val=str(len(values)))
        for index, value in enumerate(values):
            if value is not None:
                add(add(block, "pt", idx=str(index)), "v", str(value))

    def reference(series, tag, address, values, fmt):
        ref = add(add(series, tag), "numRef")
        add(ref, "f", address)
        cache(ref, values, fmt=fmt)

    def marker(series, kind, color, hollow):
        point = add(series, "marker")
        add(point, "symbol", val=kind)
        add(point, "size", val="7")
        properties = add(point, "spPr")
        for parent, rgb in ((properties, "FFFFFF" if hollow else color),
                            (ET.SubElement(properties, f"{{{drawing_ns}}}ln"), color)):
            fill = ET.SubElement(parent, f"{{{drawing_ns}}}solidFill")
            ET.SubElement(fill, f"{{{drawing_ns}}}srgbClr", val=rgb)

    def bounds(axis, low, high):
        scaling = axis.find("c:scaling", ns)
        add(scaling, "max", val=str(high))
        add(scaling, "min", val=str(low))

    def format_chart(content):
        root = ET.fromstring(content)
        plot = root.find(".//c:plotArea", ns)
        scatter = plot.find("c:scatterChart", ns)
        axes = [axis for axis in plot if axis.tag.split("}")[-1] in ("valAx", "catAx")]
        for grid in axes[0].findall("c:majorGridlines", ns):
            axes[0].remove(grid)
        if scatter is not None:
            scatter.remove(scatter.find("c:ser", ns))
            series_specs = (("Historical validation", "val", 0, 1, "circle"),
                            ("Part E validation", "val", 1, 4, "circle"),
                            ("Historical test", "test", 0, 1, "diamond"),
                            ("Part E test", "test", 1, 4, "diamond"))
            for index, (label, key, start, stop, symbol) in enumerate(series_specs):
                subset = results[start:stop]
                series = ET.Element(f"{{{chart_ns}}}ser")
                scatter.insert(1 + index, series)
                add(series, "idx", val=str(index))
                add(series, "order", val=str(index))
                add(add(series, "tx"), "v", label)
                marker(series, symbol, "1768A0" if key == "val" else "80573D", start == 0)
                reference(series, "xVal", f"'Results'!$D${8+start}:$D${7+stop}",
                          [1 - p["rate"] / 2000 for p in subset], "0.0%")
                col = "E" if key == "val" else "G"
                reference(series, "yVal", f"'Results'!${col}${8+start}:${col}${7+stop}",
                          [p[key] for p in subset], '0.00"%"')
            bounds(axes[0], -0.07, 1)
            chart = root.find("c:chart", ns)
            blank_display = chart.find("c:dispBlanksAs", ns)
            if blank_display is None:
                blank_display = add(chart, "dispBlanksAs", val="gap")
            else:
                blank_display.set("val", "gap")
        else:
            for rate, series in zip(RATES[1:], plot.findall("c:lineChart/c:ser", ns)):
                x = series.find("c:cat/c:strRef", ns)
                y = series.find("c:val/c:numRef", ns)
                zoom = "$58" in x.find("c:f", ns).text
                rows = epochs[rate][9:] if zoom else epochs[rate]
                cache(x, [r[0] for r in rows], kind="str")
                cache(y, [r[3] for r in rows], fmt='0.00"%"')
            bounds(axes[-1], 0, zoom_max if zoom else full_max)
        return ET.tostring(root, encoding="utf-8", xml_declaration=True)

    def format_validation(content):
        root = ET.fromstring(content)
        validation = root.find(f".//{{{book_ns}}}dataValidation")
        validation.attrib.update(allowBlank="1", showErrorMessage="1",
                                 errorTitle="Invalid CER",
                                 error="Enter a nonnegative CER in percent units or leave blank.")
        return ET.tostring(root, encoding="utf-8", xml_declaration=True)

    with ZipFile(source) as original, ZipFile(target, "w", ZIP_DEFLATED) as output:
        for name in original.namelist():
            content = original.read(name)
            if re.fullmatch(r"xl/(?:drawings/)?charts/chart\d+\.xml", name):
                content = format_chart(content)
            elif name == "xl/worksheets/sheet1.xml":
                content = format_validation(content)
            elif name == "xl/workbook.xml":
                root = ET.fromstring(content)
                calculation = root.find(f"{{{book_ns}}}calcPr")
                if calculation is None:
                    calculation = ET.SubElement(root, f"{{{book_ns}}}calcPr")
                calculation.attrib.update(calcMode="autoNoTable", iterate="1",
                                          iterateCount="100", iterateDelta="0.001")
                content = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            output.writestr(name, content)


if __name__ == "__main__":
    main()
