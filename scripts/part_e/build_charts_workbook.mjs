import fs from "node:fs/promises";
import { join } from "node:path";
import { Workbook, SpreadsheetFile } from "@oai/artifact-tool";

const [, , dataPath, target, previews] = process.argv;
const { results, epochs, archive, fullMax, zoomMax } = JSON.parse(await fs.readFile(dataPath, "utf8"));
const workbook = Workbook.create();
const font = "Helvetica Neue";
const cerFormat = '0.00"%"';
const names = ["Results", "Accuracy", "Learning Curves", "Runtime and Parameters",
  "Epoch Data", "Provenance"];
const [resultsSheet, accuracy, learning, runtime, raw, provenance] =
  names.map(name => workbook.worksheets.add(name));
const ranges = [];

function sheetLayout(sheet, title, widths, lastRow) {
  const lastColumn = String.fromCharCode(65 + widths.length);
  sheet.showGridLines = false;
  const content = sheet.getRange(`B2:${lastColumn}${lastRow}`);
  content.format.font = { name: font, size: 10, color: "#20313c" };
  content.format.verticalAlignment = "center";
  sheet.getRange("A:A").format.columnWidth = 2.83203125;
  widths.forEach((width, index) => {
    const column = String.fromCharCode(66 + index);
    sheet.getRange(`${column}:${column}`).format.columnWidth = width;
  });
  sheet.getRange("A2").values = [["x"]];
  sheet.getRange("A2").format.font = { name: font, size: 10, color: "#a6b1b8" };
  sheet.getRange("B2").values = [[title]];
  sheet.getRange("B2").format.font = { name: font, size: 14, bold: true, color: "#233B50" };
  sheet.getRange(`B2:${lastColumn}2`).format.borders = {
    bottom: { style: "thin", color: "#b6c6d1" },
  };
  sheet.getRange("B2").format.rowHeight = 23;
  sheet.getRange("B3").values = [[sheet.name]];
  ranges.push([sheet, `A1:${lastColumn}${lastRow}`]);
}

function table(sheet, row, headers, values) {
  const header = sheet.getRangeByIndexes(row - 1, 1, 1, headers.length);
  header.values = [headers];
  header.format.fill = "#F2F2F2";
  header.format.font.bold = true;
  header.format.horizontalAlignment = "center";
  header.format.rowHeight = 14;
  const body = sheet.getRangeByIndexes(row, 1, values.length, headers.length);
  body.values = values;
  body.format.rowHeight = 14;
}

function formula(sheet, address, text) {
  sheet.getRange(address).formulas = [[text]];
}

function note(sheet, row, value) {
  sheet.getRange(`B${row}`).values = [[value]];
  sheet.getRange(`B${row}`).format.font.italic = true;
}

sheetLayout(resultsSheet, "Sampling rate and character error", [13, 12, 17, 17, 15, 15, 12, 49, 25, 17], 13);
note(resultsSheet, 5, "2,000 Hz is the historical Part B reference. CER is stored in percent units.");
table(resultsSheet, 7, ["Rate (Hz)", "Decimation", "Samples removed", "Best val. CER",
  "Δ val. CER (pp)", "Test CER", "Best epoch", "Selected checkpoint", "Test evidence", "Δ test CER (pp)"],
results.map(p => [p.rate, null, null, p.val, null, p.test, p.best, p.checkpoint, p.test_origin, null]));
for (let row = 8; row <= 11; row++) {
  formula(resultsSheet, `C${row}`, `=$B$8/B${row}`);
  formula(resultsSheet, `D${row}`, `=IFERROR(1-B${row}/$B$8,"n.a.")`);
  formula(resultsSheet, `F${row}`, `=E${row}-$E$8`);
  formula(resultsSheet, `K${row}`, `=IF(OR(G${row}="",$G$8=""),"",G${row}-$G$8)`);
}
resultsSheet.getRange("B8:H11").format.horizontalAlignment = "right";
resultsSheet.getRange("B8:B11").setNumberFormat("#,##0");
resultsSheet.getRange("D8:D11").setNumberFormat("0.0%");
resultsSheet.getRange("E8:E11").setNumberFormat(cerFormat);
resultsSheet.getRange("F8:F11").setNumberFormat("+0.00;-0.00;0.00");
resultsSheet.getRange("G8:G11").setNumberFormat(cerFormat);
resultsSheet.getRange("K8:K11").setNumberFormat("+0.00;-0.00;0.00");
resultsSheet.getRange("K8:K11").format.horizontalAlignment = "right";
resultsSheet.dataValidations.add({range: "G9:G11",
  rule: { type: "decimal", operator: "greaterThanOrEqual", formula1: 0 }});
resultsSheet.getRange("J9:J11").conditionalFormats.add("containsText", {
  text: "Unavailable", format: {fill: "#fff0d4"},
});
note(resultsSheet, 13, "CER differences use the historical 2,000 Hz reference. Blank test cells indicate unavailable results.");

sheetLayout(runtime, "Training runtime, parameters, and FIR measurements", [13, 15, 15, 25, 23, 51, 12, 28], 15);
note(runtime, 5, "The historical 2,000 Hz reference has no matched training time.");
table(runtime, 7, ["Rate (Hz)", "Wall time (s)", "Wall time", "Exact trainable count",
  "Rounded count (M)", "Count source", "FIR taps", "Worst stopband gain (dB)"],
results.map(p => [null, p.runtime, null, p.exact, p.approx, p.parameter_origin, p.fir_taps, p.fir_stopband_gain_db]));
results.forEach((p, index) => {
  const row = index + 8;
  formula(runtime, `B${row}`, `=Results!B${row}`);
  if (p.runtime !== null) formula(runtime, `D${row}`, `=C${row}/86400`);
});
runtime.getRange("B8:E11").setNumberFormat("#,##0");
runtime.getRange("D8:D11").setNumberFormat("[m]:ss");
runtime.getRange("F8:F11").setNumberFormat("0.00");
runtime.getRange("H8:H11").setNumberFormat("#,##0");
runtime.getRange("I8:I11").setNumberFormat("0.00");
runtime.getRange("H8:I11").format.horizontalAlignment = "right";
note(runtime, 13, "Architecture counts come from source and configuration. No model was loaded to count parameters.");
note(runtime, 14, "Rounded counts are retained as reported. Reduced-rate counts agree with logged 32-bit model sizes.");
note(runtime, 15, "FIR measurements come from evidence/fir_verification.csv.");

sheetLayout(raw, "Original Part E epoch measurements", [13, 12, 16, 16, 21, 18], 126);
note(raw, 5, "Source: evidence/epoch_metrics_hz{1000,500,250}.csv. Epochs are one-based.");
const rates = [1000, 500, 250];
table(raw, 6, ["Rate (Hz)", "Epoch", "Train loss", "Validation loss",
  "Validation CER (%)", "Epoch seconds"],
rates.flatMap(rate => epochs[rate].map(record => [rate, ...record])));
raw.getRange("D7:E126").setNumberFormat("0.000000");
raw.getRange("F7:F126").setNumberFormat(cerFormat);
raw.getRange("G7:G126").setNumberFormat("0.000");
raw.freezePanes.freezeRows(6);

function chartStyle(chart, title, xTitle, yTitle, xOptions, yOptions) {
  chart.title = title;
  chart.titleTextStyle.typeface = font;
  chart.titleTextStyle.fontSize = 14;
  chart.legend = { position: "top", textStyle: { typeface: font, fontSize: 11 } };
  const textStyle = { typeface: font, fontSize: 11 };
  chart.xAxis = { textStyle, numberFormatSourceLinked: false, ...xOptions };
  chart.yAxis = { textStyle, numberFormatSourceLinked: false, ...yOptions };
  chart.xAxis.title.text = xTitle;
  chart.yAxis.title.text = yTitle;
}

sheetLayout(accuracy, "Character error versus sample reduction", [15, 21, 17, 17, 14, 14, 14, 14], 28);
table(accuracy, 5, ["Rate (Hz)", "Samples removed", "Validation CER", "Test CER"],
results.map(() => [null, null, null, null]));
results.forEach((_, index) => {
  const row = index + 6;
  const source = index + 8;
  for (const [to, from] of [["B", "B"], ["C", "D"], ["D", "E"]]) {
    formula(accuracy, `${to}${row}`, `=Results!${from}${source}`);
  }
  formula(accuracy, `E${row}`, `=IF(Results!G${source}="","",Results!G${source})`);
});
accuracy.getRange("C6:C9").setNumberFormat("0.0%");
accuracy.getRange("D6:E9").setNumberFormat(cerFormat);
note(accuracy, 11, "Open markers identify the historical 2,000 Hz reference. Blank test values are unavailable.");
const scatter = accuracy.charts.add("scatter", accuracy.getRange("C5:D9"));
chartStyle(scatter, "CER by raw sample reduction", "Raw samples removed", "Character error rate (%)",
  { numberFormatCode: "0%" }, { numberFormatCode: cerFormat });
scatter.setPosition("B13", "I32");
ranges[1][1] = "A1:I33";

sheetLayout(learning, "Validation learning curves", [14, 15, 15, 15, 13, 13, 13, 13], 88);
note(learning, 5, "Full view includes all 40 epochs. Zoom shows epochs 10–40 using a smaller CER scale.");
note(learning, 6, "CER can exceed 100% because insertions contribute to the edit count.");
const colors = ["#1768a0", "#a84d10", "#18755a"];
const styles = ["solid", "dashed", "dashDot"];
table(learning, 48, ["Epoch", "1,000 Hz", "500 Hz", "250 Hz"],
epochs[1000].map(() => [null, null, null, null]));
for (let epoch = 1; epoch <= 40; epoch++) {
  const row = epoch + 48;
  formula(learning, `B${row}`, `='Epoch Data'!C${epoch + 6}`);
  for (let index = 0; index < 3; index++) {
    const column = "CDE"[index];
    formula(learning, `${column}${row}`, `='Epoch Data'!F${epoch + 6 + 40 * index}`);
  }
}
learning.getRange("C49:E88").setNumberFormat(cerFormat);
for (const [start, limit, title, anchor, end] of [
  [49, fullMax, "Full view (epochs 1–40)", "B8", "I25"],
  [58, zoomMax, "Zoomed view (epochs 10–40)", "B28", "I45"],
]) {
  const chart = learning.charts.add("line", learning.getRange("B48:E88"));
  chart.series.items.forEach((series, index) => {
    series.formula = `'Learning Curves'!$${"CDE"[index]}$${start}:$${"CDE"[index]}$88`;
    series.categoryFormula = `'Learning Curves'!$B$${start}:$B$88`;
    series.line = { fill: colors[index], style: styles[index], width: 2 };
  });
  chartStyle(chart, title, "Epoch", "Validation CER (%)",
    { axisType: "textAxis", tickLabelInterval: start === 49 ? 5 : 4 },
    { numberFormatCode: '0"%"', minimumScale: 0, maximumScale: limit });
  chart.setPosition(anchor, end);
}
ranges[2][1] = "A1:I46";

sheetLayout(provenance, "Evidence and workbook refresh", [24, 33, 24, 24, 18], 16);
table(provenance, 5, ["Item", "Source or convention"], [
  ["Training archive", archive],
  ["Training summary", "evidence/original_part_e_results.csv"],
  ["Epoch observations", "evidence/epoch_metrics_hz{1000,500,250}.csv"],
  ["Run logs and configs", "evidence/training_logs/"],
  ["Archive verification", "evidence/training_logs/archive_provenance.json"],
  ["Historical reference", "evidence/historical_part_b_final.csv, reconciled to the archived summary"],
  ["Reported precision", "CER is stored as percent units (23.22 displays as 23.22%). Deltas are percentage points."],
  ["Epoch indexing", "CSV starts at 1. Checkpoint filenames start at 0."],
  ["Refresh", "Place final_test_results.csv and parameter_counts.csv in evidence/."],
  ["Rebuild command", "python3 source/build_charts.py"],
]);

workbook.recalculate();
const expectedReduction = [0, 0.5, 0.75, 0.875];
const actualReduction = resultsSheet.getRange("D8:D11").values.flat();
if (actualReduction.some((value, index) => value !== expectedReduction[index])) {
  throw new Error("Workbook sample reduction formulas failed");
}
const delta = resultsSheet.getRange("F8:F11").values.flat();
if (delta.some((value, index) => Math.abs(value - (results[index].val - results[0].val)) > 1e-10)) {
  throw new Error("Workbook validation CER delta formulas failed");
}
if (previews) {
  await fs.mkdir(previews, { recursive: true });
  for (const [sheet, range] of ranges) {
    const visible = sheet === raw ? "A1:G16" : range;
    const image = await workbook.render({sheetName: sheet.name, range: visible, format: "png", scale: 1});
    await fs.writeFile(join(previews, `${sheet.name}.png`), new Uint8Array(await image.arrayBuffer()));
  }
}
const file = await SpreadsheetFile.exportXlsx(workbook);
await file.save(target);
