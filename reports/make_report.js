const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell,
  HeadingLevel, AlignmentType, WidthType, ShadingType, BorderStyle, LevelFormat,
} = require("docx");

const ROOT = process.argv[2];
const OUT = process.argv[3];
const img = (rel, widthIn, w, h) =>
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 120, after: 60 },
    children: [new ImageRun({
      type: "png",
      data: fs.readFileSync(path.join(ROOT, rel)),
      transformation: { width: widthIn * 96, height: (widthIn * 96 * h) / w },
    })],
  });
const caption = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
  children: [new TextRun({ text: t, italics: true, size: 18, color: "455A60" })] });
const p = (...runs) => new Paragraph({ spacing: { after: 120 },
  children: runs.map((r) => (typeof r === "string" ? new TextRun(r) : new TextRun(r))) });
const b = (t) => ({ text: t, bold: true });
const bullet = (...runs) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 60 },
  children: runs.map((r) => (typeof r === "string" ? new TextRun(r) : new TextRun(r))) });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });

const border = { style: BorderStyle.SINGLE, size: 4, color: "C9D3D6" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(widths, rows, highlightRow = -1, numeric = false) {
  const total = widths.reduce((a, c) => a + c, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA },
    columnWidths: widths,
    rows: rows.map((cells, ri) => new TableRow({
      tableHeader: ri === 0,
      children: cells.map((c, ci) => new TableCell({
        borders,
        width: { size: widths[ci], type: WidthType.DXA },
        margins: { top: 60, bottom: 60, left: 100, right: 100 },
        shading: ri === 0 ? { fill: "064A56", type: ShadingType.CLEAR, color: "auto" }
          : ri === highlightRow ? { fill: "E6F0F1", type: ShadingType.CLEAR, color: "auto" } : undefined,
        children: [new Paragraph({
          alignment: ci === 0 || !numeric ? AlignmentType.LEFT : AlignmentType.RIGHT,
          children: [new TextRun({ text: c, size: 18, bold: ri === 0 || ri === highlightRow, color: ri === 0 ? "FFFFFF" : "1F2D30" })],
        })],
      })),
    })),
  });
}

const metrics = JSON.parse(fs.readFileSync(path.join(ROOT, "reports/validation_metrics.json")));
const order = [
  ["Ridge on log-rate (baseline)", "Ridge (log-rate), all features"],
  ["GBM, no calendar features", "GBM, no calendar features"],
  ["GBM + calendar, unconstrained", "GBM + calendar, unconstrained"],
  ["Final model plus quote_signal", "GBM + calendar, additive, with quote_signal"],
  ["GBM + calendar, additive (final)", "GBM + calendar, additive (chosen)"],
];
const foldKeys = Object.keys(metrics.backtests[order[0][1]]);
const resRows = [["Model", "A: MAE", "A: MAPE", "A: bias", "B: MAE", "B: MAPE", "B: bias"]];
for (const [label, key] of order) {
  const row = [label];
  for (const f of foldKeys) {
    const m = metrics.backtests[key][f].clean_labels;
    row.push(`$${m.MAE.toFixed(1)}`, `${m["MAPE_%"].toFixed(2)}%`, `${m["bias_%"] >= 0 ? "+" : ""}${m["bias_%"].toFixed(2)}%`);
  }
  resRows.push(row);
}
const fin = metrics.backtests[order[4][1]];
const ex = metrics.excluded_feature;
const corrMonths = Object.keys(ex.corr_with_log_distance);
const MON = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
const aug = ex.walk_forward.find((t) => t.test_months[0] === 8 && t.test_months[1] === 8);
const pct = (x) => x["MAPE_%"].toFixed(2) + "%";
const finAll = foldKeys.map((f) => fin[f].all_labels["MAPE_%"].toFixed(2) + "%");

const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Freight Rate Prediction")] }),
  new Paragraph({ spacing: { after: 240 }, children: [new TextRun({ text: "Machine Learning Engineer assessment: validation, data split and December chart", color: "455A60" })] }),

  h1("Summary"),
  p("The final model is a gradient-boosted tree ensemble (scikit-learn HistGradientBoostingRegressor) trained on log(posted_rate). It takes load features (distance, equipment, weight, coordinates), the daily market_index and two calendar features. I left out quote_signal because its relationship with distance is unstable over time. Interaction constraints keep the calendar features additive. I tested it with forward-chaining backtests built to match the real task: train on data up to the first month of a quarter, then predict the next two months. On clean labels it scored ",
    b(`${fin[foldKeys[0]].clean_labels["MAPE_%"].toFixed(2)}% and ${fin[foldKeys[1]].clean_labels["MAPE_%"].toFixed(2)}% MAPE`),
    " (MAE $42 and $36), with bias under 1%. It beat a Ridge baseline and an unconstrained GBM on both folds."),

  h1("Data exploration: key findings"),
  bullet(b("Time split is given by the data. "), "train_test.csv covers 1 Jan–31 Oct 2025 (48,000 loads). validation.csv covers 1 Nov–31 Dec 2025 (12,000 loads). The final predictions are therefore a forecast 1–2 months ahead."),
  bullet(b("Rates are close to log-linear. "), "Even a linear model on log(rate) explains R² ≈ 0.996. Distance dominates (elasticity ≈ 0.87, so rate per mile falls with distance). Reefer costs about 12% more than Dry Van and Flatbed about 8% more. market_index and weight add smaller effects."),
  bullet(b("market_index is a daily market level, not a per-load value. "), "Its standard deviation within a single day is 0.025, compared with 0.17 overall, and it moves in a strong seasonal wave (peak in May–June)."),
  bullet(b("There is a calendar effect the features do not explain. "), "After controlling for load and market features, rates rise about 1–2% from one quarter to the next, plus a ramp of about 3% over the last ~3 weeks of each quarter that resets on the 1st (Figure 1). Day of week has no effect. December is the end of Q4, so the model should expect the same ramp there."),
  bullet(b("quote_signal is unstable, so I do not use it. "), "Its correlation with log(distance) flips between about −0.8 and +0.8 from month to month in training, and is about 0 in November and December (table below). A model that uses it learns a link that does not hold in the months being predicted."),
  bullet(b("Unseen cities. "), "8 cities in validation.csv (Chicago, Charlotte, Laredo, San Diego and others) never appear in training. They touch 1,447 validation loads (12%). For that reason the model uses coordinates, not city identity."),
  table(corrMonths.map(() => 780), [corrMonths.map((m) => MON[+m.slice(5) - 1]), corrMonths.map((m) => { const v = ex.corr_with_log_distance[m]; return (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2); })]),
  caption("Correlation of quote_signal with log(distance), by month. November and December are the months to predict."),
  img("reports/figures/calendar_residual.png", 5.0, 1200, 540),
  caption("Figure 1. Daily mean residual of a model with no calendar features: a quarterly sawtooth on a rising level."),

  h1("Data-quality issues and handling"),
  table([2600, 2200, 4560], [
    ["Issue", "Extent (train / val)", "Handling"],
    ["Corrupted rate labels (≈0.15–0.45× or 1.8–5× the expected rate)", "677 rows (1.41%) / n.a.", "Flagged with an out-of-fold model (absolute-error loss) as |log residual| > 0.4; the distribution has an empty gap there. Removed from training and from test metrics."],
    ["Negative weights", "292 / 145", "Sign errors: the magnitudes match the normal distribution, so I take abs()."],
    ["Missing weight", "300 / 165", "Left as NaN; the GBM routes missing values natively."],
    ["Missing market_index", "374 / 249", "Filled with the same-day mean (a near-exact imputation, given the within-day std of 0.025)."],
    ["Weight capped at 47,500 lb", "1,191 / 297", "Plausible legal cap; kept as is."],
    ["Coordinates jittered / road-vs-crow distance", "all rows", "Distance is consistent within each lane, so I trust it. Coordinates are used only as location features, plus haversine and circuity."],
    ["December chart rows lack market_index and coordinates", "31 rows", "Coordinates come from a city lookup. market_index comes from the same-day mean in validation.csv (inputs only, no labels)."],
  ]),
  img("reports/figures/label_outliers.png", 5.2, 1050, 540),
  caption("Figure 2. Out-of-fold log residuals. Corrupted labels sit well outside ±0.4, with almost nothing near the threshold."),

  h1("Train/test split and validation approach"),
  p("A random K-fold split would leak future market conditions and the quarter-end pattern into training, so it would overstate accuracy. Instead, I built the validation to copy the shape of the real task. Training ends after the first month of a quarter, and the test covers the next two months, through quarter end:"),
  bullet(b("Fold A: "), "train Jan–Apr 2025 → test May–Jun 2025"),
  bullet(b("Fold B: "), "train Jan–Jul 2025 → test Aug–Sep 2025"),
  p("This matches the final setup (train Jan–Oct → predict Nov–Dec) exactly: same horizon, same position in the quarter, and the same need to extrapolate the quarter-end ramp. Label outliers are removed from training. Metrics are reported on clean test labels, and also on all labels in the JSON file. As a second check, I held out 8 randomly chosen cities completely (3 repeats) and tested on loads touching them, which mirrors the 8 unseen validation cities. Mean MAPE was ",
    b(`${metrics.city_holdout["mean_MAPE_%"].toFixed(2)}%`), ", so the model generalises from coordinates rather than memorising cities."),
  h2("Results (clean test labels)"),
  table([2960, 1070, 1070, 1070, 1070, 1070, 1070], resRows, 5, true),
  p({ text: `Including the corrupted test labels, the final model's MAPE is ${finAll[0]} (A) and ${finAll[1]} (B). That rise comes from the label noise, not from the model.`, size: 18, color: "455A60" }),

  h2("Testing the quote_signal decision"),
  p("August is the only training month where quote_signal is uncorrelated with distance, as it is in November and December, so it is the closest stand-in for the real task. Trained on January–July and tested on August, MAPE is ", b(`${pct(aug.with)} with quote_signal and ${pct(aug.without)} without it`), ". Across seven walk-forward windows, dropping it helped in five. In the two windows that test on October, where the correlation is strong, it cost 0.1–0.2 points. The city holdout also scores slightly worse without it (1.74% vs 1.54%), as expected: that test mixes months, so the unstable link still holds there. I gave more weight to the time-based evidence because the real task is a forecast."),

  h1("Model choice"),
  bullet(b("Log target: "), "rate errors are multiplicative, and the log makes the distance effect and the equipment and market multipliers additive."),
  bullet(b("Gradient boosting: "), "captures the non-linear distance curve, regional effects (rates are higher in the South/Plains and lower in the Northeast/Great Lakes) and market-index curvature. It does this without manual feature crosses and handles missing values natively."),
  bullet(b("Additive calendar terms (interaction constraints): "), "three groups that may not interact with each other: load+market features, quarter level, and days to quarter end. Training data for Q4 covers only October. An unconstrained tree can split on “Q4” first and then never see a late-quarter day under that branch, which wipes out the ramp. In the backtests, the additive form beat the unconstrained one on both folds (clearly on A, narrowly on B). It learns the ramp from Q1–Q3 and applies it to December."),
  bullet(b("Final fit: "), "all of Jan–Oct minus the 677 flagged rows. Settings: 1,500 trees, learning rate 0.05, 31 leaves, min 40 samples per leaf, L2 regularisation 1.0."),

  h1("Fixed December prediction chart"),
  p("Inputs fixed: Lexington → Fort Wayne, 360 miles, Dry Van, 32,000 lb. Only the date changes. Predictions range from $830 to $888 (mean $856). The 21 historical Lexington → Fort Wayne Dry Van loads have a median of $808. From 1 to 31 December the prediction rises 7.0%: about 4.4% from the quarter-end ramp and 2.5% from a higher market_index. The roughly weekly wiggle comes from the daily December market_index level."),
  img("scorer_results/candidate_december.png", 6.5, 1922, 626),
  caption("Figure 3. Produced by the provided score.py."),

  h1("Limitations and next steps"),
  bullet("The quarter-end ramp and Q4 level are extrapolated from three earlier quarters. Holiday effects specific to Thanksgiving and Christmas cannot be learned from Jan–Oct data."),
  bullet("Corrupted labels in the hidden validation set cannot be predicted. The model targets the expected (clean) rate."),
  bullet("With more time: quantile models for prediction intervals, and hyperparameter search inside the backtest folds."),
];

const doc = new Document({
  styles: {
    default: { document: { run: { font: "Arial", size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: "Arial", size: 44, bold: true, color: "064A56" }, paragraph: { spacing: { before: 0, after: 60 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Arial", size: 28, bold: true, color: "064A56" }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Arial", size: 23, bold: true, color: "1F2D30" }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1080, left: 1080, right: 1080 } } }, children }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT); });
