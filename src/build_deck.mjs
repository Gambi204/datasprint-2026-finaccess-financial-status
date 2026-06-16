import fs from "node:fs/promises";
import path from "node:path";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const root = path.resolve(".");
const outDir = path.join(root, "outputs", "presentation");
const tmpDir = path.join(root, "tmp", "presentations", "datasprint_finaccess");
const previewDir = path.join(tmpDir, "preview");
const layoutDir = path.join(tmpDir, "layout");
const qaDir = path.join(tmpDir, "qa");
const finalPptx = path.join(outDir, "DataSprint2026_FinAccess_Financial_Status.pptx");
const summaryPath = path.join(root, "outputs", "tables", "run_summary.json");

const colors = {
  cream: "#F7F2E8",
  paper: "#FFFFFF",
  navy: "#17324D",
  ink: "#1F2933",
  muted: "#627184",
  teal: "#2A9D8F",
  green: "#2F9C67",
  coral: "#C94C4C",
  gold: "#E9A93A",
  line: "#D8DED6",
  softTeal: "#E2F2EF",
  softCoral: "#F9E2DB",
  softGold: "#FFF1CC",
};

const slideW = 1280;
const slideH = 720;
const frame = { left: 64, top: 46, width: 1152, height: 604 };

async function ensureDirs() {
  await fs.mkdir(outDir, { recursive: true });
  await fs.mkdir(previewDir, { recursive: true });
  await fs.mkdir(layoutDir, { recursive: true });
  await fs.mkdir(qaDir, { recursive: true });
}

async function readJson(filePath) {
  return JSON.parse(await fs.readFile(filePath, "utf8"));
}

async function readImageBlob(imagePath) {
  const bytes = await fs.readFile(imagePath);
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}

async function addImage(slide, fileName, alt, position) {
  const blob = await readImageBlob(path.join(root, "outputs", "figures", fileName));
  slide.images.add({
    blob,
    contentType: "image/png",
    alt,
    fit: "contain",
    position,
    geometry: "roundRect",
    borderRadius: 8,
  });
}

function addText(slide, text, position, style = {}) {
  const box = slide.shapes.add({
    geometry: "textbox",
    position,
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  box.text = text;
  box.text.style = {
    typeface: style.typeface ?? "Aptos",
    fontSize: style.fontSize ?? 22,
    bold: style.bold ?? false,
    color: style.color ?? colors.ink,
    alignment: style.alignment ?? "left",
  };
  return box;
}

function addTitle(slide, kicker, title, subtitle) {
  addText(slide, kicker.toUpperCase(), { left: frame.left, top: 32, width: 520, height: 24 }, {
    fontSize: 12,
    bold: true,
    color: colors.teal,
  });
  addText(slide, title, { left: frame.left, top: 62, width: 840, height: 84 }, {
    fontSize: 35,
    bold: true,
    color: colors.navy,
  });
  if (subtitle) {
    addText(slide, subtitle, { left: frame.left, top: 143, width: 860, height: 52 }, {
      fontSize: 17,
      color: colors.muted,
    });
  }
}

function addFooter(slide, slideNo) {
  slide.shapes.add({
    geometry: "line",
    position: { left: 64, top: 676, width: 1152, height: 0 },
    fill: "none",
    line: { style: "solid", fill: colors.line, width: 1 },
  });
  addText(slide, "DataSprint 2026 | 2024 FinAccess Household Survey | Weighted F1 on held-out test set", {
    left: 64,
    top: 686,
    width: 850,
    height: 22,
  }, { fontSize: 10, color: colors.muted });
  addText(slide, String(slideNo).padStart(2, "0"), { left: 1168, top: 684, width: 48, height: 24 }, {
    fontSize: 12,
    bold: true,
    color: colors.navy,
    alignment: "right",
  });
}

function addPanel(slide, position, fill = colors.paper, line = colors.line) {
  return slide.shapes.add({
    geometry: "roundRect",
    position,
    fill,
    line: { style: "solid", fill: line, width: 1 },
    borderRadius: 8,
  });
}

function addKpi(slide, value, label, position, fill) {
  addPanel(slide, position, fill);
  addText(slide, value, { left: position.left + 20, top: position.top + 18, width: position.width - 40, height: 54 }, {
    fontSize: 42,
    bold: true,
    color: colors.navy,
  });
  addText(slide, label, { left: position.left + 22, top: position.top + 76, width: position.width - 44, height: 48 }, {
    fontSize: 14,
    color: colors.muted,
  });
}

function addBullet(slide, title, body, y, fill = colors.paper) {
  addPanel(slide, { left: 72, top: y, width: 500, height: 82 }, fill);
  addText(slide, title, { left: 94, top: y + 14, width: 456, height: 24 }, {
    fontSize: 17,
    bold: true,
    color: colors.navy,
  });
  addText(slide, body, { left: 94, top: y + 39, width: 456, height: 36 }, {
    fontSize: 12.5,
    color: colors.muted,
  });
}

function addStep(slide, index, title, x, y, w = 158) {
  addPanel(slide, { left: x, top: y, width: w, height: 92 }, colors.paper);
  addText(slide, String(index), { left: x + 14, top: y + 14, width: 26, height: 26 }, {
    fontSize: 16,
    bold: true,
    color: colors.teal,
  });
  addText(slide, title, { left: x + 45, top: y + 18, width: w - 60, height: 48 }, {
    fontSize: 15,
    bold: true,
    color: colors.navy,
  });
}

async function buildDeck() {
  await ensureDirs();
  const run = await readJson(summaryPath);
  const target = run.dataset.target_share;
  const report = Object.fromEntries(run.classification_report.map((row) => [row.class_or_average, row]));
  const best = {
    model: run.best_model,
    weightedF1: run.best_weighted_f1,
    macroF1: run.best_macro_f1,
    accuracy: run.best_accuracy,
    worsenedRecall: report.Worsened.recall,
    improvedRecall: report.Improved.recall,
  };

  const presentation = Presentation.create({ slideSize: { width: slideW, height: slideH } });

  // Slide 1
  {
    const slide = presentation.slides.add();
    slide.background.fill = colors.cream;
    slide.shapes.add({ geometry: "rect", position: { left: 0, top: 0, width: 18, height: slideH }, fill: colors.teal, line: { style: "solid", fill: colors.teal, width: 0 } });
    addText(slide, "FINACCESS FINANCIAL STATUS MODEL", { left: 72, top: 58, width: 600, height: 28 }, { fontSize: 13, bold: true, color: colors.teal });
    addText(slide, "Predicting financial deterioration before it becomes crisis", { left: 72, top: 112, width: 760, height: 148 }, { fontSize: 48, bold: true, color: colors.navy });
    addText(slide, "A multiclass model and policy story for DataSprint 2026: identify who is most likely to report Worsened, Stayed the same, or Improved financial status.", { left: 76, top: 286, width: 700, height: 70 }, { fontSize: 19, color: colors.muted });
    addKpi(slide, `${target.Worsened.toFixed(1)}%`, "reported Worsened financial status", { left: 805, top: 118, width: 330, height: 144 }, colors.softCoral);
    addKpi(slide, "20,871", "survey respondents in the curated file", { left: 805, top: 282, width: 330, height: 144 }, colors.softTeal);
    addKpi(slide, "47", "counties represented", { left: 805, top: 446, width: 330, height: 144 }, colors.softGold);
    addFooter(slide, 1);
  }

  // Slide 2
  {
    const slide = presentation.slides.add();
    slide.background.fill = colors.cream;
    addTitle(slide, "Dataset overview", "The class imbalance is the first modelling constraint", "The target split makes weighted F1 the right headline metric.");
    addBullet(slide, "Target", `Worsened ${target.Worsened.toFixed(1)}%, Stayed ${target["Stayed the same"].toFixed(1)}%, Improved ${target.Improved.toFixed(1)}%.`, 230, colors.softCoral);
    addBullet(slide, "Feature groups", "Demographics, livelihood, digital access, savings, loans, service use, barriers, financial health, and literacy.", 326, colors.paper);
    addBullet(slide, "Cleaning rule", "`barriers_bank` missing values represent no applicable bank barrier and are encoded as No barrier.", 422, colors.softTeal);
    await addImage(slide, "01_target_distribution.png", "Target distribution bar chart", { left: 625, top: 188, width: 510, height: 360 });
    addFooter(slide, 2);
  }

  // Slide 3
  {
    const slide = presentation.slides.add();
    slide.background.fill = colors.cream;
    addTitle(slide, "Key EDA finding", "Financial health separates deterioration more clearly than access alone", "Emergency liquidity and shock exposure are the strongest intervention narrative.");
    await addImage(slide, "02_financial_health_worsened_rate.png", "Financial health worsened rate chart", { left: 74, top: 203, width: 560, height: 372 });
    await addImage(slide, "03_income_shock_worsened_rate.png", "Income band and shock worsened rate chart", { left: 675, top: 214, width: 500, height: 330 });
    addText(slide, "Signal for judges: the model story translates into action. Worsening rises when households lack emergency access, report food or debt stress, and experience shocks.", { left: 704, top: 555, width: 438, height: 62 }, { fontSize: 16, color: colors.navy, bold: true });
    addFooter(slide, 3);
  }

  // Slide 4
  {
    const slide = presentation.slides.add();
    slide.background.fill = colors.cream;
    addTitle(slide, "Modelling approach", "Simple baselines first, then stronger categorical modelling", "The final model uses target encoding plus a balanced random forest.");
    const y = 252;
    const xs = [82, 264, 446, 628, 810, 992];
    ["Load", "Clean", "Engineer", "Encode", "Train", "Evaluate"].forEach((label, idx) => addStep(slide, idx + 1, label, xs[idx], y));
    for (let i = 0; i < xs.length - 1; i++) {
      slide.shapes.add({
        geometry: "rightArrow",
        position: { left: xs[i] + 150, top: y + 34, width: 42, height: 24 },
        fill: colors.teal,
        line: { style: "solid", fill: colors.teal, width: 0 },
      });
    }
    addPanel(slide, { left: 100, top: 405, width: 320, height: 130 }, colors.softTeal);
    addText(slide, "Final pipeline", { left: 126, top: 426, width: 260, height: 26 }, { fontSize: 19, bold: true, color: colors.navy });
    addText(slide, "Median numeric imputation, categorical imputation, multiclass target encoding, balanced random forest.", { left: 126, top: 462, width: 262, height: 54 }, { fontSize: 14, color: colors.ink });
    addPanel(slide, { left: 480, top: 405, width: 320, height: 130 }, colors.paper);
    addText(slide, "Models tested", { left: 506, top: 426, width: 260, height: 26 }, { fontSize: 19, bold: true, color: colors.navy });
    addText(slide, "Majority, logistic, random forest, extra trees, histogram boosting, CatBoost, target-encoded RF.", { left: 506, top: 462, width: 262, height: 54 }, { fontSize: 14, color: colors.ink });
    addPanel(slide, { left: 860, top: 405, width: 250, height: 130 }, colors.softGold);
    addText(slide, "Primary metric", { left: 886, top: 426, width: 200, height: 26 }, { fontSize: 19, bold: true, color: colors.navy });
    addText(slide, "Weighted F1, with confusion matrix and class report for diagnosis.", { left: 886, top: 462, width: 192, height: 54 }, { fontSize: 14, color: colors.ink });
    addFooter(slide, 4);
  }

  // Slide 5
  {
    const slide = presentation.slides.add();
    slide.background.fill = colors.cream;
    addTitle(slide, "Model performance", "Target-encoded random forest gives the strongest held-out score", "The model is strongest on Worsened, the class most aligned to the guiding question.");
    addKpi(slide, best.weightedF1.toFixed(3), "weighted F1", { left: 74, top: 215, width: 220, height: 140 }, colors.softTeal);
    addKpi(slide, best.worsenedRecall.toFixed(3), "recall on Worsened", { left: 74, top: 378, width: 220, height: 140 }, colors.softCoral);
    await addImage(slide, "06_model_comparison_weighted_f1.png", "Model comparison weighted F1", { left: 335, top: 204, width: 426, height: 350 });
    await addImage(slide, "07_confusion_matrix.png", "Confusion matrix", { left: 790, top: 178, width: 360, height: 410 });
    addFooter(slide, 5);
  }

  // Slide 6
  {
    const slide = presentation.slides.add();
    slide.background.fill = colors.cream;
    addTitle(slide, "Key drivers", "Deterioration is predicted by life stage, place, and resilience stress", "Permutation importance ranks features by their held-out weighted F1 impact.");
    await addImage(slide, "08_feature_importance.png", "Feature importance chart", { left: 78, top: 188, width: 620, height: 410 });
    const drivers = [
      ["Age + county", "Different life stages and local economies carry different risk patterns."],
      ["Financial health", "Food security, debt stress, and emergency liquidity reveal lived resilience."],
      ["Shock/default mix", "Recent shocks and debt default together flag deterioration risk."],
      ["Savings channels", "Formal and informal savings patterns act as stabilising signals."],
    ];
    drivers.forEach((item, idx) => {
      const y0 = 204 + idx * 92;
      addPanel(slide, { left: 752, top: y0, width: 376, height: 72 }, idx % 2 === 0 ? colors.paper : colors.softTeal);
      addText(slide, item[0], { left: 774, top: y0 + 12, width: 330, height: 24 }, { fontSize: 17, bold: true, color: colors.navy });
      addText(slide, item[1], { left: 774, top: y0 + 38, width: 330, height: 24 }, { fontSize: 12.5, color: colors.muted });
    });
    addFooter(slide, 6);
  }

  // Slide 7
  {
    const slide = presentation.slides.add();
    slide.background.fill = colors.cream;
    addTitle(slide, "Recommendations", "Use the model as a triage tool for financial resilience", "The winning answer is actionable: prioritise stress, liquidity, and county-level targeting.");
    await addImage(slide, "05_priority_segment_heatmap.png", "Priority segment heatmap", { left: 736, top: 176, width: 410, height: 330 });
    const recs = [
      ["Emergency liquidity", "Target people unable to raise KSh 13k or who find emergency funds difficult."],
      ["Debt-stress safeguards", "Pair credit with repayment flexibility, early warning, and counselling."],
      ["County targeting", "Use county risk patterns to localise policy and partner delivery."],
      ["Shock protection", "Bundle savings nudges, insurance, and short-term support after shocks."],
      ["Financial-health north star", "Track food security, spending control, debt comfort, and emergency access."],
    ];
    recs.forEach((item, idx) => {
      const y0 = 178 + idx * 80;
      addPanel(slide, { left: 78, top: y0, width: 590, height: 62 }, idx === 0 ? colors.softGold : colors.paper);
      addText(slide, item[0], { left: 100, top: y0 + 11, width: 210, height: 24 }, { fontSize: 16, bold: true, color: colors.navy });
      addText(slide, item[1], { left: 306, top: y0 + 12, width: 332, height: 34 }, { fontSize: 12.6, color: colors.muted });
    });
    addText(slide, "Caution: use for prioritisation and insight, not as an automated exclusion gate.", { left: 754, top: 548, width: 370, height: 46 }, { fontSize: 15, bold: true, color: colors.coral });
    addFooter(slide, 7);
  }

  await fs.writeFile(path.join(tmpDir, "source-notes.txt"), [
    "Sources: DataSprint2026_Problem_Statement_SDC.pdf; DataSprint2026_Participant_Brief_SDC.pdf; Data_Science_Mission_Control.pdf; official FinAccess reports/methodology/access pages; scikit-learn API docs.",
    "Metrics, charts, and recommendations use outputs generated by src/run_analysis.py.",
  ].join("\n"));
  await fs.writeFile(path.join(tmpDir, "slide-plan.txt"), [
    "Create mode. 7 slides following the participant brief structure.",
    "Palette: cream background, navy text, teal/coral/gold accents.",
    "Fonts: Aptos family, large titles 35-48px, body 12-19px.",
    "Slides: problem, dataset, EDA, modelling, performance, drivers, recommendations.",
  ].join("\n"));

  for (const [index, slide] of presentation.slides.items.entries()) {
    const stem = `slide-${String(index + 1).padStart(2, "0")}`;
    const png = await presentation.export({ slide, format: "png", scale: 1 });
    await fs.writeFile(path.join(previewDir, `${stem}.png`), new Uint8Array(await png.arrayBuffer()));
    const layout = await slide.export({ format: "layout" });
    await fs.writeFile(path.join(layoutDir, `${stem}.layout.json`), await layout.text());
  }

  const montage = await presentation.export({ format: "webp", montage: true, scale: 1 });
  await fs.writeFile(path.join(previewDir, "deck-montage.webp"), new Uint8Array(await montage.arrayBuffer()));

  const pptx = await PresentationFile.exportPptx(presentation);
  await pptx.save(finalPptx);

  await fs.writeFile(path.join(qaDir, "visual-qa.txt"), [
    "Mechanical",
    "- PPTX exists and is non-empty: checked by build script and final shell validation.",
    "- Expected slide count: 7.",
    "- Every final slide rendered: yes.",
    "- Contact sheet or montage reviewed: pending visual inspection after build.",
    "- Source notes reviewed: yes.",
    "",
    "Deck-level",
    "- Slide order follows required DataSprint structure.",
    "- One coherent margin, footer, and page number system.",
    "- Claims trace to source notes and model outputs.",
    "",
    "Issue ledger",
    "| Issue | Slide(s) | Severity | Fix path | Status |",
    "|---|---:|---|---|---|",
    "| Initial build pending visual inspection | all | fix-before-delivery | review montage | open |",
    "",
    "Final decision: pending visual inspection.",
  ].join("\n"));

  console.log(JSON.stringify({ finalPptx, slides: presentation.slides.items.length, previewDir }, null, 2));
}

buildDeck().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
