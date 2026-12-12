// Builds docs/deck/cable-insertion-reach-and-click.pptx
// Run: NODE_PATH=<dir with pptxgenjs, react-icons, react, react-dom, sharp> PPTX_SKILL=<pptx skill dir> node build_cable_deck.js
// Same design system as build_deck.js (C03 kitting deck); background in _analysis/2026-12-12-c03-research/.
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa6");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const OUT = path.join(__dirname, "cable-insertion-reach-and-click.pptx");

const THEME = {
  name: "Cable insertion",
  headFontFace: "Arial",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2026", lt1: "FFFFFF", dk2: "4A5562", lt2: "F1F3F5",
    accent1: "E8692A", // Forgis orange
    accent2: "76B900", // NVIDIA green
    accent3: "2E6BD6", // connector blue
    accent4: "9AA3AD", // housing grey
    accent5: "D64541", // force-limit red
    accent6: "2B3038", // cable black
    hlink: "2E6BD6", folHlink: "6B4FBB",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Cable insertion: learn the reach, engineer the click";
pres.author = "duzy-robot team";
const C = pres.SchemeColor;
const W = 13.333, M = 0.6;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.2, w: 11.7, h: 1.5, fontSize: 48, bold: true, color: C.background1, fontFace: THEME.headFontFace, align: "left", valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.85, w: 11.7, h: 1.0, fontSize: 20, color: C.accent4, align: "left", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 2.3, w: 4, h: 0.6, fontSize: 18, color: C.accent1, bold: true, margin: 0 }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.9, w: 11.7, h: 1.2, fontSize: 40, bold: true, color: C.background1, fontFace: THEME.headFontFace, align: "left", valign: "top", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.3, y: 6.95, w: 0.6, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: W - 2 * M, h: 0.8, fontSize: 32, bold: true, color: C.text1, fontFace: THEME.headFontFace, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "Cable insertion Â· Learn the reach, engineer the click", options: { x: M, y: 6.98, w: 6, h: 0.3, fontSize: 10, color: C.accent4, margin: 0 } } },
  ],
  slideNumber: { x: 12.3, y: 6.98, w: 0.45, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
});

// ---------- helpers ----------
async function icon(Comp, hex, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}
let objN = 0;
const nm = (s) => `${s}-${++objN}`;
const CMAP = { grey: C.accent4, black: C.accent6, blue: C.accent3, orange: C.accent1, green: C.accent2, red: C.accent5 };

function card(slide, x, y, w, h, fill = C.background2) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.08, objectName: nm("card") });
}
// connector plug: the deck's motif (housing + two pins, pointing right). s = height in inches
function plug(slide, x, y, colorKey, s = 0.42) {
  const col = CMAP[colorKey];
  const bw = s * 0.75;
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: bw, h: s, fill: { color: col }, line: { color: col, width: 0 }, rectRadius: s * 0.12, objectName: nm("plug") });
  [0.22, 0.62].forEach((f) => slide.addShape(pres.shapes.RECTANGLE, { x: x + bw, y: y + s * f, w: s * 0.3, h: s * 0.16, fill: { color: col }, line: { color: col, width: 0 }, objectName: nm("pin") }));
}
// open socket outline the plugs point at
function socket(slide, x, y, colorKey, s = 0.42) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: y - s * 0.12, w: s * 0.85, h: s * 1.24, fill: { color: CMAP[colorKey], transparency: 100 }, line: { color: CMAP[colorKey], width: 2.5 }, rectRadius: s * 0.12, objectName: nm("socket") });
}
function txt(slide, text, opts) {
  slide.addText(text, Object.assign({ isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top", objectName: nm("text") }, opts));
}
function pill(slide, text, x, y, w, fill = C.accent2, color = C.background1) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.3, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.15, objectName: nm("pill") });
  txt(slide, text, { x, y, w, h: 0.3, fontSize: 11, bold: true, color, align: "center", valign: "middle" });
}
function bullets(items, size = 14, color = C.text1) {
  return items.map((t, i) => {
    const runs = Array.isArray(t) ? t : [{ text: t }];
    return runs.map((r, j) => ({ text: r.text, options: Object.assign({ fontSize: size, color, bullet: j === 0 ? { indent: 14 } : undefined, paraSpaceAfter: 6, breakLine: j === runs.length - 1 && i < items.length - 1 }, r.options || {}) }));
  }).flat();
}
function nbullets(items, size = 14, color = C.text1) {
  return items.map((t, i) => ({ text: t, options: { fontSize: size, color, bullet: { type: "number", indent: 18 }, paraSpaceAfter: 10, breakLine: i < items.length - 1 } }));
}
function iconCircle(slide, data, x, y, d = 0.6, fill = C.text1) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: nm("iconbg") });
  slide.addImage({ data, x: x + d * 0.22, y: y + d * 0.22, w: d * 0.56, h: d * 0.56, objectName: nm("icon") });
}
function content(title, sectionName) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: sectionName });
  s.addText(title, { placeholder: "title" });
  return s;
}
function section(num, title, sectionName) {
  pres.addSection({ title: sectionName });
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: sectionName });
  s.addText(num, { placeholder: "body" });
  s.addText(title, { placeholder: "title" });
  ["grey", "orange", "blue"].forEach((c, i) => plug(s, 0.8 + i * 0.62, 1.5, c, 0.4));
  socket(s, 0.8 + 3 * 0.62 + 0.1, 1.5, "green", 0.4);
  return s;
}
function verdictPill(slide, v, x, y, w = 1.45) {
  const map = { "DO": [C.accent2, C.text1], "DO LITE": [C.accent2, C.text1], "STRETCH": [C.accent1, C.background1], "SKIP": [C.accent4, C.background1], "DAY 1": [C.accent3, C.background1], "DAY 2": [C.accent2, C.text1], "LATER": [C.accent4, C.background1] };
  pill(slide, v, x, y, w, map[v][0], map[v][1]);
}
const H = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text1 } } });
function box(slide, x, y, w, h, title, sub, fill, tcolor = C.background1) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.08, objectName: nm("box") });
  txt(slide, title, { x: x + 0.15, y: y + 0.1, w: w - 0.3, h: 0.35, fontSize: 14, bold: true, color: tcolor });
  if (sub) txt(slide, sub, { x: x + 0.15, y: y + 0.45, w: w - 0.3, h: h - 0.5, fontSize: 12, color: tcolor });
}
function arrow(slide, x1, y1, x2, y2) {
  slide.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001, flipH: x2 < x1, flipV: y2 < y1, line: { color: HEX.dk2, width: 1.5, endArrowType: "triangle" }, objectName: nm("arrow") });
}

(async () => {
  const I = {
    eye: await icon(fa.FaEye, "FFFFFF"),
    search: await icon(fa.FaMagnifyingGlass, "FFFFFF"),
    robot: await icon(fa.FaRobot, "FFFFFF"),
    brain: await icon(fa.FaBrain, "FFFFFF"),
    ruler: await icon(fa.FaRulerHorizontal, "FFFFFF"),
    cam: await icon(fa.FaCamera, "FFFFFF"),
    gauge: await icon(fa.FaGaugeHigh, "FFFFFF"),
    film: await icon(fa.FaFilm, "FFFFFF"),
    stop: await icon(fa.FaHand, "FFFFFF"),
    cube: await icon(fa.FaCube, "FFFFFF"),
    gavel: await icon(fa.FaGavel, "FFFFFF"),
    bolt: await icon(fa.FaBolt, "FFFFFF"),
    chat: await icon(fa.FaComments, "FFFFFF"),
    print: await icon(fa.FaPrint, "FFFFFF"),
    chart: await icon(fa.FaChartLine, "FFFFFF"),
    plug: await icon(fa.FaPlug, "FFFFFF"),
    database: await icon(fa.FaDatabase, "FFFFFF"),
    clock: await icon(fa.FaClock, "FFFFFF"),
    wave: await icon(fa.FaWaveSquare, "FFFFFF"),
    rotate: await icon(fa.FaRotate, "FFFFFF"),
  };

  // ======================= Title =======================
  pres.addSection({ title: "Brief" });
  let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Brief" });
  s.addText("Learn the reach, engineer the click", { placeholder: "title" });
  s.addText("Cable insertion challenge Â· method landscape, concept, options and plan\nForgis Ã— NVIDIA robot hackathon Â· 12â€“13 December 2026", { placeholder: "body" });
  ["grey", "orange", "blue"].forEach((c, i) => plug(s, 0.8 + i * 0.7, 1.05, c, 0.6));
  socket(s, 0.8 + 3 * 0.7 + 0.15, 1.05, "green", 0.6);
  txt(s, "a policy to the socket, force for the last 5 mm", { x: 3.9, y: 1.15, w: 6, h: 0.4, fontSize: 14, color: C.accent4, valign: "middle" });
  s.addNotes("Same structure as the C03 deck: brief, concept, what works in the literature, NVIDIA pipeline, options, plan, judge's questions. Task details are not public yet: every assumption is marked and the organiser questions come first.");

  // ======================= Challenge =======================
  s = content("The challenge on one page", "Brief");
  card(s, M, 1.45, 7.6, 5.25);
  txt(s, "What the organisers say", { x: M + 0.3, y: 1.65, w: 7, h: 0.4, fontSize: 20, bold: true });
  plug(s, M + 0.3, 2.25, "blue", 0.4);
  txt(s, [{ text: "Task: ", options: { bold: true } }, { text: "insert a cable connector on a real industrial cell, live, in front of judges" }], { x: M + 1.15, y: 2.2, w: 6.2, h: 0.6, fontSize: 15 });
  plug(s, M + 0.3, 3.05, "green", 0.4);
  txt(s, [{ text: "Given: ", options: { bold: true } }, { text: "a dataset recorded on the task and a baseline policy to beat" }], { x: M + 1.15, y: 3.0, w: 6.2, h: 0.6, fontSize: 15 });
  txt(s, "Every run is recorded with force/torque ground truth", { x: M + 0.3, y: 3.85, w: 7, h: 0.35, fontSize: 14, color: C.text2 });
  txt(s, "Not stated yet", { x: M + 0.3, y: 4.45, w: 7, h: 0.4, fontSize: 20, bold: true });
  s.addText(bullets([
    "Robot, gripper, where the F/T sensor sits, wrist camera or not",
    "Connector type and tolerance; is the board fixed or moved?",
    "Success criterion, scoring, dataset format, what the baseline is",
  ], 15), { x: M + 0.3, y: 4.95, w: 7, h: 1.6, isTextBox: true, margin: 0, valign: "top", objectName: nm("t") });

  card(s, 8.55, 1.45, 4.18, 2.45, C.text1);
  txt(s, "REASONABLE GOAL", { x: 8.85, y: 1.65, w: 3.6, h: 0.3, fontSize: 12, bold: true, color: C.accent2 });
  txt(s, "Reliable, latched insertion at the nominal board pose, beating the baseline", { x: 8.85, y: 2.05, w: 3.6, h: 1.6, fontSize: 20, bold: true, color: C.background1 });
  card(s, 8.55, 4.1, 4.18, 2.6, C.accent1);
  txt(s, "STRETCH GOAL", { x: 8.85, y: 4.3, w: 3.6, h: 0.3, fontSize: 12, bold: true, color: C.text1 });
  txt(s, "A judge moves the board or bumps the cable, and it still inserts", { x: 8.85, y: 4.7, w: 3.6, h: 1.8, fontSize: 20, bold: true, color: C.background1 });

  // ======================= Scoring =======================
  s = content("How we are scored, and what it means for us", "Brief");
  const crit = [
    ["Demonstration", "Best result, tries and successes", "Latched insertions at varied board poses, then judge disturbances live"],
    ["Run quality", "Smooth, fast, consistent, recovers", "Every attempt logged with its F/T trace; success rate, cycle time, jam recovery"],
    ["Pipeline", "NVIDIA tools that feed the final policy", "GR00T fine-tuned on the organisers' dataset for the reach; Isaac Lab insertion RL as stretch"],
    ["UI", "Easy to start, stop and monitor", "Live F/T trace with the click marked, start / stop, attempt history"],
    ["Creativity", "Anything beyond the brief", "Learned correction on the search, judge-moved board, failures explained"],
  ];
  const rows = [[H("Criterion"), H("Judges look for"), H("Our answer")]]
    .concat(crit.map((r, i) => r.map((c, j) => ({ text: c, options: { bold: j === 0, fill: { color: i % 2 ? C.background1 : C.background2 } } }))));
  s.addTable(rows, { x: M, y: 1.45, w: 12.13, colW: [2.2, 4.0, 5.93], fontSize: 14, color: C.text1, rowH: 0.52, border: { type: "none" }, margin: [4, 8, 4, 8], valign: "middle", objectName: nm("table") });
  card(s, M, 5.0, 12.13, 1.6, C.text1);
  iconCircle(s, I.bolt, M + 0.3, 5.45, 0.7, C.accent1);
  txt(s, [
    { text: "Beat the baseline where it fails: contact. ", options: { bold: true, color: C.background1 } },
    { text: "Keep the baseline (or our GR00T fine-tune) for the reach and replace its last 5 mm with a force-guarded insert. That is an A/B we can measure on the same board: baseline vs baseline + insert. Rubric assumed equal to C03: confirm with the organisers.", options: { color: C.background1 } },
  ], { x: M + 1.3, y: 5.2, w: 10.6, h: 1.25, fontSize: 15, valign: "middle" });

  // ======================= Cell facts =======================
  s = content("What the cell gives us: known, assumed, to ask", "Brief");
  const facts = [
    [I.wave, "F/T on every run (known)", "Force/torque ground truth is recorded: our insertion signal and our evidence", C.accent2],
    [I.database, "Dataset + baseline (known)", "Demos of this task exist: fine-tune data and an A/B reference for free", C.accent2],
    [I.eye, "Live demo, judged (known)", "Board pose and disturbances may be the judges' choice, not ours", C.accent2],
    [I.gauge, "Servo 0.5 rad/s, ~0.1 s lag", "If the cable cell runs cell-api like ours: too slow for a tight force loop", C.accent1],
    [I.robot, "Joint targets, blocking moves", "No impedance mode in cell-api: compliance must come from steps or the fingers", C.accent1],
    [I.stop, "No software e-stop", "Force cap enforced by us; one person always at the hardware e-stop", C.accent5],
  ];
  facts.forEach((f, i) => {
    const col = i % 3, row = Math.floor(i / 3);
    const x = M + col * 4.1, y = 1.45 + row * 1.75;
    card(s, x, y, 3.9, 1.55);
    iconCircle(s, f[0], x + 0.2, y + 0.25, 0.6, f[3]);
    txt(s, f[1], { x: x + 0.95, y: y + 0.2, w: 2.8, h: 0.5, fontSize: 15, bold: true, valign: "middle" });
    txt(s, f[2], { x: x + 0.95, y: y + 0.72, w: 2.8, h: 0.75, fontSize: 13, color: C.text2 });
  });
  txt(s, [
    { text: "Ask the organisers first: ", options: { bold: true } },
    { text: "robot + gripper Â· F/T location and rate Â· native impedance or force mode? Â· wrist camera? Â· connector and tolerance Â· board fixed or moved Â· success = latched? Â· dataset size and the baseline's architecture" },
  ], { x: M, y: 5.05, w: 12.13, h: 1.0, fontSize: 14, color: C.text1 });
  txt(s, "Green = stated on the event page. Orange = true for our C03 cell's cell-api; the cable cell may use another robot and API.", { x: M, y: 6.1, w: 12.13, h: 0.6, fontSize: 12, color: C.text2, italic: true });

  // ======================= Section: Concept =======================
  section("01", "Main concept", "Concept");

  s = content("Big idea: learn the reach, engineer the click", "Concept");
  txt(s, "Learned where vision is enough, engineered where contact decides. The split every strong insertion system uses.", { x: M, y: 1.3, w: 12.13, h: 0.45, fontSize: 16, color: C.text2, italic: true });
  const pillars = [
    [I.eye, "LOCATE", "Socket pose from a fiducial on the board, refined by the wrist camera to under 0.5 mm right before contact", C.accent3],
    [I.brain, "REACH", "Grasp the connector housing and carry it to 5 mm above the socket: the baseline or our GR00T fine-tune", C.accent2],
    [I.plug, "INSERT", "Guarded descent, spiral search, hard force cap. Compliance from the controller, small steps or printed flexure fingers", C.accent1],
    [I.wave, "VERIFY", "Force peak-then-drop is the click; a small pull test proves the latch. Jam â†’ back off and search again", C.text1],
  ];
  pillars.forEach((p, i) => {
    const x = M + i * 3.07;
    card(s, x, 2.0, 2.87, 4.55);
    iconCircle(s, p[0], x + 0.3, 2.3, 0.8, p[4]);
    txt(s, p[1], { x: x + 0.3, y: 3.3, w: 2.3, h: 0.45, fontSize: 20, bold: true });
    txt(s, p[2], { x: x + 0.3, y: 3.85, w: 2.35, h: 2.5, fontSize: 14, color: C.text2 });
  });

  // Architecture
  s = content("System architecture", "Concept");
  box(s, M, 1.45, 3.2, 1.25, "Web UI", "Start / stop, live F/T trace with the click marked, cameras, attempt history", C.accent1);
  box(s, 4.35, 1.45, 4.6, 1.25, "Orchestrator", "Attempt state machine: locate â†’ reach â†’ insert â†’ verify â†’ retry; logs every attempt as JSONL + F/T + images", C.text1);
  box(s, 9.55, 1.45, 3.18, 1.25, "Safety layer", "Force cap, workspace limits, timeouts, F/T re-zero, hardware e-stop person", C.accent5);
  arrow(s, 3.8, 2.07, 4.35, 2.07);
  arrow(s, 8.95, 2.07, 9.55, 2.07);
  box(s, M, 3.25, 3.85, 1.6, "Perception", "Board fiducial â†’ socket pose; wrist camera keypoints for the final < 0.5 mm alignment", C.accent3);
  box(s, 4.7, 3.25, 3.85, 1.6, "Reach policy", "Baseline or GR00T N1.7 fine-tune: grasp + carry to the pre-insert pose. Scripted fallback", C.accent2, C.text1);
  box(s, 8.8, 3.25, 3.93, 1.6, "Insert skill", "Guarded descent, spiral search, click detection, pull test; same signature if RL replaces it", C.accent1);
  arrow(s, 6.65, 2.7, 2.5, 3.25); arrow(s, 6.65, 2.7, 6.65, 3.25); arrow(s, 6.65, 2.7, 10.75, 3.25);
  box(s, M, 5.4, 12.13, 1.25, "Cell API â†’ robot + gripper + F/T sensor + cameras", "Joint / Cartesian moves, gripper, wrench readings, images, stop()", C.background2, C.text1);
  arrow(s, 2.5, 4.85, 2.5, 5.4); arrow(s, 6.65, 4.85, 6.65, 5.4); arrow(s, 10.75, 4.85, 10.75, 5.4);

  // Per-attempt loop
  s = content("The per-insertion loop", "Concept");
  const steps = [
    ["1", "Locate", "Fiducial â†’ socket pose; check the board has not moved"],
    ["2", "Grasp", "Connector housing in V-groove fingertips; width confirms pose"],
    ["3", "Reach", "Policy or script to 5 mm above, axis aligned"],
    ["4", "Align", "Wrist camera servo to < 0.5 mm, F/T re-zeroed"],
    ["5", "Insert", "Descend to contact, spiral search, cap force"],
    ["6", "Verify", "Click + pull test â†’ done Â· jam â†’ back off, retry"],
  ];
  steps.forEach((st, i) => {
    const x = M + i * 2.04;
    const dark = i === 4;
    card(s, x, 1.6, 1.86, 2.9, dark ? C.text1 : C.background2);
    txt(s, st[0], { x: x + 0.2, y: 1.75, w: 1.4, h: 0.6, fontSize: 30, bold: true, color: dark ? C.accent2 : C.accent1 });
    txt(s, st[1], { x: x + 0.2, y: 2.4, w: 1.55, h: 0.45, fontSize: 16, bold: true, color: dark ? C.background1 : C.text1 });
    txt(s, st[2], { x: x + 0.2, y: 2.9, w: 1.55, h: 1.5, fontSize: 14, color: dark ? C.background1 : C.text2 });
  });
  txt(s, "Three failed searches â†’ regrasp and start again from step 1. Never push harder.", { x: M, y: 4.9, w: 12.13, h: 0.45, fontSize: 18, bold: true });
  txt(s, "Every attempt logs its F/T trace, images, outcome and time. That log is our run-quality evidence, and it is also labelled training data for a learned correction on Day 2.", { x: M, y: 5.45, w: 12.13, h: 0.7, fontSize: 15, color: C.text2 });

  // Core features
  s = content("Core features: the MVP for Saturday evening", "Concept");
  const core = [
    ["Cell + F/T bring-up", "API smoke test; wrench rate, noise and drift; is there a native compliance mode?"],
    ["Fingertips + fixtures", "Printed V-groove fingertips that centre the housing; flexure insert if no compliance mode"],
    ["Socket localisation", "Fiducial on the board for the coarse pose, wrist camera for the final alignment"],
    ["Guarded insert", "Descend until a force threshold, then spiral search; hard force cap at every step"],
    ["Click detection", "Peak-then-drop in the F/T trace plus the expected depth; pull test to confirm"],
    ["Recovery", "Jam â†’ back off, re-zero, re-search; 3 failures â†’ regrasp; dropped connector â†’ re-locate"],
    ["UI v1", "Start, stop, live F/T plot with thresholds, wrist camera, attempt history"],
    ["Run log", "Every attempt as JSONL + F/T + images; first good run recorded as backup video"],
  ];
  core.forEach((c, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = M + col * 6.15, y = 1.45 + row * 1.32;
    card(s, x, y, 5.95, 1.15);
    plug(s, x + 0.2, y + 0.4, ["grey", "black", "blue", "orange", "green", "red", "blue", "black"][i], 0.34);
    txt(s, c[0], { x: x + 0.75, y: y + 0.15, w: 5.0, h: 0.38, fontSize: 15, bold: true });
    txt(s, c[1], { x: x + 0.75, y: y + 0.55, w: 5.0, h: 0.55, fontSize: 13, color: C.text2 });
  });

  // ======================= Section: Methods =======================
  section("02", "What works for insertion", "Methods");

  s = content("Five method families, and what we take from each", "Methods");
  const use = { "DAY 1": C.accent3, "DAY 2": C.accent1, "SKIP": C.accent4, "REACH ONLY": C.accent2 };
  const fam = [
    ["Classical: vision + compliant search", "Locate, descend under impedance, spiral or tilt search, detect the click from force", "Reliable, explainable, tunable in hours", "Cable pulling off-axis; per-connector tuning", "DAY 1"],
    ["Hybrid: learned reach + scripted contact", "Learned grasp and approach, guarded insert primitive for the last mm", "Industrial and competition default", "The hand-over pose must be good", "DAY 1"],
    ["RL on a controller (residual, HIL-SERL, FORGE)", "Learn a small correction on top of impedance; real-world or sim-to-real", "Highest success rates reported", "Needs resets, a success signal, hours", "DAY 2"],
    ["Imitation / VLA (ACT, diffusion, GR00T, Ï€0)", "Learn the whole task from demos, vision in, actions out", "Long-horizon reach, grasp, routing", "Contact: 'jammed' looks like 'almost in'", "REACH ONLY"],
    ["VLA + force / touch (Tactile-VLA, TaF-VLA)", "Force or tactile tokens fed into the policy", "Where research is going", "Research code, needs tactile sensors", "SKIP"],
  ];
  const frows = [[H("Family"), H("How"), H("Strong at"), H("Breaks on"), H("Our use")]]
    .concat(fam.map((r, i) => r.map((c, j) => ({ text: c, options: { bold: j === 0 || j === 4, color: j === 4 ? use[c] : C.text1, fill: { color: i % 2 ? C.background1 : C.background2 } } }))));
  s.addTable(frows, { x: M, y: 1.4, w: 12.13, colW: [2.75, 3.4, 2.3, 2.38, 1.3], fontSize: 13, color: C.text1, rowH: 0.78, border: { type: "none" }, margin: [4, 8, 4, 8], valign: "middle", objectName: nm("table") });
  txt(s, "Our point: the families stack. Classical insert on Day 1, a learned reach on top, an RL correction on Day 2, each behind the same function signature.", { x: M, y: 6.3, w: 12.13, h: 0.5, fontSize: 14, color: C.text2, italic: true });

  // The last 5 mm
  s = content("Why the last 5 mm is a different problem", "Methods");
  card(s, M, 1.45, 3.9, 2.4, C.background2);
  txt(s, "~1 mm", { x: M + 0.3, y: 1.6, w: 3.4, h: 0.95, fontSize: 44, bold: true, color: C.accent5 });
  txt(s, "Typical error of a fixed overhead camera plus hand-eye calibration", { x: M + 0.3, y: 2.55, w: 3.4, h: 1.2, fontSize: 13, color: C.text2 });
  card(s, M, 4.05, 3.9, 2.6, C.text1);
  txt(s, "0.1â€“0.5 mm", { x: M + 0.3, y: 4.2, w: 3.4, h: 0.95, fontSize: 40, bold: true, color: C.accent2 });
  txt(s, "Typical connector clearance (estimate; measure ours). Vision alone can't close that gap: compliance and search do", { x: M + 0.3, y: 5.15, w: 3.4, h: 1.3, fontSize: 13, color: C.background1 });
  const last = [
    [I.eye, "Jammed looks like almost in", "Same image, different force. Only the F/T signal tells an edge catch from a good start"],
    [I.clock, "Policies react too slowly", "Action chunks at ~15 Hz plus ~0.1 s servo lag: force builds for 100+ ms before any reaction"],
    [I.rotate, "The cable fights back", "Cable weight and bend tilt the connector in the grasp: grip the housing, close to the plug face"],
    [I.stop, "Force is the failure mode", "Pushing harder bends pins or breaks latches: a hard force cap and back-off beat persistence"],
  ];
  last.forEach((st, i) => {
    const y = 1.45 + i * 1.3;
    iconCircle(s, st[0], 4.85, y + 0.1, 0.65, C.accent1);
    txt(s, st[1], { x: 5.7, y, w: 7.0, h: 0.38, fontSize: 16, bold: true });
    txt(s, st[2], { x: 5.7, y: y + 0.4, w: 7.0, h: 0.8, fontSize: 14, color: C.text2 });
  });

  // Evidence
  s = content("What the evidence says", "Methods");
  const ev = [
    ["294/300", "No learned weights", "A top qualifier entry in Intrinsic's 2026 cable-insertion challenge: numpy + OpenCV, three wrist cameras, impedance control. Secondary source", C.accent1, false],
    ["~100%", "RL on top of a controller", "HIL-SERL (Luo et al., 2024): real-world RL with human corrections reached near-perfect insertion after 1â€“2.5 h of training", C.accent2, true],
    ["> Ï€0", "Touch beats vision-only", "Tactile-VLA beat Ï€0 and Ï€0-fast on USB insert-and-extract. Force in the policy is the research direction, not yet practice", C.accent3, false],
  ];
  ev.forEach((d, i) => {
    const x = M + i * 4.1, dark = d[4];
    card(s, x, 1.45, 3.9, 3.5, dark ? C.text1 : C.background2);
    txt(s, d[0], { x: x + 0.3, y: 1.6, w: 3.4, h: 0.95, fontSize: 48, bold: true, color: d[3] });
    txt(s, d[1], { x: x + 0.3, y: 2.55, w: 3.4, h: 0.4, fontSize: 16, bold: true, color: dark ? C.background1 : C.text1 });
    txt(s, d[2], { x: x + 0.3, y: 3.0, w: 3.35, h: 1.85, fontSize: 13, color: dark ? C.background1 : C.text2 });
  });
  card(s, M, 5.2, 12.13, 1.45, C.text1);
  iconCircle(s, I.search, M + 0.3, 5.57, 0.7, C.accent1);
  txt(s, [
    { text: "Read across: ", options: { bold: true, color: C.accent1 } },
    { text: "the winners put force in the loop for contact and use vision or learning to get there. No published head-to-head on cable insertion exists, so we measure our own A/B on the cell.", options: { color: C.background1 } },
  ], { x: M + 1.3, y: 5.2, w: 10.6, h: 1.45, fontSize: 16, valign: "middle" });

  // ======================= Section: NVIDIA pipeline =======================
  section("03", "The NVIDIA pipeline", "NVIDIA pipeline");

  s = content("Our NVIDIA pipeline: what feeds the final system", "NVIDIA pipeline");
  const chains = [
    ["Reach policy", "CORE", C.accent2, C.text1, 1.9, [
      ["Organiser data", "demos + F/T", "Recorded on this task: no teleop marathon"],
      ["Convert", "â†’ LeRobot v2", "modality.json for our arm, cameras, gripper"],
      ["Fine-tune", "GR00T N1.7, H100", "Reach + grasp only: stop 5 mm above"],
      ["A/B test", "vs the baseline", "Same board poses, same insert skill"],
      ["Deploy", "reach() in the loop", "Scripted reach stays as fallback"],
    ]],
    ["Insert correction", "STRETCH", C.accent1, C.background1, 4.08, [
      ["Connector CAD", "socket + plug", "Measured or modelled; tolerance matters"],
      ["Isaac Lab", "Factory / FORGE env", "Force-threshold randomisation, peg-in-hole style"],
      ["Train RL", "L40S, overnight", "Residual on the spiral, not a new controller"],
      ["Sim-to-real", "force-capped trials", "Real attempt log fine-tunes it"],
      ["Deploy", "insert() in the loop", "Only if it beats the script"],
    ]],
  ];
  chains.forEach((ch) => {
    const y = ch[4];
    txt(s, ch[0], { x: M, y: y - 0.48, w: 2.6, h: 0.36, fontSize: 17, bold: true, valign: "middle" });
    pill(s, ch[1], M + 2.55, y - 0.45, 1.9, ch[2], ch[3]);
    ch[5].forEach((st, i) => {
      const x = M + i * 2.47, isLast = i === 4;
      card(s, x, y, 2.25, 1.5, isLast ? C.text1 : C.background2);
      txt(s, st[0], { x: x + 0.15, y: y + 0.12, w: 1.95, h: 0.35, fontSize: 15, bold: true, color: isLast ? C.background1 : C.text1 });
      txt(s, st[1], { x: x + 0.15, y: y + 0.48, w: 1.95, h: 0.3, fontSize: 12, bold: true, color: isLast ? C.accent2 : C.accent3 });
      txt(s, st[2], { x: x + 0.15, y: y + 0.8, w: 1.95, h: 0.65, fontSize: 12, color: isLast ? C.background1 : C.text2 });
      if (!isLast) arrow(s, x + 2.27, y + 0.75, x + 2.45, y + 0.75);
    });
  });
  card(s, M, 5.82, 12.13, 0.88, C.text1);
  iconCircle(s, I.chart, M + 0.25, 5.98, 0.55, C.accent2);
  txt(s, [
    { text: "Why this split: ", options: { bold: true, color: C.accent2 } },
    { text: "the dataset makes GR00T cheap for the reach; contact is where the baseline loses, so that is where we engineer first and learn second.", options: { color: C.background1 } },
  ], { x: M + 1.05, y: 5.82, w: 10.85, h: 0.88, fontSize: 15, valign: "middle" });

  // Tool verdicts
  s = content("Which NVIDIA tools we use, stretch for, or skip", "NVIDIA pipeline");
  const cols = [
    ["USE", C.accent2, C.text1, [
      ["GR00T N1.7 fine-tune", "Reach + grasp on the organisers' dataset; 1â€“3 h on an H100"],
      ["Flora (Rewarder)", "Scores demos 1â€“5 â†’ drop bad ones before fine-tuning"],
      ["Cosmos Transfer", "Re-light the demo videos so the reach survives venue light"],
    ]],
    ["STRETCH", C.accent1, C.background1, [
      ["Isaac Lab Factory / FORGE", "RL insertion correction with force thresholds, sim-to-real"],
      ["Cosmos Reason 2", "Free API: one sentence per failed attempt from video + trace"],
      ["cuRobo v2", "Collision-checked reach around the board and cable"],
    ]],
    ["SKIPPED, AND WHY", C.accent4, C.background1, [
      ["End-to-end VLA insert", "No force in the loop; chunks too slow for contact"],
      ["Deformable cable sim", "Slow and inaccurate; we grip the housing instead"],
      ["Tactile VLAs", "No tactile sensor on the cell; research code"],
      ["FoundationPose", "Needs depth if the cameras are RGB only; fiducial is enough"],
    ]],
  ];
  cols.forEach((c, i) => {
    const x = M + i * 4.1;
    pill(s, c[0], x, 1.45, 2.2, c[1], c[2]);
    c[3].forEach((t, j) => {
      const y = 1.95 + j * 1.15;
      card(s, x, y, 3.9, 1.0);
      txt(s, t[0], { x: x + 0.2, y: y + 0.1, w: 3.5, h: 0.35, fontSize: 15, bold: true });
      txt(s, t[1], { x: x + 0.2, y: y + 0.47, w: 3.5, h: 0.5, fontSize: 12, color: C.text2 });
    });
  });
  txt(s, "Versions as of 12 Dec 2026: GR00T N1.7, Cosmos 3, Isaac Lab 3.0. Check that the Factory / FORGE environments are in our Isaac Lab version before planning on them.", { x: M, y: 6.6, w: 12.13, h: 0.3, fontSize: 11, color: C.text2, italic: true });

  // ======================= Section: Options =======================
  section("04", "Options and stretch goals", "Options");

  s = content("Option 1: how the robot moves", "Options");
  const opts = [
    ["A Â· Scripted", "Fiducial + fixed approach + guarded insert", ["Most reliable, ready first", "Near-zero pipeline score", "Ignores the given dataset"], C.accent4, false, "grey"],
    ["B Â· End-to-end policy", "Fine-tune the baseline or GR00T through contact", ["Maximum pipeline story", "Blind to force in the last mm", "Same failure mode as the baseline"], C.accent3, false, "blue"],
    ["C Â· Learned reach + engineered insert", "Recommended: GR00T to 5 mm above, force-guarded insert", ["Uses the dataset where it works", "Contact handled by force, not pixels", "RL correction as Day 2 stretch"], C.accent2, true, "green"],
  ];
  opts.forEach((o, i) => {
    const x = M + i * 4.1;
    card(s, x, 1.45, 3.9, 4.2, o[4] ? C.text1 : C.background2);
    plug(s, x + 0.3, 1.78, o[5], 0.44);
    txt(s, o[0], { x: x + 0.95, y: 1.7, w: 2.8, h: 0.6, fontSize: 17, bold: true, color: o[4] ? C.background1 : C.text1, valign: "middle" });
    txt(s, o[1], { x: x + 0.3, y: 2.45, w: 3.35, h: 0.7, fontSize: 14, italic: true, color: o[4] ? C.accent4 : C.text2 });
    s.addText(bullets(o[2], 16, o[4] ? C.background1 : C.text1), { x: x + 0.3, y: 3.25, w: 3.35, h: 2.3, isTextBox: true, margin: 0, valign: "top", objectName: nm("t") });
  });
  txt(s, "Rule: reach() and insert() keep one signature each, so a learned version can replace the scripted one. We switch only when its measured success rate on the same board poses beats the script.", { x: M, y: 5.9, w: 12.13, h: 0.7, fontSize: 15, color: C.text2 });

  // Option 2: compliance
  s = content("Option 2: where the compliance comes from", "Options");
  const comp = [
    ["Native impedance / force mode", "The controller yields to force at 500 Hz+. What every top insertion entry used", "Best by far. Only if the cell exposes it", "ASK FIRST", C.accent2, true],
    ["Guarded steps in software", "0.2â€“0.5 mm move_l steps, read the wrench between steps, stop at the threshold", "Works on any API. Slow: a few mm/s", "DAY 1", C.accent3, false],
    ["Passive compliance in the fingers", "Printed flexure or remote-centre insert absorbs ~1 mm and 1â€“2Â° of misalignment", "No code, fast, pairs with either", "DAY 1", C.accent1, false],
  ];
  comp.forEach((c, i) => {
    const x = M + i * 4.1;
    card(s, x, 1.45, 3.9, 3.9, c[5] ? C.text1 : C.background2);
    pill(s, c[3], x + 0.3, 1.7, 1.6, c[4], c[4] === C.accent2 ? C.text1 : C.background1);
    txt(s, c[0], { x: x + 0.3, y: 2.2, w: 3.3, h: 0.75, fontSize: 18, bold: true, color: c[5] ? C.background1 : C.text1 });
    txt(s, c[1], { x: x + 0.3, y: 3.0, w: 3.3, h: 1.2, fontSize: 14, color: c[5] ? C.background1 : C.text2 });
    txt(s, c[2], { x: x + 0.3, y: 4.3, w: 3.3, h: 0.9, fontSize: 14, bold: true, color: c[5] ? C.accent2 : C.text1 });
  });
  card(s, M, 5.6, 12.13, 1.1, C.background2);
  iconCircle(s, I.print, M + 0.3, 5.8, 0.7, C.accent1);
  txt(s, [
    { text: "Our default: ", options: { bold: true } },
    { text: "printed flexure fingertips + guarded steps work on any cell. If the organisers expose an impedance mode, we switch to it and keep the flexure." },
  ], { x: M + 1.3, y: 5.6, w: 10.6, h: 1.1, fontSize: 15, valign: "middle" });

  // Option 3: search strategies
  s = content("Option 3: how to find the hole", "Options");
  const srch = [
    ["Straight push", "Align, descend, hope", "Large chamfers, generous clearance", "Any offset over the chamfer: jams", "SKIP"],
    ["Spiral search", "Light downward force, spiral outward in 0.2â€“0.3 mm steps until Z drops", "Unknown offset up to ~2 mm; the industrial default", "Rotation error; slow with guarded steps", "DAY 1"],
    ["Tilt-and-slide", "Tilt 5â€“10Â°, slide until the edge catches, rotate upright and push", "Tight fits; finds the edge by force", "Needs compliance; more tuning", "DAY 2"],
    ["Learned correction", "RL or residual policy picks the next small move from F/T + image", "Adapts to the cable pulling", "Needs data: our attempt log gives it", "DAY 2"],
  ];
  const srows = [[H("Strategy"), H("How"), H("Strong at"), H("Breaks on"), H("Our use")]]
    .concat(srch.map((r, i) => r.map((c, j) => ({ text: c, options: { bold: j === 0 || j === 4, color: j === 4 ? { "DAY 1": C.accent3, "DAY 2": C.accent1, "SKIP": C.accent4 }[c] : C.text1, fill: { color: i % 2 ? C.background1 : C.background2 } } }))));
  s.addTable(srows, { x: M, y: 1.45, w: 12.13, colW: [2.1, 3.6, 2.85, 2.48, 1.1], fontSize: 13, color: C.text1, rowH: 0.7, border: { type: "none" }, margin: [5, 8, 5, 8], valign: "middle", objectName: nm("table") });
  card(s, M, 5.15, 12.13, 1.15, C.text1);
  iconCircle(s, I.search, M + 0.3, 5.38, 0.65, C.accent1);
  txt(s, [
    { text: "Keyed connectors: ", options: { bold: true, color: C.accent1 } },
    { text: "rotation error is the silent killer of a spiral search. Fix yaw in the grasp (V-groove fingers, width check) before trying a better search.", options: { color: C.background1 } },
  ], { x: M + 1.2, y: 5.15, w: 10.7, h: 1.15, fontSize: 16, valign: "middle" });

  // Option 4: verification Day1/Day2
  s = content("Option 4: knowing it's in: Day 1 works, Day 2 impresses", "Options");
  card(s, M, 1.45, 4.65, 5.2);
  pill(s, "DAY 1 Â· works, explainable", M + 0.3, 1.7, 2.8, C.accent3, C.background1);
  s.addText(nbullets([
    "Depth: tool Z reached the nominal insertion depth Â± 0.5 mm",
    "Force signature: rise, peak, sudden drop = latch click. Thresholds set from the organisers' F/T data",
    "Pull test: retract 1 mm with the gripper closed, force must rise",
    "Then open the gripper and retract",
  ], 15), { x: M + 0.3, y: 2.2, w: 4.1, h: 4.3, isTextBox: true, margin: 0, valign: "top", objectName: nm("t") });
  card(s, M + 4.85, 1.45, 4.65, 5.2, C.text1);
  pill(s, "DAY 2 Â· upgrade", M + 5.15, 1.7, 1.9, C.accent2, C.text1);
  s.addText(nbullets([
    "Click classifier on the F/T trace, trained on the labelled runs in the organisers' dataset",
    "Wrist-camera check that the housing sits flush",
    "Live trace in the UI with the click marked",
    "Measured table: success, false 'in' calls, mean time, peak force vs the baseline",
  ], 15, C.background1), { x: M + 5.15, y: 2.2, w: 4.1, h: 4.3, isTextBox: true, margin: 0, valign: "top", objectName: nm("t") });
  card(s, 10.3, 1.45, 2.43, 5.2, C.background2);
  txt(s, "When in doubt, pull", { x: 10.5, y: 1.65, w: 2.05, h: 0.9, fontSize: 20, bold: true, color: C.accent5 });
  txt(s, "A half-seated connector that looks done fails the demo. A pull test costs one second. Never report 'in' without it.", { x: 10.5, y: 2.65, w: 2.05, h: 3.8, fontSize: 14 });

  // Option 5: data
  s = content("Option 5: where the data comes from", "Options");
  const data = [
    ["Given", "organiser dataset with F/T", "Demos of this task with force ground truth: GR00T reach data and click thresholds for free"],
    ["Every", "attempt we make is labelled", "F/T trace, images, success or failure. A scripted insert produces the data a learned correction needs"],
    ["1000s", "of sim episodes (stretch)", "Isaac Lab FORGE-style insertion with randomised offsets and force thresholds"],
  ];
  data.forEach((d, i) => {
    const x = M + i * 4.1;
    card(s, x, 1.45, 3.9, 3.3, i === 1 ? C.text1 : C.background2);
    txt(s, d[0], { x: x + 0.3, y: 1.6, w: 3.4, h: 0.95, fontSize: 48, bold: true, color: i === 1 ? C.accent2 : C.accent1 });
    txt(s, d[1], { x: x + 0.3, y: 2.55, w: 3.4, h: 0.4, fontSize: 16, bold: true, color: i === 1 ? C.background1 : C.text1 });
    txt(s, d[2], { x: x + 0.3, y: 3.0, w: 3.35, h: 1.65, fontSize: 13, color: i === 1 ? C.background1 : C.text2 });
  });
  s.addText(bullets([
    [{ text: "Teleop is weak for contact: ", options: { bold: true } }, { text: "a SpaceMouse operator can't feel the jam either. Record reach demos only if the given dataset is thin." }],
    [{ text: "Measure it: ", options: { bold: true } }, { text: "A/B baseline vs baseline + insert vs GR00T + insert on the same board poses." }],
    [{ text: "Log it: ", options: { bold: true } }, { text: "every attempt as JSONL + F/T + images, so run quality is a number we can show." }],
  ], 14), { x: M, y: 5.0, w: 12.13, h: 1.8, isTextBox: true, margin: 0, valign: "top", objectName: nm("t") });

  // Stretch
  s = content("Stretch goals and creativity", "Options");
  const stretch = [
    [I.eye, "Judge-moved board", "A judge shifts or rotates the board; fiducial + wrist camera re-locate and it still inserts", "STRETCH", C.accent1],
    [I.rotate, "Cable disturbance", "A judge tugs the cable mid-reach; the grasp check and search absorb it", "STRETCH", C.accent1],
    [I.wave, "Live force story", "The UI draws the F/T trace and marks contact, search and click as they happen", "CREATIVITY", C.accent2],
    [I.robot, "Jam recovery", "Force rises with no Z progress â†’ back off, re-zero, re-search; 3 strikes â†’ regrasp", "RUN QUALITY", C.accent3],
    [I.brain, "Learned correction", "HIL-SERL or residual RL on top of the spiral, trained on our own attempt log", "PIPELINE", C.accent2],
    [I.chat, "Explained failures", "Cosmos Reason turns a failed attempt's video + trace into one sentence in the log", "CREATIVITY", C.accent2],
  ];
  stretch.forEach((st, i) => {
    const col = i % 3, row = Math.floor(i / 3);
    const x = M + col * 4.1, y = 1.45 + row * 2.65;
    card(s, x, y, 3.9, 2.45);
    iconCircle(s, st[0], x + 0.25, y + 0.25, 0.6, st[4]);
    pill(s, st[3], x + 2.35, y + 0.4, 1.35, st[4], st[4] === C.accent2 ? C.text1 : C.background1);
    txt(s, st[1], { x: x + 0.25, y: y + 1.0, w: 3.45, h: 0.4, fontSize: 16, bold: true });
    txt(s, st[2], { x: x + 0.25, y: y + 1.4, w: 3.45, h: 1.0, fontSize: 13, color: C.text2 });
  });

  // Demo
  s = content("Our 10-minute demo, designed by us", "Options");
  const demo = [
    ["0â€“1", "Setup", "UI tour: start, stop, live F/T trace, wrist camera, attempt history"],
    ["1â€“4", "Run 1: reasonable goal", "Three insertions at the nominal pose; the click shows on the trace each time"],
    ["4â€“6", "Run 2: judge moves the board", "Shifted and rotated board; re-locate and insert without a restart"],
    ["6â€“8", "Run 3: disturbance", "A judge tugs the cable or misplaces the connector; jam recovery live"],
    ["8â€“10", "A/B + numbers", "Baseline vs ours on the same poses: success rate, time, peak force"],
  ];
  demo.forEach((d, i) => {
    const y = 1.45 + i * 1.03;
    card(s, M, y, 12.13, 0.88, i % 2 ? C.background1 : C.background2);
    txt(s, d[0] + " min", { x: M + 0.25, y, w: 1.4, h: 0.88, fontSize: 16, bold: true, color: C.accent1, valign: "middle" });
    txt(s, d[1], { x: M + 1.7, y, w: 3.3, h: 0.88, fontSize: 16, bold: true, valign: "middle" });
    txt(s, d[2], { x: M + 5.1, y, w: 6.85, h: 0.88, fontSize: 14, color: C.text2, valign: "middle" });
  });
  txt(s, "If the rules allow unlimited tries: a failed run restarts from the UI with one click. Three full rehearsals before judging.", { x: M, y: 6.6, w: 12.13, h: 0.35, fontSize: 13, color: C.text2, italic: true });

  // ======================= Section: Plan =======================
  section("05", "Plan and team", "Plan");

  s = content("Build order: the critical path first", "Plan");
  const riskC = { High: C.accent5, Med: C.accent1, Low: C.text2 };
  const order = [
    ["0", "API + F/T smoke test", "Moves, gripper, cameras, wrench rate / noise / drift, compliance mode? Blocks everything", "1â€“3 h", "High"],
    ["1", "Fingertips + fixtures", "Print V-groove fingertips and a flexure insert; fiducial on the board", "2â€“3 h", "Med"],
    ["2", "Walking skeleton", "State machine on stubs + scripted reach to a taught pose", "1â€“2 h", "Low"],
    ["3", "Guarded insert at a known pose", "The critical path: contact threshold, spiral, force cap, click, pull test", "6â€“10 h", "High"],
    ["4", "Localisation", "Fiducial pose â†’ wrist-camera alignment; board moved by Â±20 mm", "3â€“5 h", "Med"],
    ["5", "Reach policy", "In parallel: data conversion â†’ GR00T fine-tune; scripted reach until it wins", "6â€“8 h", "Med"],
    ["6", "Orchestrator, UI, log", "Live trace and attempt log: our run-quality evidence", "4 h", "Low"],
  ];
  const orows = [[H("#"), H("Step"), H("What"), H("Hours"), H("Risk")]]
    .concat(order.map((r, i) => r.map((c, j) => ({ text: c, options: { bold: j === 1 || j === 4, color: j === 4 ? riskC[c] : C.text1, fill: { color: i % 2 ? C.background1 : C.background2 } } }))));
  s.addTable(orows, { x: M, y: 1.4, w: 12.13, colW: [0.45, 3.0, 6.68, 1.0, 1.0], fontSize: 13, color: C.text1, rowH: 0.44, border: { type: "none" }, margin: [3, 8, 3, 8], valign: "middle", objectName: nm("table") });
  card(s, M, 5.55, 12.13, 1.2, C.text1);
  iconCircle(s, I.plug, M + 0.3, 5.8, 0.65, C.accent3);
  txt(s, [
    { text: "Insert first, reach second: ", options: { bold: true, color: C.accent1 } },
    { text: "a hand-taught pose above the socket lets step 3 start at hour 3. The reach policy only has to deliver the connector to where the insert already works.", options: { color: C.background1 } },
  ], { x: M + 1.2, y: 5.55, w: 10.7, h: 1.2, fontSize: 14, valign: "middle" });

  // Work packages
  s = content("Four work packages and a PM", "Plan");
  const wps = [
    ["A Â· Insert + force", "Robotics", "INTERFACE", "insert(pose) â†’ ok, trace, reason; force cap", "Guarded insert + click + pull test at a taught pose", "Tilt search, RL correction, jam recovery", "orange"],
    ["B Â· Perception", "CV", "INTERFACE", "locate() â†’ socket pose; align() â†’ < 0.5 mm", "Fiducial pose, wrist-camera alignment", "Moved board, keypoints without a fiducial", "blue"],
    ["C Â· Reach policy", "Learning", "INTERFACE", "reach(target) â†’ pre-insert pose, grasp ok", "Data converted, scripted reach as fallback", "GR00T fine-tune, A/B vs baseline", "green"],
    ["D Â· Orchestrator + UI", "Software", "INTERFACE", "State machine, attempt log, web UI", "Stub E2E, live F/T trace, start / stop", "Click marker, failure explanations", "black"],
    ["PM", "Project manager", "OWNS", "Organiser questions, interface freeze, print queue", "Run log + metrics sheet, backup video", "Rehearsals, pitch, pipeline self-assessment", "grey"],
  ];
  wps.forEach((r, i) => {
    const x = M + i * 2.45, y = 1.4;
    if (i === 4) s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 2.3, h: 4.55, fill: { color: C.background1 }, line: { color: C.accent4, width: 1 }, rectRadius: 0.08, objectName: nm("pmcard") });
    else card(s, x, y, 2.3, 4.55);
    plug(s, x + 0.2, y + 0.3, r[6], 0.34);
    txt(s, r[0], { x: x + 0.7, y: y + 0.15, w: 1.5, h: 0.65, fontSize: 14, bold: true, valign: "middle" });
    txt(s, r[1], { x: x + 0.2, y: y + 0.85, w: 1.9, h: 0.3, fontSize: 12, color: C.text2, italic: true });
    [[r[2], r[3]], ["DAY 1 DONE", r[4]], ["DAY 2", r[5]]].forEach((b, k) => {
      const by = y + 1.25 + k * 1.1;
      txt(s, b[0], { x: x + 0.2, y: by, w: 1.9, h: 0.25, fontSize: 11, bold: true, color: C.accent1 });
      txt(s, b[1], { x: x + 0.2, y: by + 0.27, w: 1.95, h: 0.8, fontSize: 12, color: C.text1 });
    });
  });
  card(s, M, 6.1, 12.13, 0.7, C.text1);
  txt(s, "Interfaces frozen after the smoke test; everyone builds against stubs. A depends on B's alignment; C only has to reach A's start pose.", { x: M + 0.3, y: 6.1, w: 11.5, h: 0.7, fontSize: 14, color: C.background1, valign: "middle" });

  // Fallback ladder
  s = content("Fallback ladder: always have a demo that works", "Plan");
  const ladder = [
    ["L0", "Skeleton: taught reach + straight push", "E2E runs, dumb", "Gate 1"],
    ["L1", "+ guarded spiral, force cap, click, pull test", "Reasonable goal", "Gate 2"],
    ["L2", "+ localisation, jam recovery, backup video", "Run quality", "Gate 3"],
    ["L3", "+ GR00T reach, A/B vs baseline", "Pipeline", "Gate 4"],
    ["L4", "+ RL correction, moved board, live trace", "Stretch + creativity", "Freeze"],
  ];
  ladder.forEach((l, i) => {
    const y = 6.0 - i * 1.0, x = M + i * 0.5;
    const fill = [C.accent4, C.accent3, C.accent2, C.accent1, C.text1][i];
    const tc = i === 2 ? C.text1 : C.background1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 8.4, h: 0.85, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.08, objectName: nm("rung") });
    txt(s, l[0], { x: x + 0.2, y, w: 0.6, h: 0.85, fontSize: 20, bold: true, color: tc, valign: "middle" });
    txt(s, l[1], { x: x + 0.9, y, w: 4.5, h: 0.85, fontSize: 15, bold: true, color: tc, valign: "middle" });
    txt(s, l[2], { x: x + 5.5, y, w: 1.7, h: 0.85, fontSize: 12, color: tc, valign: "middle" });
    txt(s, l[3], { x: x + 7.2, y, w: 1.15, h: 0.85, fontSize: 12, bold: true, color: tc, valign: "middle" });
  });
  txt(s, "Each rung is committed and tagged in git before the next starts. If a rung is not ready at its gate, we demo the rung below.", { x: 11.3, y: 1.6, w: 1.45, h: 4.2, fontSize: 14, color: C.text2 });

  // ======================= Section: Judge =======================
  section("06", "The judge's questions", "Judge");

  s = content("Judge: what about the insertion going wrong?", "Judge");
  const jq = [
    ["Connector grasped rotated", "V-groove fingers fix yaw; width check after the grasp; wrong width â†’ regrasp"],
    ["Board moved by a judge", "Re-locate from the fiducial every attempt; never cache the socket pose"],
    ["Jammed on the edge", "Force rises with no Z progress â†’ back off 2 mm, re-zero, search again"],
    ["Half-seated, not latched", "No click or failed pull test â†’ not done; retry, never report 'in'"],
    ["Cable pulls it off-axis", "Grip the housing close to the plug face; flexure absorbs the rest"],
    ["Too much force on the board", "Hard cap below the connector's rated insertion force; abort and log"],
    ["F/T drift or noise", "Re-zero in free air before every contact; filter, then threshold"],
    ["No software e-stop", "UI stop acts between steps; one person always at the hardware e-stop"],
  ];
  jq.forEach((q, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = M + col * 6.15, y = 1.45 + row * 1.3;
    card(s, x, y, 5.95, 1.15);
    txt(s, q[0], { x: x + 0.25, y: y + 0.12, w: 5.5, h: 0.4, fontSize: 15, bold: true });
    txt(s, q[1], { x: x + 0.25, y: y + 0.55, w: 5.5, h: 0.55, fontSize: 14, color: C.text2 });
  });

  s = content("Judge: is your pipeline real?", "Judge");
  s.addText(bullets([
    [{ text: "\"Did the NVIDIA tools change the result?\" ", options: { bold: true } }, { text: "A/B on the same board poses: baseline, baseline + our insert, GR00T reach + our insert." }],
    [{ text: "\"Why not one end-to-end policy?\" ", options: { bold: true } }, { text: "The last millimetre is decided by force, and a camera-driven policy at 15 Hz can't feel a jam. We learned where pixels are enough." }],
    [{ text: "\"Isn't the insert just a script?\" ", options: { bold: true } }, { text: "Yes on Day 1, by design: it's what wins in industry. Its attempt log trains the Day 2 correction." }],
    [{ text: "\"What happens in a real factory?\" ", options: { bold: true } }, { text: "New connector = new fingertips + thresholds from 20 attempts, no full retraining." }],
    [{ text: "\"What breaks first?\" ", options: { bold: true } }, { text: "Answer with measured limits: largest board offset, success rate, cycle time, peak force." }],
  ], 15), { x: M, y: 1.45, w: 8.0, h: 5.3, isTextBox: true, margin: 0, valign: "top", objectName: nm("t") });
  card(s, 9.0, 1.45, 3.73, 5.2, C.text1);
  iconCircle(s, I.gavel, 9.3, 1.75, 0.8, C.accent1);
  txt(s, "PM writes the one-page pipeline self-assessment as we go, not on Sunday afternoon.", { x: 9.3, y: 2.8, w: 3.2, h: 3.6, fontSize: 18, bold: true, color: C.background1 });

  s = content("Decisions before we start", "Judge");
  const dec = [
    ["1", "Approach", "Option C: learned reach + engineered insert. Agree?"],
    ["2", "Compliance", "Flexure + guarded steps by default; switch if the cell has impedance"],
    ["3", "Owners", "Names on work packages Aâ€“D and the PM"],
    ["4", "GR00T", "Fine-tune the reach on the given data, or spend that time on reliability"],
    ["5", "Prints", "V-groove fingertips, flexure insert, fiducial mount: first thing"],
    ["6", "Questions", "Organiser questions first: compliance mode and F/T location"],
  ];
  dec.forEach((d, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = M + col * 6.15, y = 1.45 + row * 1.7;
    card(s, x, y, 5.95, 1.5, i === 0 ? C.text1 : C.background2);
    txt(s, d[0], { x: x + 0.25, y: y + 0.15, w: 0.6, h: 1.2, fontSize: 40, bold: true, color: C.accent1, valign: "middle" });
    txt(s, d[1], { x: x + 1.0, y: y + 0.2, w: 4.7, h: 0.4, fontSize: 16, bold: true, color: i === 0 ? C.background1 : C.text1 });
    txt(s, d[2], { x: x + 1.0, y: y + 0.62, w: 4.7, h: 0.8, fontSize: 14, color: i === 0 ? C.background1 : C.text2 });
  });
  txt(s, "Background: _analysis/2026-12-12-c03-research/ in our repo. Sources on the next slide.", { x: M, y: 6.6, w: 12.13, h: 0.3, fontSize: 12, color: C.text2, italic: true });

  s = content("Sources", "Judge");
  s.addText(bullets([
    "Forgis Ã— NVIDIA hackathon post (Open Robotics Discourse, 2 Dec 2026) and Luma event page",
    "Intrinsic AI for Industry Challenge (intrinsic.ai/events/ai-for-industry-challenge); Datameister qualifier write-up",
    "numpy + OpenCV cable-insertion entry, 294.1/300 qualifier (agihunt.info, secondary source)",
    "Luo et al., HIL-SERL: precise and dexterous manipulation via human-in-the-loop RL (2024)",
    "NVIDIA IndustReal, AutoMate, FORGE: sim-to-real insertion in Isaac Lab Factory environments",
    "Tactile-VLA (arXiv 2507.09160); TaF-VLA (2601.20321); PACE (2610.16308); From Reach to Insert (2605.04649)",
    "Learning Physical Interaction: a survey of tactile- and force-aware robot learning (arXiv 2608.07558)",
    "NIST assembly task boards: connector insertion and cable routing benchmarks",
  ], 14), { x: M, y: 1.45, w: 12.13, h: 5.2, isTextBox: true, margin: 0, valign: "top", objectName: nm("t") });

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
