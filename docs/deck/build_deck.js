// Builds docs/deck/C03-inspect-before-you-kit.pptx
// Run: NODE_PATH=<dir with pptxgenjs, react-icons, react, react-dom, sharp> node build_deck.js
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa6");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const OUT = path.join(__dirname, "C03-inspect-before-you-kit.pptx");

const THEME = {
  name: "C03 Kitting",
  headFontFace: "Arial",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2026", lt1: "FFFFFF", dk2: "4A5562", lt2: "F1F3F5",
    accent1: "E8692A", // Forgis orange
    accent2: "76B900", // NVIDIA green
    accent3: "2E6BD6", // terminal block blue
    accent4: "9AA3AD", // terminal block grey
    accent5: "D64541", // reject red
    accent6: "2B3038", // terminal block black
    hlink: "2E6BD6", folHlink: "6B4FBB",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "C03 Inspect before you kit";
pres.author = "Team C03";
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
    { text: { text: "C03 · Inspect before you kit", options: { x: M, y: 6.98, w: 6, h: 0.3, fontSize: 10, color: C.accent4, margin: 0 } } },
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

function card(slide, x, y, w, h, fill = C.background2) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.08, objectName: nm("card") });
}
// terminal-block chip: the deck's motif
function chip(slide, x, y, colorKey, h = 0.42, w = 0.17) {
  const map = { grey: C.accent4, black: C.accent6, blue: C.accent3, orange: C.accent1, green: C.accent2, red: C.accent5 };
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: map[colorKey] }, line: { color: map[colorKey], width: 0 }, rectRadius: 0.03, objectName: nm("chip") });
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
function iconCircle(slide, data, x, y, d = 0.6, fill = C.text1) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: nm("iconbg") });
  slide.addImage({ data, x: x + d * 0.22, y: y + d * 0.22, w: d * 0.56, h: d * 0.56, objectName: nm("icon") });
}
function content(title, section) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
function section(num, title, sectionName) {
  pres.addSection({ title: sectionName });
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: sectionName });
  s.addText(num, { placeholder: "body" });
  s.addText(title, { placeholder: "title" });
  ["grey", "grey", "black", "black", "blue"].forEach((c, i) => chip(s, 0.8 + i * 0.3, 1.5, c, 0.55, 0.2));
  return s;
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
    gamepad: await icon(fa.FaGamepad, "FFFFFF"),
    stop: await icon(fa.FaHand, "FFFFFF"),
    cube: await icon(fa.FaCube, "FFFFFF"),
    gavel: await icon(fa.FaGavel, "FFFFFF"),
    bolt: await icon(fa.FaBolt, "FFFFFF"),
    chat: await icon(fa.FaComments, "FFFFFF"),
    print: await icon(fa.FaPrint, "FFFFFF"),
    chart: await icon(fa.FaChartLine, "FFFFFF"),
    users: await icon(fa.FaUsers, "FFFFFF"),
  };

  // ======================= 1. Title =======================
  pres.addSection({ title: "Brief" });
  let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Brief" });
  s.addText("Inspect before you kit", { placeholder: "title" });
  s.addText("C03 Switchgear kitting with defect rejection · team concept, options and plan\nForgis × NVIDIA robot hackathon · 12–13 December 2026", { placeholder: "body" });
  ["grey", "grey", "black", "black", "blue"].forEach((c, i) => chip(s, 0.8 + i * 0.36, 1.05, c, 0.75, 0.24));
  chip(s, 0.8 + 5 * 0.36 + 0.3, 1.05, "red", 0.75, 0.24);
  txt(s, "5 in the kit, defects out", { x: 3.6, y: 1.25, w: 5, h: 0.4, fontSize: 14, color: C.accent4, valign: "middle" });
  s.addNotes("Goal of this session: agree on one concept, the MVP, which options we pursue, and who owns what before the clock runs.");

  function nbullets(items, size = 14, color = C.text1) {
    return items.map((t, i) => ({ text: t, options: { fontSize: size, color, bullet: { type: "number", indent: 18 }, paraSpaceAfter: 10, breakLine: i < items.length - 1 } }));
  }
  function verdictPill(slide, v, x, y, w = 1.45) {
    const map = { "DO": [C.accent2, C.text1], "DO LITE": [C.accent2, C.text1], "STRETCH": [C.accent1, C.background1], "SKIP": [C.accent4, C.background1], "DAY 1": [C.accent3, C.background1], "DAY 2": [C.accent2, C.text1], "LATER": [C.accent4, C.background1] };
    pill(slide, v, x, y, w, map[v][0], map[v][1]);
  }

  // ======================= 2. Challenge =======================
  s = content("The challenge on one page", "Brief");
  card(s, M, 1.45, 7.6, 5.25);
  txt(s, "The task", { x: M + 0.3, y: 1.65, w: 7, h: 0.4, fontSize: 20, bold: true });
  chip(s, M + 0.3, 2.25, "grey"); chip(s, M + 0.52, 2.25, "black"); chip(s, M + 0.74, 2.25, "blue");
  txt(s, [{ text: "Kit: ", options: { bold: true } }, { text: "exactly five blocks in the kit bin, colours as instructed (e.g. 2 grey, 2 black, 1 blue)" }], { x: M + 1.15, y: 2.2, w: 6.2, h: 0.6, fontSize: 15 });
  chip(s, M + 0.3, 3.05, "red");
  txt(s, [{ text: "Defects: ", options: { bold: true } }, { text: "every defective block we pick goes into the reject bin" }], { x: M + 1.15, y: 3.0, w: 6.2, h: 0.6, fontSize: 15 });
  txt(s, "Three bins: source (cluttered) → kit bin, reject bin", { x: M + 0.3, y: 3.85, w: 7, h: 0.35, fontSize: 14, color: C.text2 });
  txt(s, "Demo rules", { x: M + 0.3, y: 4.45, w: 7, h: 0.4, fontSize: 20, bold: true });
  s.addText(bullets([
    "10 minutes per team, live, fully autonomous, unlimited tries",
    "We choose the content: we design the scenario",
    "Final: best team per challenge demos again",
  ], 15), { x: M + 0.3, y: 4.95, w: 7, h: 1.6, isTextBox: true, margin: 0, valign: "top", objectName: nm("t") });

  card(s, 8.55, 1.45, 4.18, 2.45, C.text1);
  txt(s, "REASONABLE GOAL", { x: 8.85, y: 1.65, w: 3.6, h: 0.3, fontSize: 12, bold: true, color: C.accent2 });
  txt(s, "A correct kit of five, with no defective item in it", { x: 8.85, y: 2.05, w: 3.6, h: 1.6, fontSize: 20, bold: true, color: C.background1 });
  card(s, 8.55, 4.1, 4.18, 2.6, C.accent1);
  txt(s, "STRETCH GOAL", { x: 8.85, y: 4.3, w: 3.6, h: 0.3, fontSize: 12, bold: true, color: C.text1 });
  txt(s, "New kit instructions, and/or rejecting a defect it has never seen", { x: 8.85, y: 4.7, w: 3.6, h: 1.8, fontSize: 20, bold: true, color: C.background1 });

  // ======================= 3. Scoring =======================
  s = content("How we are scored, and what it means for us", "Brief");
  const crit = [
    ["Demonstration", "Best result, tries and successes", "Hit the reasonable goal reliably, then show both stretch goals live"],
    ["Run quality", "Smooth, fast, consistent, recovers", "Log every cycle; recovery built into every skill; measured success rate"],
    ["Pipeline", "NVIDIA tools that feed the final policy", "Replicator-trained picking detector, Isaac Sim twin, cuRobo"],
    ["UI", "Easy to start, stop and monitor", "One web page: instruction, start/stop, live kit, inspection cards, twin"],
    ["Creativity", "Anything beyond the brief", "Job-card instructions, defect heatmaps, judge-made defects"],
  ];
  const rows = [[
    { text: "Criterion", options: { bold: true, color: C.background1, fill: { color: C.text1 } } },
    { text: "Judges look for", options: { bold: true, color: C.background1, fill: { color: C.text1 } } },
    { text: "Our answer", options: { bold: true, color: C.background1, fill: { color: C.text1 } } },
  ]].concat(crit.map((r, i) => r.map((c, j) => ({ text: c, options: { bold: j === 0, fill: { color: i % 2 ? C.background1 : C.background2 } } }))));
  s.addTable(rows, { x: M, y: 1.45, w: 12.13, colW: [2.2, 4.0, 5.93], fontSize: 14, color: C.text1, rowH: 0.52, border: { type: "none" }, margin: [4, 8, 4, 8], valign: "middle", objectName: nm("table") });
  card(s, M, 5.0, 12.13, 1.6, C.text1);
  iconCircle(s, I.bolt, M + 0.3, 5.45, 0.7, C.accent1);
  txt(s, [
    { text: "Pipeline only counts NVIDIA tools that feed the final system. ", options: { bold: true, color: C.background1 } },
    { text: "A purely scripted robot loses a whole criterion; a GR00T policy in 32 hours is our riskiest bet. So: engineered skills where it must not fail, sim-trained perception where it scores. We confirm with the organisers at 09:00 that this counts.", options: { color: C.background1 } },
  ], { x: M + 1.3, y: 5.2, w: 10.6, h: 1.25, fontSize: 15, valign: "middle" });

  // ======================= 4. Cell facts =======================
  s = content("What the cell really gives us (cell-api source)", "Brief");
  const facts = [
    [I.cam, "RGB only, no depth", "JPEG frames pulled one at a time. Rules out nvblox", C.accent5],
    [I.ruler, "Gripper width, no gripper force", "gripper_move(width, force) returns width and holding: a free gauge", C.accent2],
    [I.gauge, "Servo capped at 0.5 rad/s", "Joint targets only, ≤0.1 rad from current, ~0.1 s lag", C.accent1],
    [I.film, "Recordings are MCAP, not LeRobot", "Only matters for GR00T, now a Sunday stretch", C.accent4],
    [I.gamepad, "Teleop: SpaceMouse or DualShock", "Plugged into the cell PC: handy to jog to the bin floor for calibration", C.accent3],
    [I.stop, "No software e-stop", "Blocking moves can't be cancelled; stop() acts after the current move", C.accent5],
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
    { text: "Ask the organisers at 09:00: ", options: { bold: true } },
    { text: "may we add cameras, lights, nests, fingertips · defect spec and smallest size · is cell-api confirmed on the 850 / WSG 50 · cell hours overnight · does Replicator-trained perception count for Pipeline" },
  ], { x: M, y: 5.05, w: 12.13, h: 1.0, fontSize: 14, color: C.text1 });
  txt(s, "Tested by the author only on UR12e cells: the UFactory 850 and WSG 50 are not mentioned anywhere. The API smoke test comes before anything else.", { x: M, y: 6.1, w: 12.13, h: 0.6, fontSize: 12, color: C.text2, italic: true });

  // ======================= Section: Concept =======================
  section("01", "Main concept", "Concept");

  // Big idea
  s = content("Big idea: inspect every block before the kit", "Concept");
  txt(s, "Agents orchestrate, controllers execute. The same split NVIDIA showed for agentic robotics.", { x: M, y: 1.3, w: 12.13, h: 0.45, fontSize: 16, color: C.text2, italic: true });
  const pillars = [
    [I.eye, "LOOK", "Overhead camera + Replicator-trained detector. Only blocks with a complete silhouette (nothing on top) of a colour the kit still needs", C.accent3],
    [I.search, "INSPECT", "Block goes to a printed nest with a backlight: golden silhouette, width gauge, colour. AnomalyDINO and both faces on Day 2", C.accent1],
    [I.brain, "DECIDE", "Agent keeps the kit state and the spare count, applies 'when in doubt, reject', and refuses impossible kits before moving", C.accent2],
    [I.robot, "ACT", "Engineered pick and place, every move checked by cuRobo and mirrored in a live Isaac Sim twin. GR00T only as a Sunday stretch", C.text1],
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
  function box(slide, x, y, w, h, title, sub, fill, tcolor = C.background1) {
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 }, rectRadius: 0.08, objectName: nm("box") });
    txt(slide, title, { x: x + 0.15, y: y + 0.1, w: w - 0.3, h: 0.35, fontSize: 14, bold: true, color: tcolor });
    if (sub) txt(slide, sub, { x: x + 0.15, y: y + 0.45, w: w - 0.3, h: h - 0.5, fontSize: 12, color: tcolor });
  }
  function arrow(slide, x1, y1, x2, y2) {
    slide.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001, flipH: x2 < x1, flipV: y2 < y1, line: { color: HEX.dk2, width: 1.5, endArrowType: "triangle" }, objectName: nm("arrow") });
  }
  box(s, M, 1.45, 3.2, 1.25, "Web UI", "Instruction (form, text, job card), start / stop, live kit, Isaac Sim twin", C.accent1);
  box(s, 4.35, 1.45, 4.6, 1.25, "Orchestrator agent", "Kit state machine + instruction parser; logs every cycle as JSONL + images", C.text1);
  box(s, 9.55, 1.45, 3.18, 1.25, "Safety layer", "Workspace limits, timeouts, stop(), hardware e-stop person", C.accent5);
  arrow(s, 3.8, 2.07, 4.35, 2.07);
  arrow(s, 8.95, 2.07, 9.55, 2.07);
  box(s, M, 3.25, 3.85, 1.6, "Perception (overhead)", "Replicator-trained YOLO-seg + LAB colour → complete-silhouette blocks with xy, yaw", C.accent3);
  box(s, 4.7, 3.25, 3.85, 1.6, "Inspection nest", "Backlight: silhouette XOR, width gauge, colour → AnomalyDINO heatmap on Day 2", C.accent1);
  box(s, 8.8, 3.25, 3.93, 1.6, "Skills", "pick, place, goto: engineered moves, each checked by cuRobo and shown in the twin", C.accent2, C.text1);
  arrow(s, 6.65, 2.7, 2.5, 3.25); arrow(s, 6.65, 2.7, 6.65, 3.25); arrow(s, 6.65, 2.7, 10.75, 3.25);
  box(s, M, 5.4, 12.13, 1.25, "cell-api → Jetson gateway → UFactory 850 + Schunk WSG 50 + cameras", "move_j / move_l, gripper_move, image(cam), calibrate(), stop()", C.background2, C.text1);
  arrow(s, 2.5, 4.85, 2.5, 5.4); arrow(s, 6.65, 4.85, 6.65, 5.4); arrow(s, 10.75, 4.85, 10.75, 5.4);

  // Per-block loop
  s = content("The per-block loop", "Concept");
  const steps = [
    ["1", "Scan", "Overhead image → detector → blocks with a complete silhouette"],
    ["2", "Choose", "Colour still needed, ≥ 15 mm from a wall. Nothing pickable → stir"],
    ["3", "Pick", "Z = bin floor + part height, cuRobo check, read the width"],
    ["4", "Inspect", "Nest + backlight: silhouette, width, colour; anomaly on Day 2"],
    ["5", "Decide", "OK → kit · defect or unsure → reject · wrong colour → back"],
    ["6", "Place + verify", "Place, re-count kit from overhead, update UI"],
  ];
  steps.forEach((st, i) => {
    const x = M + i * 2.04;
    card(s, x, 1.6, 1.86, 2.9, i === 4 ? C.text1 : C.background2);
    const dark = i === 4;
    txt(s, st[0], { x: x + 0.2, y: 1.75, w: 1.4, h: 0.6, fontSize: 30, bold: true, color: dark ? C.accent2 : C.accent1 });
    txt(s, st[1], { x: x + 0.2, y: 2.4, w: 1.55, h: 0.45, fontSize: 16, bold: true, color: dark ? C.background1 : C.text1 });
    txt(s, st[2], { x: x + 0.2, y: 2.9, w: 1.55, h: 1.5, fontSize: 14, color: dark ? C.background1 : C.text2 });
  });
  txt(s, "Loop until the kit matches the instruction, then a final overhead check of both bins.", { x: M, y: 4.9, w: 12.13, h: 0.45, fontSize: 18, bold: true });
  txt(s, "Every cycle logs an event (images, scores, decision, time). That log is our run-quality evidence: \"47 runs, 41 perfect\", not adjectives.", { x: M, y: 5.45, w: 12.13, h: 0.7, fontSize: 15, color: C.text2 });

  // Core features
  s = content("Core features: the MVP for Saturday evening", "Concept");
  const core = [
    ["Cell bring-up", "API smoke test by 11:00, ArUco pixel → table calibration, bin-floor Z by jogging"],
    ["Colour perception", "Classical HSV / LAB + footprint check first; white-balance card in view"],
    ["Sparse-bin picking", "Complete silhouettes only, Z = floor + part height, thin printed fingertips"],
    ["Inspection nest v1", "Printed nest + backlight + camera at ~200 mm field of view"],
    ["Defect gates", "Silhouette XOR vs golden mask, width ±0.5 mm, LAB colour"],
    ["Kit logic", "Instruction form → counts; refuse impossible kits; kit / reject / return"],
    ["UI v1", "Start, stop, instruction box, live camera, kit progress"],
    ["Run log", "Every cycle as JSONL + images; first full run recorded as backup video"],
  ];
  core.forEach((c, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = M + col * 6.15, y = 1.45 + row * 1.32;
    card(s, x, y, 5.95, 1.15);
    chip(s, x + 0.25, y + 0.35, ["grey", "black", "blue", "grey", "red", "black", "orange", "blue"][i]);
    txt(s, c[0], { x: x + 0.65, y: y + 0.15, w: 5.1, h: 0.38, fontSize: 15, bold: true });
    txt(s, c[1], { x: x + 0.65, y: y + 0.55, w: 5.1, h: 0.55, fontSize: 13, color: C.text2 });
  });

  // ======================= Section: NVIDIA pipeline =======================
  section("02", "The NVIDIA pipeline", "NVIDIA pipeline");

  // Pipeline: two chains
  s = content("Our NVIDIA pipeline: what feeds the final system", "NVIDIA pipeline");
  const chains = [
    ["Picking detector", "CORE", C.accent2, C.text1, 1.9, [
      ["Block CAD", "our STLs", "We print the blocks, so we own the geometry"],
      ["Replicator SDG", "Isaac Sim 6.2", "Random clutter, pose, colour, light → masks + labels"],
      ["Train detector", "YOLO-seg, cloud GPU", "Synthetic + ~100 real labelled frames"],
      ["A/B test", "G4 · Sun 08:00", "vs the classical detector on 50 real frames"],
      ["Deploy", "detect() in the loop", "Picks only complete silhouettes"],
    ]],
    ["Defect threshold", "CORE + STRETCH", C.accent1, C.background1, 4.08, [
      ["Printed defects", "1 h of CAD", "Chipped, cracked, missing feature, warped"],
      ["Multiply", "CutPaste · AnomalyGen", "AnomalyGen (Cosmos 3) is the stretch part"],
      ["Calibrate", "AnomalyDINO threshold", "One-class: it learns from good blocks only"],
      ["Measure", "FA / FR table", "Held-out defects: a slide for the judges"],
      ["Deploy", "inspect() in the loop", "When in doubt, reject"],
    ]],
  ];
  chains.forEach((ch) => {
    const y = ch[4];
    txt(s, ch[0], { x: M, y: y - 0.48, w: 2.6, h: 0.36, fontSize: 17, bold: true, valign: "middle" });
    pill(s, ch[1], M + 2.55, y - 0.45, 1.9, ch[2], ch[3]);
    ch[5].forEach((st, i) => {
      const x = M + i * 2.47, last = i === 4;
      card(s, x, y, 2.25, 1.5, last ? C.text1 : C.background2);
      txt(s, st[0], { x: x + 0.15, y: y + 0.12, w: 1.95, h: 0.35, fontSize: 15, bold: true, color: last ? C.background1 : C.text1 });
      txt(s, st[1], { x: x + 0.15, y: y + 0.48, w: 1.95, h: 0.3, fontSize: 12, bold: true, color: last ? C.accent2 : C.accent3 });
      txt(s, st[2], { x: x + 0.15, y: y + 0.8, w: 1.95, h: 0.65, fontSize: 12, color: last ? C.background1 : C.text2 });
      if (!last) arrow(s, x + 2.27, y + 0.75, x + 2.45, y + 0.75);
    });
  });
  card(s, M, 5.82, 12.13, 0.88, C.text1);
  iconCircle(s, I.cube, M + 0.25, 5.98, 0.55, C.accent2);
  txt(s, [
    { text: "Realtime: ", options: { bold: true, color: C.accent2 } },
    { text: "the Isaac Sim twin mirrors joints and detected blocks in our UI, and cuRobo checks every move before the arm runs it.", options: { color: C.background1 } },
  ], { x: M + 1.05, y: 5.82, w: 10.85, h: 0.88, fontSize: 15, valign: "middle" });

  // Real2sim
  s = content("Real2sim: what runs live, what runs before", "NVIDIA pipeline");
  const r2s = [
    ["REALTIME · during the demo", [
      ["Live digital twin", "Isaac Sim mirrors joints (~10 Hz) and detected blocks, inside our UI", "5–7 h", "DO"],
      ["cuRobo pre-check", "Collision check of every move against cuboid bins; ghost arm in the twin", "+3–4 h", "DO LITE"],
      ["Cosmos Reason second opinion", "Explains each reject in words, never decides (1–3 s, can hallucinate)", "2–3 h", "STRETCH"],
      ["Policy in a sim loop", "No value at our scale", "—", "SKIP"],
    ]],
    ["OFFLINE · before the demo", [
      ["Replicator SDG → picking detector", "Clutter from our STLs → labelled masks → YOLO-seg", "6–8 h", "DO"],
      ["CutPaste / NSA anomalies", "Cheap synthetic defects to calibrate the threshold", "1–2 h", "DO"],
      ["AnomalyGen (Cosmos 3)", "Multiplies printed defects; drop it if not installed by Sat 20:00", "5–8 h", "STRETCH"],
      ["NuRec phone scan", "Photoreal backdrop for the twin; feeds nothing", "3–4 h", "STRETCH"],
      ["Sim teleop → AutoData → GR00T", "No 850 / WSG asset, thin-part grasp physics, RGB-only gap", "25–40 h", "SKIP"],
    ]],
  ];
  r2s.forEach((col, c) => {
    const x = M + c * 6.15;
    pill(s, col[0], x, 1.4, 3.2, C.text1, C.background1);
    col[1].forEach((r, j) => {
      const y = 1.9 + j * 0.9;
      card(s, x, y, 5.95, 0.82);
      txt(s, r[0], { x: x + 0.2, y: y + 0.06, w: 4.0, h: 0.3, fontSize: 14, bold: true });
      txt(s, r[1], { x: x + 0.2, y: y + 0.36, w: 4.0, h: 0.42, fontSize: 12, color: C.text2 });
      verdictPill(s, r[3], x + 4.35, y + 0.1);
      txt(s, r[2], { x: x + 4.35, y: y + 0.46, w: 1.45, h: 0.28, fontSize: 12, color: C.text2, align: "center" });
    });
  });
  txt(s, "GPU: Isaac Sim needs RT cores, so no A100 / H100: rent an L40S or RTX PRO 6000. nvblox is out: it needs depth, our cameras are RGB only.", { x: M, y: 6.45, w: 12.13, h: 0.45, fontSize: 12, color: C.text2, italic: true });

  // Tool verdicts
  s = content("Which NVIDIA tools we use, stretch for, or skip", "NVIDIA pipeline");
  const cols = [
    ["USE", C.accent2, C.text1, [
      ["Isaac Sim 6.2 + Replicator", "Synthetic cluttered bins from our STLs → picking detector"],
      ["Isaac Sim live twin", "Joint states + detected blocks, streamed into our UI"],
      ["cuRobo v2", "Collision check of every move; table and bins as cuboids"],
    ]],
    ["STRETCH", C.accent1, C.background1, [
      ["AnomalyGen", "Cosmos 3 inpainting multiplies our printed defects"],
      ["Cosmos Reason 2", "Free API: free-text kits, a sentence for each reject"],
      ["NuRec", "Phone scan of our cell as the twin's backdrop"],
      ["GR00T N1.7", "Pick skill, only if everything is solid by Sun 12:00"],
    ]],
    ["SKIPPED, AND WHY", C.accent4, C.background1, [
      ["AutoData → GR00T training", "No 850 / WSG sim asset, thin-part physics, 25–40 h"],
      ["Flora", "Labels robot demos, and we no longer record any"],
      ["Cosmos Transfer", "Only pays off with a learned policy"],
      ["nvblox", "Needs depth; our cameras are RGB only"],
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
  txt(s, "Versions as of 12 Dec 2026: Cosmos 3 (Jun), Isaac Sim 6.2 (Oct), Isaac Lab 3.0 (Oct). Ask the organisers at 09:00 whether this counts for Pipeline, or whether they expect a GR00T / Cosmos policy.", { x: M, y: 6.6, w: 12.13, h: 0.3, fontSize: 11, color: C.text2, italic: true });

  // Budget
  s = content("€1000 of GPU: time is our constraint, not money", "NVIDIA pipeline");
  s.addChart(pres.charts.BAR, [{
    name: "EUR", labels: ["Isaac Sim + Replicator (L40S, ~40 h)", "Detector training (H100, ~4 h)", "AnomalyGen (H100, stretch)", "GR00T fine-tune (stretch)", "Reserve"],
    values: [55, 10, 30, 50, 855],
  }], {
    x: M, y: 1.45, w: 7.6, h: 5.2, barDir: "bar", chartColors: [HEX.accent2, HEX.accent2, HEX.accent1, HEX.accent1, HEX.accent4],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "€#,##0", dataLabelFontSize: 12, dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.dk1,
    catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", catAxisLabelColor: HEX.dk1, valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    showLegend: false, catAxisOrientation: "maxMin", objectName: "budget-chart",
  });
  card(s, 8.6, 1.45, 4.13, 2.4, C.text1);
  txt(s, "~€145", { x: 8.9, y: 1.6, w: 3.6, h: 1.0, fontSize: 54, bold: true, color: C.accent2 });
  txt(s, "planned spend at Brev prices (H100 ≈ $2/h, L40S ≈ $1.5/h), stretch included", { x: 8.9, y: 2.65, w: 3.6, h: 0.9, fontSize: 14, color: C.background1 });
  s.addText(bullets([
    "Rent an L40S or RTX PRO 6000: A100 / H100 have no RT cores and can't run Isaac Sim",
    "Replicator renders in ~1 h; detector training runs overnight from 23:00",
    "Cosmos Reason runs free on build.nvidia.com",
  ], 14), { x: 8.6, y: 4.1, w: 4.13, h: 2.5, isTextBox: true, margin: 0, valign: "top", objectName: nm("t") });

  // ======================= Section: Options =======================
  section("03", "Options and stretch goals", "Options");

  // Option 1
  s = content("Option 1: how the robot moves", "Options");
  const opts = [
    ["A · Scripted", "Classical CV + fixed grasp poses + move_l", ["Most reliable, ready first", "Near-zero pipeline score", "Brittle to clutter"], C.accent4, false],
    ["B · End-to-end GR00T", "One VLA policy for the whole task", ["Maximum pipeline story", "100+ demos, slow under the 0.5 rad/s cap", "No 850 / WSG sim asset: 25–40 h"], C.accent3, false],
    ["C · Engineered + sim-trained", "Recommended: engineered skills, perception trained on Replicator data", ["Replicator-trained detector", "Every move checked by cuRobo, shown in the twin", "GR00T pick skill: Sunday stretch"], C.accent2, true],
  ];
  opts.forEach((o, i) => {
    const x = M + i * 4.1;
    card(s, x, 1.45, 3.9, 4.2, o[4] ? C.text1 : C.background2);
    chip(s, x + 0.3, 1.75, ["grey", "blue", "green"][i], 0.5, 0.2);
    txt(s, o[0], { x: x + 0.65, y: 1.7, w: 3.1, h: 0.6, fontSize: 17, bold: true, color: o[4] ? C.background1 : C.text1, valign: "middle" });
    txt(s, o[1], { x: x + 0.3, y: 2.45, w: 3.35, h: 0.7, fontSize: 14, italic: true, color: o[4] ? C.accent4 : C.text2 });
    s.addText(bullets(o[2], 16, o[4] ? C.background1 : C.text1), { x: x + 0.3, y: 3.25, w: 3.35, h: 2.3, isTextBox: true, margin: 0, valign: "top", objectName: nm("t") });
  });
  txt(s, "Rule: every skill keeps one function signature, so a GR00T skill could replace the scripted pick on Sunday. We switch only if everything is solid by 12:00 and its measured success rate beats the script.", { x: M, y: 5.9, w: 12.13, h: 0.7, fontSize: 15, color: C.text2 });

  // Option 2: three meanings of reference matching
  s = content("Option 2: \"reference matching\" means three things", "Options");
  const H = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text1 } } });
  const use = { "Skip": C.accent4, "Day 1": C.accent3, "Day 2": C.accent1 };
  const meanings = [
    ["Pixel / template diff", "Align to a golden image, subtract", "Big, high-contrast defects", "Pose shifts, light, print layer lines, JPEG noise; needs < 0.5 mm registration", "Skip"],
    ["Golden silhouette", "Backlit mask, XOR vs golden mask + dimensions", "Chips, missing features, holes, warp. Very robust", "Surface marks, colour, cracks", "Day 1"],
    ["Embedding kNN (AnomalyDINO, PatchCore)", "DINOv2 patch features vs 10–30 good images", "Surface + shape, heatmap, small pose shifts", "Light and background changes; noisy threshold from few samples", "Day 2"],
  ];
  const mrows = [[H("Meaning"), H("How"), H("Strong at"), H("Breaks on"), H("Our use")]].concat(meanings.map((r, i) => r.map((c, j) => ({ text: c, options: { bold: j === 0 || j === 4, color: j === 4 ? use[c] : C.text1, fill: { color: i % 2 ? C.background1 : C.background2 } } }))));
  s.addTable(mrows, { x: M, y: 1.45, w: 12.13, colW: [2.45, 2.7, 2.5, 3.28, 1.2], fontSize: 13, color: C.text1, rowH: 0.68, border: { type: "none" }, margin: [5, 8, 5, 8], valign: "middle", objectName: nm("table") });
  card(s, M, 4.6, 12.13, 1.15, C.text1);
  iconCircle(s, I.search, M + 0.3, 4.85, 0.65, C.accent1);
  txt(s, [
    { text: "Our point 2: ", options: { bold: true, color: C.accent1 } },
    { text: "a golden reference database used three ways (silhouette, width, embedding kNN), at a fixed close-up pose, with a threshold calibrated on printed defects.", options: { color: C.background1 } },
  ], { x: M + 1.2, y: 4.6, w: 10.7, h: 1.15, fontSize: 16, valign: "middle" });
  txt(s, [
    { text: "Design against: ", options: { bold: true } },
    { text: "a free pose changes the image more than a defect does · one view sees ~50% of the surface · black parts show no texture under front light · grey vs black under warm venue light." },
  ], { x: M, y: 5.95, w: 12.13, h: 0.7, fontSize: 14, color: C.text2 });

  // Inspection Day 1 vs Day 2
  s = content("Inspection: Day 1 works, Day 2 impresses", "Options");
  card(s, M, 1.45, 4.65, 5.2);
  pill(s, "DAY 1 · works, explainable", M + 0.3, 1.7, 2.8, C.accent3, C.background1);
  s.addText(nbullets([
    "Printed nest at a fixed spot, backlight (LED panel or a tablet showing white), camera at ~200 mm field",
    "Silhouette → align (minAreaRect + ECC) → XOR vs golden mask per colour → reject if area > 1.5 × the worst of 15 good parts",
    "Gripper-width gauge: outside nominal ±0.5 mm → reject (broken edge, double pick, wrong orientation)",
    "Colour: front-lit crop, LAB distance to per-colour references",
  ], 15), { x: M + 0.3, y: 2.2, w: 4.1, h: 4.3, isTextBox: true, margin: 0, valign: "top", objectName: nm("t") });
  card(s, M + 4.85, 1.45, 4.65, 5.2, C.text1);
  pill(s, "DAY 2 · upgrade", M + 5.15, 1.7, 1.9, C.accent2, C.text1);
  s.addText(nbullets([
    "Robot rotates the wrist 180° in front of the camera: both faces, no extra hardware",
    "AnomalyDINO per colour and face, OR-fused with the silhouette check",
    "Heatmap of every reject in the UI",
    "Measured false-accept / false-reject table on held-out printed defects: a slide for the judges",
  ], 15, C.background1), { x: M + 5.15, y: 2.2, w: 4.1, h: 4.3, isTextBox: true, margin: 0, valign: "top", objectName: nm("t") });
  card(s, 10.3, 1.45, 2.43, 5.2, C.background2);
  txt(s, "When in doubt, reject", { x: 10.5, y: 1.65, w: 2.05, h: 0.9, fontSize: 20, bold: true, color: C.accent5 });
  txt(s, "A false accept fails the kit. A false reject costs one spare part. Bias to reject, and track the spare count per colour.", { x: 10.5, y: 2.65, w: 2.05, h: 3.8, fontSize: 14 });

  // Option 3: station
  s = content("Option 3: a close-up view that sees small defects", "Options");
  card(s, M, 1.45, 3.9, 2.4, C.background2);
  txt(s, "~1.4 px/mm", { x: M + 0.3, y: 1.6, w: 3.4, h: 0.95, fontSize: 44, bold: true, color: C.accent5 });
  txt(s, "Overhead camera, ~700 mm field on 1024 px. A 2 mm defect is ~3 px, gone after JPEG.", { x: M + 0.3, y: 2.55, w: 3.4, h: 1.2, fontSize: 13, color: C.text2 });
  card(s, M, 4.05, 3.9, 2.6, C.text1);
  txt(s, "≥ 5 px/mm", { x: M + 0.3, y: 4.2, w: 3.4, h: 0.95, fontSize: 44, bold: true, color: C.accent2 });
  txt(s, "Close-up at ~200 mm field: a 2 mm defect is 10+ px. A 60 mm macro field would give ~40 px/mm.", { x: M + 0.3, y: 5.15, w: 3.4, h: 1.3, fontSize: 13, color: C.background1 });
  const station = [
    [I.print, "Printed nest", "A fixed pose is mandatory: a free pose changes the image more than a defect does"],
    [I.bolt, "Backlight + front light", "LED panel or a tablet showing white for the silhouette, front light for colour, a shroud against venue light"],
    [I.cam, "Close-up camera", "Our own camera if the organisers allow it, otherwise a cell camera placed for a ~200 mm field"],
    [I.cube, "Both faces (Day 2)", "The robot rotates the wrist 180° in front of the camera: no turntable, no extra hardware"],
  ];
  station.forEach((st, i) => {
    const y = 1.45 + i * 1.3;
    iconCircle(s, st[0], 4.85, y + 0.1, 0.65, C.accent1);
    txt(s, st[1], { x: 5.7, y, w: 7.0, h: 0.38, fontSize: 16, bold: true });
    txt(s, st[2], { x: 5.7, y: y + 0.4, w: 7.0, h: 0.8, fontSize: 14, color: C.text2 });
  });

  // Option 4: data
  s = content("Option 4: where the data comes from", "Options");
  const data = [
    ["~30", "good blocks per colour", "Captured on the nest: golden masks for the silhouette check and the AnomalyDINO memory bank"],
    ["1 h", "of CAD: printed defects", "Chipped, cracked groove, missing feature, warped. Same print settings as the good blocks"],
    ["1000s", "of Replicator frames", "Random clutter, pose, colour and light from our STLs, plus ~100 real labelled frames → YOLO-seg"],
  ];
  data.forEach((d, i) => {
    const x = M + i * 4.1;
    card(s, x, 1.45, 3.9, 3.3, i === 2 ? C.text1 : C.background2);
    txt(s, d[0], { x: x + 0.3, y: 1.6, w: 3.4, h: 0.95, fontSize: 48, bold: true, color: i === 2 ? C.accent2 : C.accent1 });
    txt(s, d[1], { x: x + 0.3, y: 2.55, w: 3.4, h: 0.4, fontSize: 16, bold: true, color: i === 2 ? C.background1 : C.text1 });
    txt(s, d[2], { x: x + 0.3, y: 3.0, w: 3.35, h: 1.65, fontSize: 13, color: i === 2 ? C.background1 : C.text2 });
  });
  s.addText(bullets([
    [{ text: "Synthetic defects calibrate, they don't train: ", options: { bold: true } }, { text: "one-class models learn from good blocks only. CutPaste and AnomalyGen multiply the printed defects to set the threshold and measure recall." }],
    [{ text: "Measure it: ", options: { bold: true } }, { text: "A/B the synthetic-trained detector against the classical one on the same 50 real frames at G4 (Sun 08:00)." }],
    [{ text: "Log it: ", options: { bold: true } }, { text: "every cycle as JSONL + images, so run quality is a number we can show." }],
  ], 14), { x: M, y: 5.0, w: 12.13, h: 1.8, isTextBox: true, margin: 0, valign: "top", objectName: nm("t") });

  // Option 5: instruction levels
  s = content("Option 5: instructions, from a form to a job card", "Options");
  const levels = [
    ["L1", "UI form: grey 2, black 2, blue 1", "None", "DAY 1"],
    ["L5", "Infeasible: \"3 red\", counts ≠ 5, not enough good blue left", "Refuse or ask clearly, before moving", "DAY 1"],
    ["L2", "Free text: \"two grey, two black and a blue\", also in German", "Regex → Cosmos Reason / LLM; check the sum is 5", "DAY 2"],
    ["L3", "Paper job card or QR code in front of the camera: \"Cabinet variant B\"", "OCR / VLM + a tiny BOM table → counts", "DAY 2"],
    ["L4", "Order matters: DIN-rail sequence grey, grey, black, blue, black", "Slot poses in the kit bin, place by index", "LATER"],
    ["L6", "Multi-kit: \"make 3 kits\", resume after a stop", "Persistent kit state from the log", "LATER"],
    ["L7", "Voice command", "Speech-to-text in front of L2", "LATER"],
  ];
  levels.forEach((l, i) => {
    const y = 1.4 + i * 0.7;
    card(s, M, y, 12.13, 0.6, i % 2 ? C.background1 : C.background2);
    txt(s, l[0], { x: M + 0.2, y, w: 0.6, h: 0.6, fontSize: 18, bold: true, color: C.accent1, valign: "middle" });
    txt(s, l[1], { x: M + 0.9, y, w: 5.6, h: 0.6, fontSize: 14, valign: "middle" });
    txt(s, l[2], { x: M + 6.7, y, w: 3.9, h: 0.6, fontSize: 13, color: C.text2, valign: "middle" });
    verdictPill(s, l[3], M + 10.6, y + 0.15, 1.3);
  });
  txt(s, "Best value per hour: L2 + L3. A job card in front of the camera is how a real panel shop works, and a strong creativity point.", { x: M, y: 6.35, w: 12.13, h: 0.45, fontSize: 13, color: C.text2, italic: true });

  // Stretch
  s = content("Stretch goals and creativity", "Options");
  const stretch = [
    [I.chat, "Job-card instructions", "A judge holds up a job card or types a kit; the agent turns it into counts and replans live", "STRETCH", C.accent1],
    [I.search, "Never-seen defects", "A judge damages a block live (pliers, marker, knife); it lands in reject with a heatmap", "STRETCH", C.accent1],
    [I.gavel, "Explained verdicts", "Each reject gets a heatmap and a one-line Cosmos Reason explanation in the UI and QA log", "CREATIVITY", C.accent2],
    [I.robot, "Recovery", "Drop, double pick, wrong colour in kit: detect from width and overhead check, then fix it", "RUN QUALITY", C.accent3],
    [I.film, "AnomalyGen defects", "Cosmos 3 inpainting multiplies our printed defects; threshold and recall come from them", "PIPELINE", C.accent2],
    [I.brain, "GR00T pick skill", "Only if everything is solid by Sun 12:00. Same signature as the scripted pick", "PIPELINE", C.accent2],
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

  // Demo scenario
  s = content("Our 10-minute demo, designed by us", "Options");
  const demo = [
    ["0–1", "Setup", "UI tour: instruction box, start, stop, live cameras and the Isaac Sim twin"],
    ["1–4", "Run 1: reasonable goal", "2 grey · 2 black · 1 blue from a cluttered bin with seeded printed defects"],
    ["4–6", "Run 2: judge's kit", "A judge shows a job card or types a new kit; the agent replans without restart"],
    ["6–8", "Run 3: mystery defect", "A judge damages a block live; it lands in reject with a heatmap"],
    ["8–10", "Disturbance + numbers", "A judge moves a block or adds one to the kit; we fix it. Close on the numbers"],
  ];
  demo.forEach((d, i) => {
    const y = 1.45 + i * 1.03;
    card(s, M, y, 12.13, 0.88, i % 2 ? C.background1 : C.background2);
    txt(s, d[0] + " min", { x: M + 0.25, y, w: 1.4, h: 0.88, fontSize: 16, bold: true, color: C.accent1, valign: "middle" });
    txt(s, d[1], { x: M + 1.7, y, w: 3.3, h: 0.88, fontSize: 16, bold: true, valign: "middle" });
    txt(s, d[2], { x: M + 5.1, y, w: 6.85, h: 0.88, fontSize: 14, color: C.text2, valign: "middle" });
  });
  txt(s, "Unlimited tries: if run 1 fails, we restart from the UI with one click. Three full rehearsals Sunday 15:00–16:30.", { x: M, y: 6.6, w: 12.13, h: 0.35, fontSize: 13, color: C.text2, italic: true });

  // ======================= Section: Plan =======================
  section("04", "Plan and team", "Plan");

  // Build order
  s = content("Build order: the critical path first", "Plan");
  const riskC = { High: C.accent5, Med: C.accent1, Low: C.text2 };
  const order = [
    ["0", "API smoke test", "capabilities(), state(), move, gripper, camera names + FOV, latency. Blocks everything: all hands if broken", "1–3 h", "High"],
    ["1", "Setup + calibration", "ArUco pixel → table, bin-floor Z by jogging; mount camera and light after seeing the FOVs; print nest + fingertips", "2–3 h", "Med"],
    ["2", "Walking skeleton", "State machine with stubs + pick / place at a known pose: E2E runs at 13:00, even if dumb", "1–2 h", "Low"],
    ["3", "Bin picking: sparse → clutter", "The critical path: RGB-only picking of thin parts", "6–10 h", "High"],
    ["4", "Inspection v1 → v2", "In parallel, on captured images; inspect() returns OK until it is ready", "4–6 h", "Med"],
    ["5", "Instructions", "Form + impossible-kit checks first; harder levels on Day 2", "1 h", "Low"],
    ["6", "Orchestrator, UI, log", "The log is our run-quality evidence", "4 h", "Low"],
  ];
  const orows = [[H("#"), H("Step"), H("What"), H("Hours"), H("Risk")]].concat(order.map((r, i) => r.map((c, j) => ({ text: c, options: { bold: j === 1 || j === 4, color: j === 4 ? riskC[c] : C.text1, fill: { color: i % 2 ? C.background1 : C.background2 } } }))));
  s.addTable(orows, { x: M, y: 1.4, w: 12.13, colW: [0.45, 2.85, 6.83, 1.0, 1.0], fontSize: 13, color: C.text1, rowH: 0.44, border: { type: "none" }, margin: [3, 8, 3, 8], valign: "middle", objectName: nm("table") });
  card(s, M, 5.55, 12.13, 1.2, C.text1);
  iconCircle(s, I.eye, M + 0.3, 5.8, 0.65, C.accent3);
  txt(s, [
    { text: "RGB-only picking trick: ", options: { bold: true, color: C.accent1 } },
    { text: "pick only blocks whose silhouette is complete and matches the footprint ±10%, so nothing lies on top. Z = bin floor + part height. Skip blocks within 15 mm of a wall; nothing pickable → stir and re-image.", options: { color: C.background1 } },
  ], { x: M + 1.2, y: 5.55, w: 10.7, h: 1.2, fontSize: 14, valign: "middle" });

  // Gates timeline
  s = content("Gates: Saturday 09:00 to Sunday 17:00", "Plan");
  const days = [
    ["SATURDAY · one complete solution + first demo", 1.4, [
      ["09:00", "Kick-off", "Organiser questions, look at the cell", C.accent4],
      ["11:00", "G0", "API + cameras OK, interfaces frozen", C.accent1],
      ["13:00", "G1", "Isolated part → kit bin; skeleton runs on stubs", C.accent1],
      ["16:00", "G2", "E2E on a sparse bin", C.accent1],
      ["19:00", "G3", "First full run, recorded as backup video", C.accent1],
      ["23:00", "Overnight", "Cloud training starts; sleep in two shifts", C.accent4],
    ]],
    ["SUNDAY · finalise, optimise, rehearse", 4.1, [
      ["08:00", "G4", "Synthetic vs classical detector, A/B", C.accent1],
      ["08–12", "Day 2 features", "AnomalyDINO, job cards, twin", C.accent4],
      ["12:00", "Feature freeze", "Bug fixes only from here", C.accent5],
      ["12–15", "Reliability", "≥ 10 consecutive good runs", C.accent4],
      ["15:00", "Rehearse", "Three full 10-minute runs", C.accent4],
      ["16:30", "Frozen", "Code and light frozen; judging 17:30", C.accent5],
    ]],
  ];
  days.forEach((d) => {
    const y0 = d[1];
    txt(s, d[0], { x: M, y: y0, w: 8, h: 0.35, fontSize: 13, bold: true, color: C.text2 });
    s.addShape(pres.shapes.LINE, { x: M + 0.15, y: y0 + 0.75, w: 12.13 - 0.3, h: 0, line: { color: HEX.accent4, width: 1.5 }, objectName: nm("line") });
    d[2].forEach((m, i) => {
      const cx = M + i * 2.03;
      s.addShape(pres.shapes.OVAL, { x: cx, y: y0 + 0.6, w: 0.3, h: 0.3, fill: { color: m[3] }, line: { color: C.background1, width: 2 }, objectName: nm("dot") });
      txt(s, m[0], { x: cx, y: y0 + 1.0, w: 1.9, h: 0.32, fontSize: 14, bold: true, color: C.text2 });
      txt(s, m[1], { x: cx, y: y0 + 1.32, w: 1.9, h: 0.36, fontSize: 16, bold: true, color: m[3] === C.accent4 ? C.text1 : m[3] });
      txt(s, m[2], { x: cx, y: y0 + 1.7, w: 1.85, h: 0.75, fontSize: 13, color: C.text2 });
    });
  });
  txt(s, "If a gate slips, the team swarms it before anything new starts.", { x: M, y: 6.6, w: 12.13, h: 0.3, fontSize: 12, color: C.text2, italic: true });

  // Work packages
  s = content("Four work packages and a PM", "Plan");
  const wps = [
    ["A · Robot & motion", "Robotics", "INTERFACE", "pick(), place(bin), goto(), stop(), calibrate()", "5/5 isolated picks; sparse-bin picking", "Clutter, stir, recovery, speed; cuRobo check", "grey"],
    ["B · Perception + SDG", "CV 1", "INTERFACE", "detect(img) → parts with colour, xy, yaw, unoccluded", "Classical HSV / LAB + footprint, sparse and cluttered", "Replicator SDG → YOLO-seg, A/B vs classical", "blue"],
    ["C · Inspection", "CV 2", "INTERFACE", "inspect(imgs, colour, width) → ok, score, heatmap, reason", "Nest + light; silhouette, width, colour; printed defects", "AnomalyDINO, both faces, FA / FR table", "red"],
    ["D · Orchestrator, UI, twin", "Software", "INTERFACE", "State machine, parse(text) → counts, web UI", "Stub E2E 13:00, real E2E 16:00; UI + log", "Live Isaac Sim twin, job cards, Cosmos Reason", "black"],
    ["PM", "Project manager", "OWNS", "Organiser questions, interface freeze, print queue", "Run log + metrics sheet, backup video", "Rehearsals, pitch, pipeline self-assessment", "orange"],
  ];
  wps.forEach((r, i) => {
    const x = M + i * 2.45, y = 1.4;
    card(s, x, y, 2.3, 4.55, i === 4 ? C.background1 : C.background2);
    if (i === 4) s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 2.3, h: 4.55, fill: { color: C.background1 }, line: { color: C.accent4, width: 1 }, rectRadius: 0.08, objectName: nm("pmcard") });
    chip(s, x + 0.2, y + 0.2, r[6], 0.55, 0.2);
    txt(s, r[0], { x: x + 0.5, y: y + 0.15, w: 1.7, h: 0.65, fontSize: 14, bold: true, valign: "middle" });
    txt(s, r[1], { x: x + 0.2, y: y + 0.85, w: 1.9, h: 0.3, fontSize: 12, color: C.text2, italic: true });
    [[r[2], r[3]], ["DAY 1 DONE", r[4]], ["DAY 2", r[5]]].forEach((b, k) => {
      const by = y + 1.25 + k * 1.1;
      txt(s, b[0], { x: x + 0.2, y: by, w: 1.9, h: 0.25, fontSize: 11, bold: true, color: C.accent1 });
      txt(s, b[1], { x: x + 0.2, y: by + 0.27, w: 1.95, h: 0.8, fontSize: 12, color: C.text1 });
    });
  });
  card(s, M, 6.1, 12.13, 0.7, C.text1);
  txt(s, "Interfaces frozen at G0 (Sat 11:00); everyone builds against stubs. B and C depend on A's calibration and inspection pose.", { x: M + 0.3, y: 6.1, w: 11.5, h: 0.7, fontSize: 14, color: C.background1, valign: "middle" });

  // Fallback ladder
  s = content("Fallback ladder: always have a demo that works", "Plan");
  const ladder = [
    ["L0", "Walking skeleton on stubs", "E2E runs, dumb", "G1 · Sat 13:00"],
    ["L1", "+ sparse bin, silhouette, width, colour", "Reasonable goal", "G2 · Sat 16:00"],
    ["L2", "+ clutter, recovery, backup video", "Run quality", "G3 · Sat 19:00"],
    ["L3", "+ Replicator detector, twin, cuRobo", "Pipeline", "G4 · Sun 08:00"],
    ["L4", "+ AnomalyDINO, job cards, unseen defects", "Stretch + creativity", "Sun 12:00"],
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
  section("05", "The judge's questions", "Judge");

  // Defect edge cases
  s = content("Judge: what about the defects you did not plan for?", "Judge");
  const jq1 = [
    ["A 2 mm defect", "Overhead it is ~3 px and gone after JPEG. Only the close-up nest view sees it, so every block is inspected. A 1, 2, 3 mm defect ladder measures our real limit."],
    ["A defect on a hidden face", "One view sees ~50% of the surface. Day 2: the wrist rotates 180° in front of the camera. Name any blind spot that remains."],
    ["Black blocks", "Front light shows no texture and hides cracks. The backlit silhouette works for every colour; AnomalyDINO is trained per colour."],
    ["3D-print layer lines", "The model may learn layer lines as 'normal' or as defects. Print good and defective parts with the same settings."],
    ["Grey vs black in bad light", "Own lamp and shroud, white-balance card in view; colour is checked overhead and again in the nest."],
    ["A defect that is only weight", "Missing metal clip: width and vision miss it. A €20 scale in the nest would catch it, or we name it as a known limit."],
  ];
  jq1.forEach((q, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = M + col * 6.15, y = 1.45 + row * 1.75;
    card(s, x, y, 5.95, 1.6);
    chip(s, x + 0.25, y + 0.25, "red", 0.4, 0.16);
    txt(s, q[0], { x: x + 0.6, y: y + 0.18, w: 5.2, h: 0.4, fontSize: 15, bold: true });
    txt(s, q[1], { x: x + 0.6, y: y + 0.6, w: 5.2, h: 0.95, fontSize: 14, color: C.text2 });
  });

  // Run edge cases
  s = content("Judge: what about the run going wrong?", "Judge");
  const jq2 = [
    ["Two blocks in one grasp", "Width ≈ 2× nominal → drop both back, retry"],
    ["Not enough good blocks of a colour", "Track inventory; stop with \"kit impossible: need 1 blue\""],
    ["Block covered or stacked", "Pick only complete silhouettes; nothing pickable → stir"],
    ["Block dropped mid-move", "Width check before place; re-image the source bin"],
    ["Judge moves a block or adds one", "Re-perceive every cycle; never cache the world state"],
    ["Fingers hit the bin floor", "ArUco re-check at startup, thin printed fingertips, skip blocks < 15 mm from a wall"],
    ["Network drop or stale frame", "Frame timestamp check, timeouts, state on disk, resume"],
    ["No software e-stop", "UI stop acts after the current move; one person always at the hardware e-stop"],
  ];
  jq2.forEach((q, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = M + col * 6.15, y = 1.45 + row * 1.3;
    card(s, x, y, 5.95, 1.15);
    txt(s, q[0], { x: x + 0.25, y: y + 0.12, w: 5.5, h: 0.4, fontSize: 15, bold: true });
    txt(s, q[1], { x: x + 0.25, y: y + 0.55, w: 5.5, h: 0.55, fontSize: 14, color: C.text2 });
  });

  // Pipeline claim
  s = content("Judge: is your pipeline real?", "Judge");
  s.addText(bullets([
    [{ text: "\"Did the NVIDIA tools change the result?\" ", options: { bold: true } }, { text: "A/B: Replicator-trained detector vs classical on the same 50 real frames. Printed and AnomalyGen defects give the measured recall." }],
    [{ text: "\"Why no GR00T policy?\" ", options: { bold: true } }, { text: "32 hours, a 0.5 rad/s servo cap, no 850 / WSG sim asset and a zero-false-accept requirement. We trained where it scores and engineered where it must not fail." }],
    [{ text: "\"Is the twin just a show?\" ", options: { bold: true } }, { text: "It shows what the robot believes, and cuRobo checks every move in it before the arm runs it." }],
    [{ text: "\"What happens in a real panel shop?\" ", options: { bold: true } }, { text: "New cabinet variant = new job card, no retraining. New defect = flagged by the one-class model, reviewed, added to the defect library." }],
    [{ text: "\"What breaks first?\" ", options: { bold: true } }, { text: "Answer honestly with our measured limits: smallest defect seen, success rate, cycle time per block." }],
  ], 15), { x: M, y: 1.45, w: 8.0, h: 5.3, isTextBox: true, margin: 0, valign: "top", objectName: nm("t") });
  card(s, 9.0, 1.45, 3.73, 5.2, C.text1);
  iconCircle(s, I.gavel, 9.3, 1.75, 0.8, C.accent1);
  txt(s, "PM writes the one-page pipeline self-assessment as we go, not on Sunday afternoon.", { x: 9.3, y: 2.8, w: 3.2, h: 3.6, fontSize: 18, bold: true, color: C.background1 });

  // Decisions
  s = content("Decisions before we start", "Judge");
  const dec = [
    ["1", "Build order", "API → setup → skeleton → sparse → clutter, inspection in parallel. Agree?"],
    ["2", "GR00T", "Drop to Sunday stretch, pending the organisers' answer on Pipeline"],
    ["3", "Owners", "Names on work packages A–D and the PM"],
    ["4", "Twin", "Build the live Isaac Sim twin (D), or spend that time on reliability"],
    ["5", "Defect set", "Print good blocks plus a defect ladder (1, 2, 3 mm) first thing"],
    ["6", "Questions", "Five organiser questions at 09:00, the Pipeline one first"],
  ];
  dec.forEach((d, i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = M + col * 6.15, y = 1.45 + row * 1.7;
    card(s, x, y, 5.95, 1.5, i === 0 ? C.text1 : C.background2);
    txt(s, d[0], { x: x + 0.25, y: y + 0.15, w: 0.6, h: 1.2, fontSize: 40, bold: true, color: C.accent1, valign: "middle" });
    txt(s, d[1], { x: x + 1.0, y: y + 0.2, w: 4.7, h: 0.4, fontSize: 16, bold: true, color: i === 0 ? C.background1 : C.text1 });
    txt(s, d[2], { x: x + 1.0, y: y + 0.62, w: 4.7, h: 0.8, fontSize: 14, color: i === 0 ? C.background1 : C.text2 });
  });
  txt(s, "Background: _analysis/2026-12-12-c03-research/ and _tasks/2026-12-12-c03-kitting/review/2026-12-12-plan-review.md in our repo.", { x: M, y: 6.6, w: 12.13, h: 0.3, fontSize: 12, color: C.text2, italic: true });

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
