// Builds docs/deck/cable-insertion-team-7.pptx: the 7-slide team version (data: _plans/2026-12-12-cable-insertion-work-packages/wps.json,
// diagrams: that package's notes/diagrams/*.svg from notes/build_diagrams.py). Same theme and helpers as build_cable_deck.js.
// Run: NODE_PATH=<dir with pptxgenjs, react-icons, react, react-dom, sharp> PPTX_SKILL=<pptx skill dir> node build_cable_deck.js
// Same design system as build_deck.js (C03 kitting deck); background in _analysis/2026-12-12-c03-research/.
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa6");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const OUT = path.join(__dirname, "cable-insertion-team-7.pptx");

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
pres.title = "Cable insertion: the plan in 7 slides";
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
    { text: { text: "Cable insertion · the plan in 7 slides", options: { x: M, y: 6.98, w: 6, h: 0.3, fontSize: 10, color: C.accent4, margin: 0 } } },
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


const fs = require("fs");
const PKG = path.join(__dirname, "../../_plans/2026-12-12-cable-insertion-work-packages");
const D = JSON.parse(fs.readFileSync(path.join(PKG, "wps.json"), "utf8"));
async function svgPng(name) {
  const svg = fs.readFileSync(path.join(PKG, "notes/diagrams", name + ".svg"));
  const buf = await sharp(svg, { density: 220 }).png().toBuffer();
  const meta = await sharp(buf).metadata();
  return { data: "image/png;base64," + buf.toString("base64"), ratio: meta.height / meta.width };
}
const SHORT = { P6: "VLA: GR00T train + serve", P8: "Auto scene build (video → USD)", P10: "Failure reasoning: why it fails", P13: "Demos: joystick (+ human videos)", P14: "Agentic repair in sim (ANTS)", P12: "Eval, demo, pitch (PM)" };
const GATE = { "Sat 14:00": "Interfaces frozen", "Sat 18:00": "T0 inserts at the fixed pose", "Sat 20:00": "GR00T training started", "Sun 10:00": "Learned modules A/B tested", "Sun 12:00": "Switch rule decides", "Sun 15:00": "Freeze, rehearse", "Sun 17:00": "Demo" };
const STC = { confirmed: C.accent2, stated: C.accent3, researched: C.accent4, "to get": C.accent5 };

(async () => {
  const I = {
    robot: await icon(fa.FaRobot, "FFFFFF"), wave: await icon(fa.FaWaveSquare, "FFFFFF"), cam: await icon(fa.FaCamera, "FFFFFF"),
    chip: await icon(fa.FaMicrochip, "FFFFFF"), code: await icon(fa.FaCode, "FFFFFF"), plug: await icon(fa.FaPlug, "FFFFFF"),
    gavel: await icon(fa.FaGavel, "FFFFFF"), clock: await icon(fa.FaClock, "FFFFFF"),
  };
  const P = { pipeline: await svgPng("pipeline"), routes: await svgPng("routes"), control: await svgPng("control") };

  // 1. Title
  pres.addSection({ title: "Plan" });
  let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Plan" });
  s.addText("Cable insertion: learn the reach, engineer the click, repair in sim", { placeholder: "title" });
  s.addText("The plan in 7 slides: what we have, the modules, the tracks, the pipeline, two routes, control · Forgis × NVIDIA, 12–13 Dec 2026", { placeholder: "body" });
  ["grey", "orange", "blue"].forEach((c, i) => plug(s, 0.8 + i * 0.7, 1.05, c, 0.6));
  socket(s, 0.8 + 3 * 0.7 + 0.15, 1.05, "green", 0.6);
  const facts = ["Board fixed", "Tolerance ~1 mm", "No F/T sensor: wrench estimated from currents", "Wrist + context camera", "Day 1 fixed plug · stretch moved plug"];
  let fx = 0.8, fy = 5.3;
  facts.forEach((f) => { const w = 0.4 + f.length * 0.085; if (fx + w > 12.5) { fx = 0.8; fy += 0.42; } pill(s, f, fx, fy, w, C.accent1, C.background1); fx += w + 0.15; });
  txt(s, "Today we pick a track and name an owner per work package.", { x: 0.8, y: fy + 0.6, w: 11.7, h: 0.4, fontSize: 16, color: C.accent4 });

  // 2. Given
  s = content("Given: what we have to work with", "Plan");
  const cats = [["Robot and cell", I.robot, ["Robot and cell"]], ["Force / torque", I.wave, ["Force / torque"]], ["Cameras", I.cam, ["Cameras"]],
    ["Compute", I.chip, ["Compute"]], ["Software", I.code, ["Software"]], ["Task and kit", I.plug, ["Task", "Kit"]]];
  cats.forEach((c, i) => {
    const col = i % 3, row = Math.floor(i / 3), x = M + col * 4.1, y = 1.35 + row * 2.62;
    card(s, x, y, 3.9, 2.45);
    iconCircle(s, c[1], x + 0.2, y + 0.18, 0.5, C.text1);
    txt(s, c[0], { x: x + 0.85, y: y + 0.2, w: 2.9, h: 0.45, fontSize: 16, bold: true, valign: "middle" });
    D.given.filter((g) => c[2].includes(g.cat)).slice(0, 6).forEach((g, j) => {
      const yy = y + 0.8 + j * 0.27;
      s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: yy + 0.07, w: 0.12, h: 0.12, fill: { color: STC[g.status] }, line: { color: STC[g.status], width: 0 }, objectName: nm("dot") });
      txt(s, g.item.replace(/ \(.*\)$/, ""), { x: x + 0.47, y: yy, w: 3.35, h: 0.27, fontSize: 11.5 });
    });
  });
  const leg = [["confirmed", "seen on the cell or in the organisers' code"], ["stated", "organisers or team"], ["researched", "docs, not tried"], ["to get", "we still need it"]];
  let lx = M;
  leg.forEach((l) => { const lw = 0.5 + (l[0].length + l[1].length) * 0.078; s.addShape(pres.shapes.OVAL, { x: lx, y: 6.67, w: 0.13, h: 0.13, fill: { color: STC[l[0]] }, line: { color: STC[l[0]], width: 0 }, objectName: nm("dot") }); txt(s, l[0] + ": " + l[1], { x: lx + 0.2, y: 6.6, w: lw, h: 0.27, fontSize: 11, color: C.text2 }); lx += lw + 0.25; });

  // 3. Modules
  s = content("Modular: every package fills a slot with a fixed signature", "Plan");
  const groups = [...new Set(D.wps.map((w) => w.group))];
  const gcol = { Foundation: C.accent4, Engineered: C.accent3, Learning: C.accent2, Sim: C.accent1, Product: C.text1 };
  groups.forEach((g, i) => {
    const x = M + i * 2.45;
    pill(s, g, x, 1.35, 2.3, gcol[g], g === "Learning" ? C.text1 : C.background1);
    D.wps.filter((w) => w.group === g).forEach((w, j) => {
      const y = 1.8 + j * 1.0;
      card(s, x, y, 2.3, 0.88);
      txt(s, w.id, { x: x + 0.12, y: y + 0.08, w: 0.6, h: 0.3, fontSize: 14, bold: true, color: C.accent1 });
      txt(s, "slot: " + w.slots.join(", "), { x: x + 0.75, y: y + 0.1, w: 1.45, h: 0.28, fontSize: 10, color: C.text2, align: "right" });
      txt(s, SHORT[w.id] || w.name, { x: x + 0.12, y: y + 0.38, w: 2.1, h: 0.48, fontSize: 11.5, bold: true });
    });
  });
  card(s, M, 6.05, 12.13, 0.72, C.text1);
  txt(s, [{ text: "A track is a track.yaml: ", options: { bold: true, color: C.accent2 } }, { text: "reach: scripted | vla · insert: scripted | rl_residual | agent_program · verify · explain. Swap a module = change one line; A/B on the same start poses.", options: { color: C.background1 } }], { x: M + 0.3, y: 6.05, w: 11.6, h: 0.72, fontSize: 14, valign: "middle" });

  // 4. Tracks
  s = content("Six tracks, with T0 under all of them", "Plan");
  const trows = [[H("Track"), H("Packages"), H("People"), H("Risk"), H("Pipeline")]].concat(D.tracks.map((t, i) => {
    const hi = t.id === "T1", fb = t.id === "T5";
    const fill = { color: hi ? "E8F3D6" : fb ? "E3ECFA" : i % 2 ? C.background1 : C.background2 };
    return [t.id + " · " + t.name, t.wps.join(" "), String(t.people), t.risk, t.pipeline].map((c, j) => ({ text: c, options: { bold: j === 0 || hi, fill } }));
  }));
  s.addTable(trows, { x: M, y: 1.35, w: 8.3, colW: [2.5, 3.2, 0.85, 0.75, 1.0], fontSize: 11.5, color: C.text1, rowH: 0.62, border: { type: "none" }, margin: [3, 6, 3, 6], valign: "middle", objectName: nm("table") });
  card(s, 9.1, 1.35, 3.63, 5.4, C.text1);
  txt(s, "Recommendation", { x: 9.35, y: 1.55, w: 3.2, h: 0.35, fontSize: 12, bold: true, color: C.accent2 });
  s.addText(bullets([
    [{ text: "Build T0 first: ", options: { bold: true } }, { text: "it inserts at the fixed pose and is every track's fallback." }],
    [{ text: "Aim for T1 ", options: { bold: true } }, { text: "with five people: GR00T reach, engineered insert, Cosmos Reason." }],
    [{ text: "T5's agent is the fallback ", options: { bold: true } }, { text: "(ANTS on a real cell) once the scene builds; T2–T4 only with spare hands." }],
    [{ text: "Critical path: ", options: { bold: true } }, { text: "data converted by Sat 18:00, GR00T training started by 20:00." }],
  ], 13, C.background1), { x: 9.35, y: 2.0, w: 3.2, h: 4.6, isTextBox: true, margin: 0, valign: "top", objectName: nm("t") });

  // 5. Pipeline, 6. Routes (diagram slides)
  const dslide = (title, img, takeaway) => {
    const sl = content(title, "Plan");
    const w = 12.13, h = Math.min(5.0, w * img.ratio), ww = h / img.ratio;
    sl.addImage({ data: img.data, x: M + (w - ww) / 2, y: 1.3, w: ww, h, objectName: nm("diagram") });
    txt(sl, takeaway, { x: M, y: 1.3 + h + 0.12, w: 12.13, h: 0.5, fontSize: 14, color: C.text2, italic: true });
    return sl;
  };
  dslide("Pipeline: policy development and roll-out", P.pipeline, "Four data sources become one dataset; a checkpoint earns its way onto the robot through shadow, slow run and A/B; every live attempt feeds the next dataset. Dashed = stretch.");
  dslide("Two routes: VLA + RL (main) or Real2Sim agent (fallback)", P.routes, "Route B learns weights and runs the demo. Route A trains nothing: after 3 failures it explains why, rebuilds the moment in sim, lets an agent rewrite the program, attacks it, and keeps only gated fixes.");

  // 7. Control + gates + decide today
  s = content("How we control the robot, and what we decide today", "Plan");
  const cw = 7.6, ch = cw * P.control.ratio;
  s.addImage({ data: P.control.data, x: M, y: 1.3, w: cw, h: ch, objectName: nm("diagram") });
  txt(s, "One mode owns the arm at a time; every software path goes through cell_io's limits; STOP is never gated.", { x: M, y: 1.3 + ch + 0.1, w: cw, h: 0.6, fontSize: 13, color: C.text2, italic: true });
  const gx = M + cw + 0.3, gw = 12.73 - gx;
  card(s, gx, 1.3, gw, 2.95);
  txt(s, "Gates", { x: gx + 0.2, y: 1.4, w: gw - 0.4, h: 0.35, fontSize: 15, bold: true });
  D.gates.forEach((g, i) => {
    const y = 1.8 + i * 0.34;
    txt(s, g.when, { x: gx + 0.2, y, w: 1.0, h: 0.32, fontSize: 11, bold: true, color: C.accent1 });
    txt(s, GATE[g.when] || g.what, { x: gx + 1.2, y, w: gw - 1.35, h: 0.32, fontSize: 11 });
  });
  card(s, gx, 4.4, gw, 2.35, C.text1);
  txt(s, "Decide today", { x: gx + 0.2, y: 4.5, w: gw - 0.4, h: 0.35, fontSize: 15, bold: true, color: C.accent2 });
  s.addText(nbullets([
    "The track (T1 recommended, T0 underneath)",
    "An owner per work package",
    "Organisers: wrist camera mount, connector sample, dataset access",
  ], 12.5, C.background1), { x: gx + 0.2, y: 4.95, w: gw - 0.4, h: 1.75, isTextBox: true, margin: 0, valign: "top", objectName: nm("t") });

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
