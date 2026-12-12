"""Draws the two architecture diagrams (pipeline, control) as inline SVG and puts them into notes/page/index.html
between <!--PIPE-->...<!--/PIPE--> and <!--CTRL-->...<!--/CTRL-->. Run: python3 notes/build_diagrams.py"""
import html
import re
from pathlib import Path

PAGE = Path(__file__).resolve().parent / "page" / "index.html"
E = html.escape

DEFS = ('<defs><marker id="{p}ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="currentColor"/></marker>'
        '<marker id="{p}ahr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="red-f"/></marker></defs>')


def box(x, y, w, title, sub, wps="", dash=False, h=50, cls=""):
    c = "n" + (" dash" if dash else "") + (" " + cls if cls else "")
    return (f'<g class="{c}" data-wp="{wps}"><rect class="box" x="{x}" y="{y}" width="{w}" height="{h}" rx="8"/>'
            f'<text class="t" x="{x + w / 2}" y="{y + 21}" text-anchor="middle">{E(title)}</text>'
            f'<text class="s" x="{x + w / 2}" y="{y + 38}" text-anchor="middle">{E(sub)}</text></g>')


def ln(d, p, dash=False, red=False, wps=""):
    c = "ln" + (" dash" if dash else "") + (" red" if red else "")
    return f'<path class="{c}" data-wp="{wps}" d="{d}" marker-end="url(#{p}{"ahr" if red else "ah"})"/>'


def lab(x, y, t, anchor="middle", cls="l"):
    return f'<text class="{cls}" x="{x}" y="{y}" text-anchor="{anchor}">{E(t)}</text>'


def pipeline():
    p = "pp"
    o = [f'<svg class="dg" viewBox="0 0 1200 520" role="img" aria-label="Policy pipeline: joystick, auto-demo, human-video and sim data are curated into one dataset, trained, evaluated, then served, shadowed, slowed, A/B tested and run; live attempts flow back into the dataset; the scene is built automatically from a phone video.">', DEFS.format(p=p),
         '<rect class="band" x="0" y="0" width="1200" height="340"/><rect class="band2" x="0" y="340" width="1200" height="180"/>',
         lab(20, 26, "Policy development", "start", "bl"), lab(20, 366, "Roll-out", "start", "bl")]
    o += [box(20, 44, 170, "Joystick teleop", "P13 · DualShock / SpaceMouse", "P13"),
          box(20, 114, 170, "Auto-demos", "P2 loop · auto-labelled", "P2 P13"),
          box(20, 184, 170, "Human videos", "stretch · hand → gripper", "P13", dash=True),
          box(20, 264, 170, "Phone video", "walk-around + ChArUco", "P8"),
          box(230, 264, 160, "Auto scene build", "P8 · one command → USD", "P8"),
          box(430, 264, 160, "Sim demos", "P8 P9 · randomised", "P8 P9", dash=True),
          box(430, 114, 160, "Curate + convert", "P5 · LeRobot v2, Flora", "P5"),
          box(630, 114, 150, "Augment", "P7 · Cosmos Transfer", "P7", dash=True),
          box(820, 114, 170, "GR00T fine-tune", "P6 · 2x RTX PRO 6000", "P6"),
          box(820, 264, 170, "RL residual", "P9 · Isaac Lab on L40S", "P9"),
          box(1030, 189, 150, "Evaluate offline", "P6 P12 · held-out, sim", "P6 P12")]
    o += [ln("M190,69 H410 V130 H428", p, wps="P13"), ln("M190,139 H428", p, wps="P2 P13"), lab(300, 132, "episodes"),
          ln("M190,209 H410 V150 H428", p, dash=True, wps="P13"),
          ln("M190,289 H228", p, wps="P8"), ln("M390,289 H428", p, dash=True, wps="P8"), lab(410, 312, "scene.usd"),
          ln("M510,264 V166", p, dash=True, wps="P8 P9"), lab(518, 222, "sim episodes", "start"),
          ln("M590,139 H628", p, wps="P5"), ln("M780,139 H818", p, wps="P6"),
          ln("M590,289 H818", p, wps="P9"), lab(704, 281, "Isaac Lab env"),
          ln("M990,139 H1010 V205 H1028", p, wps="P6"), ln("M990,289 H1010 V223 H1028", p, wps="P9"),
          lab(1105, 258, "checkpoints")]
    o += [box(1030, 420, 150, "Serve", "P6 · policy server", "P6"),
          box(820, 420, 170, "Shadow run", "P11 · predicts, no motion", "P11 P6"),
          box(630, 420, 150, "Slow run", "P0 P6 · e-stop, force cap", "P0 P6"),
          box(430, 420, 160, "A/B + switch", "P12 · Sun 12:00 rule", "P12"),
          box(230, 420, 160, "Run + explain", "P11 P10 · every attempt logged", "P11 P10"),
          box(20, 420, 170, "Live twin", "stretch · P8 P4 P11", "P8", dash=True)]
    o += [ln("M1105,239 V418", p, wps="P6"), lab(1112, 330, "best checkpoint", "start"),
          ln("M1030,445 H992", p, wps="P6"), ln("M820,445 H782", p, wps="P6"), lab(801, 437, "agrees"),
          ln("M630,445 H592", p, wps="P12"), ln("M430,445 H392", p, wps="P12"), lab(411, 437, "switch"),
          ln("M310,420 V385 H610 V158 H592", p, wps="P5"), lab(460, 379, "failed attempts + corrections"),
          ln("M260,314 V395 H105 V418", p, dash=True, wps="P8"), lab(112, 389, "scene.usd", "start"),
          ln("M230,445 H192", p, dash=True, wps="P8"), lab(211, 437, "poses")]
    o.append("</svg>")
    return "".join(o)


def control():
    p = "cc"
    o = [f'<svg class="dg" viewBox="0 0 1200 590" role="img" aria-label="Robot control: the UI starts the orchestrator, which hands the arm to one mode at a time; scripted, learned and insert modes go through cell_io (servo bridge and safety layer) into cell_api, joystick teleop goes to cell_api directly; state, estimated wrench and images flow back up; STOP goes straight to cell_api and is never gated.">', DEFS.format(p=p)]
    o += [box(80, 20, 260, "Web UI", "P11 · start / stop / live trace", "P11"),
          box(440, 20, 400, "Orchestrator", "P11 · one owner of the arm · loads track.yaml", "P11"),
          box(80, 140, 220, "Scripted moves", "P2 · taught poses", "P2"),
          box(340, 140, 240, "Learned reach", "P6 · GR00T policy server", "P6"),
          box(620, 140, 240, "Insert skill", "P2 / P9 · step, settle, read", "P2 P9"),
          box(900, 140, 260, "Joystick teleop", "P13 · on the cell computer", "P13"),
          box(80, 270, 700, "cell_io", "P0 · servo bridge (≤ 0.1 rad per target, 0.5 rad/s) · safety layer (force cap, workspace box, timeouts)", "P0"),
          box(80, 400, 1080, "cell_api 0.5.0rc1", "gateway on the Jetson · servo stops by itself after 1 s of silence", "P0"),
          box(80, 520, 380, "UFactory 850 + WSG 50-110", "controller: estimates torques and TCP wrench", ""),
          box(500, 520, 200, "Hardware e-stop", "a person, every new motion", "", cls="stop"),
          box(760, 520, 400, "Wrist + context camera", "RGB, 15 fps", "P4")]
    o += [ln("M340,45 H438", p, wps="P11"), lab(389, 38, "start, track.yaml"),
          '<path class="ln" d="M640,70 V105 M190,105 H1030"/>',
          ln("M190,105 V138", p, wps="P2"), ln("M460,105 V138", p, wps="P6"), ln("M740,105 V138", p, wps="P2 P9"), ln("M1030,105 V138", p, wps="P13"),
          lab(650, 96, "hands the arm over, one mode at a time", "start"),
          ln("M190,190 V268", p, wps="P2"), lab(198, 232, "move_j to taught poses", "start"),
          ln("M430,190 V268", p, wps="P6"), lab(422, 232, "action chunks", "end"),
          ln("M700,190 V268", p, wps="P2 P9"), lab(692, 258, "0.3–0.5 mm steps", "end"),
          ln("M1030,190 V398", p, wps="P13"), lab(1038, 300, "jog_start, 3 or 10 cm/s", "start"),
          ln("M430,320 V398", p, wps="P0"), lab(438, 362, "servo batches ≤ 3 s ahead", "start"),
          ln("M330,450 V518", p), lab(338, 490, "joint targets · ~0.1 s lag", "start"),
          ln("M180,520 V452", p, dash=True), lab(172, 490, "state 125 Hz · est. wrench", "end"),
          ln("M960,520 V452", p, dash=True, wps="P4"), lab(968, 490, "images 15 fps", "start"),
          ln("M880,398 V228 H500 V192", p, dash=True, wps="P6"), ln("M800,228 V192", p, dash=True, wps="P2 P9"),
          lab(888, 318, "state, est. wrench, images", "start"),
          ln("M80,45 H40 V425 H78", p, red=True), '<text class="l red-f" x="34" y="250" text-anchor="middle" transform="rotate(-90 34 250)">STOP · never gated</text>',
          ln("M500,545 H462", p, red=True), lab(481, 537, "halts")]
    o.append("</svg>")
    return "".join(o)


def routes():
    p = "rr"
    o = [f'<svg class="dg" viewBox="0 0 1200 480" role="img" aria-label="Two routes to a working insert. Route A, the Real2Sim agent fallback: a real failure is explained, rebuilt in sim, an agent rewrites the program, an adversary attacks it and a gate keeps only real fixes. Route B, VLA plus RL: demos become a dataset, GR00T learns the reach, RL in sim learns an insert correction, an A/B gate decides. Both stand on the same real-cell modules.">', DEFS.format(p=p),
         '<rect class="pa" x="20" y="10" width="570" height="350" rx="10"/><rect class="pb" x="610" y="10" width="570" height="350" rx="10"/>',
         lab(40, 38, "Route A · Real2Sim agent (ANTS-style) · fallback", "start", "bl"),
         lab(630, 38, "Route B · VLA + RL · main", "start", "bl")]
    o += [box(40, 60, 240, "Why it failed", "P10 · Cosmos Reason 2", "P10"),
          box(330, 60, 240, "Rebuild the moment", "P8 + P4 · scene.usd + poses", "P8"),
          box(330, 160, 240, "Agent rewrites program", "P14 · coding LLM, primitive API", "P14"),
          box(330, 260, 240, "Adversary attacks in sim", "P14 · offset, friction, cable pull", "P14"),
          box(40, 260, 240, "Gate", "nominal + past failures must pass", "P14", cls="key"),
          box(630, 60, 240, "Demos", "P13 · joystick + auto-demos", "P13"),
          box(920, 60, 240, "Dataset", "P5 · LeRobot v2", "P5"),
          box(920, 160, 240, "GR00T fine-tune", "P6 · reach + grasp", "P6"),
          box(630, 160, 240, "Sim scene", "P8 · the same scene.usd", "P8"),
          box(630, 260, 240, "RL residual", "P9 · insert correction", "P9"),
          box(920, 260, 240, "A/B gate", "P12 · beats the scripted one?", "P12", cls="key"),
          box(20, 390, 1160, "Real cell · shared modules", "cell_io + safety (P0) · verify (P3) · attempt log · orchestrator (P11) · scene.usd (P8)", "", h=60)]
    o += [ln("M280,85 H328", p, wps="P8"), ln("M450,110 V158", p, wps="P14"),
          ln("M420,210 V258", p, wps="P14"), ln("M520,260 V212", p, dash=True, wps="P14"), lab(512, 240, "failure → rule", "end"),
          ln("M330,285 H282", p, wps="P14"), lab(306, 278, "passes"),
          ln("M160,260 V185 H328", p, dash=True, wps="P14"), lab(168, 178, "rejected", "start"),
          ln("M160,310 V388", p, wps="P14"), lab(168, 352, "accepted program · slow run", "start"),
          ln("M30,388 V85 H38", p, wps="P10"),
          '<text class="l" x="26" y="250" text-anchor="middle" transform="rotate(-90 26 250)">3 failures: clip, trace, log</text>',
          ln("M870,85 H918", p, wps="P5"), ln("M1040,110 V158", p, wps="P6"),
          ln("M1040,210 V258", p, wps="P6"), lab(1048, 240, "checkpoint", "start"),
          ln("M750,210 V258", p, wps="P9"), lab(758, 240, "env", "start"),
          ln("M870,285 H918", p, wps="P9"), lab(894, 278, "residual"),
          ln("M1040,310 V388", p, wps="P12"), lab(1048, 352, "switch if better", "start"),
          ln("M620,388 V85 H628", p, wps="P13"),
          '<text class="l" x="616" y="250" text-anchor="middle" transform="rotate(-90 616 250)">recordings</text>']
    o.append("</svg>")
    return "".join(o)


STANDALONE = """<style>
.dg{font-family:Arial,Helvetica,sans-serif;color:#1b2026}
.band{fill:#1b2026;opacity:.035}.band2{fill:#e8692a;opacity:.06}.pa{fill:#2e6bd6;opacity:.06}.pb{fill:#e8692a;opacity:.06}
.bl{font-size:15px;font-weight:700;fill:#1b2026}
.box{fill:#fff;stroke:#1b2026;stroke-width:1.4}.dash .box,.ln.dash{stroke-dasharray:6 4}
.stop .box{stroke:#d64541;stroke-width:2}.key .box{stroke:#76b900;stroke-width:2.4}
.t{font-size:13.5px;font-weight:700;fill:#1b2026}.s{font-size:11px;fill:#56606b}.l{font-size:11px;fill:#56606b}
.ln{fill:none;stroke:#1b2026;stroke-width:1.4}.ln.red{stroke:#d64541;stroke-width:2}.red-f{fill:#d64541}
</style>"""


def standalone(svg):
    svg = svg.replace('class="dg" ', 'class="dg" xmlns="http://www.w3.org/2000/svg" ', 1).replace("currentColor", "#1b2026")
    i = svg.index(">") + 1
    return svg[:i] + STANDALONE + svg[i:]


OUT = Path(__file__).resolve().parent / "diagrams"
OUT.mkdir(exist_ok=True)
for name, fn in (("pipeline", pipeline), ("control", control), ("routes", routes)):
    (OUT / f"{name}.svg").write_text(standalone(fn()), encoding="utf-8")

s = PAGE.read_text(encoding="utf-8")
for tag, svg in (("PIPE", pipeline()), ("CTRL", control()), ("ROUTE", routes())):
    s, n = re.subn(rf"<!--{tag}-->.*?<!--/{tag}-->", lambda m: f"<!--{tag}-->{svg}<!--/{tag}-->", s, flags=re.S)
    assert n == 1, tag
PAGE.write_text(s, encoding="utf-8")
print("diagrams written")
