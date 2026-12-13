import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const $ = (id) => document.getElementById(id);
const dark = matchMedia('(prefers-color-scheme: dark)').matches;
const canvas = $('c');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color(dark ? 0x14181d : 0xeef1f5);
const camera = new THREE.PerspectiveCamera(40, 1, 0.02, 20);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, dark ? 0x333a44 : 0x8890a0, 1.1));
const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(1.5, -1.0, 2.5); scene.add(sun);
const sun2 = new THREE.DirectionalLight(0xffffff, 0.6); sun2.position.set(-1, 1.5, 1); scene.add(sun2);

const M4 = (a) => new THREE.Matrix4().set(...a.flat());           // row-major 4x4 -> Matrix4
const loader = new GLTFLoader();
const loadGLB = (url) => new Promise((res, rej) => loader.load(url, (g) => res(g.scene), undefined, rej));

function matFor(o, mesh) {
  const hasC = !!mesh.geometry.attributes.color;
  return new THREE.MeshStandardMaterial({ color: hasC ? 0xffffff : new THREE.Color(o.color), vertexColors: hasC,
    flatShading: true, metalness: 0.15, roughness: 0.6, side: THREE.DoubleSide });
}
function styled(root, o) {
  root.traverse((m) => { if (m.isMesh) m.material = matFor(o, m); });
  return root;
}
function label(text, size = 0.07, color = '#222') {
  const c = document.createElement('canvas'); c.width = 512; c.height = 96;
  const g = c.getContext('2d'); g.font = 'bold 44px system-ui, sans-serif';
  g.textBaseline = 'middle'; g.lineWidth = 8; g.strokeStyle = dark ? '#000c' : '#fffd';
  g.strokeText(text, 8, 48); g.fillStyle = dark ? '#f4f6fa' : color; g.fillText(text, 8, 48);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, depthTest: false, transparent: true }));
  s.scale.set(size * 512 / 96, size, 1); s.center.set(0, 0.5); s.renderOrder = 10; s.userData.isLabel = true;
  return s;
}
const CONF = (s) => (/low/.test(s) ? '#e0463c' : /medium/.test(s) ? '#e8a317' : '#2e9e5b');

const S = await (await fetch('scene.json')).json();
const groups = { labels: [], path: [], frames: [], cams: [], table: [] };

// ------------------------------------------------------------- robot: FK frames
const frames = [new THREE.Group()];        // 0 = base, k = after Jk
scene.add(frames[0]);
const chainA = S.robot.chain.map(([xyz, rpy]) => new THREE.Matrix4().compose(
  new THREE.Vector3(...xyz), new THREE.Quaternion().setFromEuler(new THREE.Euler(rpy[0], rpy[1], rpy[2], 'ZYX')), new THREE.Vector3(1, 1, 1)));
for (let k = 1; k <= 6; k++) { const g = new THREE.Group(); g.matrixAutoUpdate = false; frames.push(g); scene.add(g); }
const q = S.robot.home_joints.slice();
const tcpOff = M4(S.robot.tcp_offset);
const Tflange = new THREE.Matrix4();
function fk(qv, apply = true) {
  const T = new THREE.Matrix4();
  for (let k = 0; k < 6; k++) {
    T.multiply(chainA[k]).multiply(new THREE.Matrix4().makeRotationZ(qv[k]));
    if (apply) { frames[k + 1].matrix.copy(T); frames[k + 1].matrixWorldNeedsUpdate = true; }
  }
  return T;
}

// ------------------------------------------------------------- static objects and meshes
const plugs = {};
const jobs = S.objects.map(async (o) => {
  try {
    const root = styled(await loadGLB(o.file), o);
    if (o.link !== undefined) { frames[o.link + 1].add(root); return; }
    const holder = new THREE.Group(); holder.matrixAutoUpdate = false; holder.matrix.copy(M4(o.T)); holder.add(root);
    scene.add(holder);
    if (o.group === 'plugs') plugs[o.name] = { holder, park: M4(o.T) };
    if (o.group === 'ports') {
      const l = label(o.name === 'nic_card' ? 'port A (NIC, SFP)' : 'port B (SC adapter)', 0.035); l.position.set(0, 0, 0.06);
      const w = new THREE.Vector3().setFromMatrixPosition(M4(o.T)); l.position.add(w); scene.add(l); groups.labels.push(l);
    }
  } catch (e) { console.warn('mesh failed', o.name, e); }
});
for (const b of S.boxes) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(...b.size), new THREE.MeshStandardMaterial({ color: b.color, roughness: 0.7, metalness: 0.1, transparent: b.group === 'table', opacity: b.group === 'table' ? 0.8 : 1 }));
  m.matrixAutoUpdate = false; m.matrix.copy(M4(b.T)); scene.add(m); groups.table.push(m);
}

// ------------------------------------------------------------- WSG50 on the flange
const wsg = new THREE.Group(); wsg.matrixAutoUpdate = false; wsg.matrix.copy(M4(S.wsg.housing_in_flange)); frames[6].add(wsg);
const jawL = new THREE.Group(), jawR = new THREE.Group(); jawR.rotation.z = Math.PI; wsg.add(jawL, jawR);
jobs.push((async () => {
  const mk = (c) => ({ color: c });
  wsg.add(styled(await loadGLB(S.wsg.housing_file), mk('#2a2d33')));
  jawL.add(styled(await loadGLB(S.wsg.jaw_file), mk('#9aa1ab')));
  jawR.add(styled(await loadGLB(S.wsg.jaw_file), mk('#9aa1ab')));
})());
function setWidth(w) { const h = Math.max(w, 0) / 2; jawL.position.x = -h; jawR.position.x = h; }

// TCP marker (flange + tcp offset) with small axes
const tcpAxes = new THREE.AxesHelper(0.06); frames[6].add(tcpAxes); tcpAxes.matrixAutoUpdate = false; tcpAxes.matrix.copy(tcpOff);
const tcpDot = new THREE.Mesh(new THREE.SphereGeometry(0.006), new THREE.MeshBasicMaterial({ color: 0xff3b30, depthTest: false })); tcpDot.renderOrder = 9;
tcpAxes.add(tcpDot);

// ------------------------------------------------------------- world axes, frames, cameras
const ax = new THREE.AxesHelper(0.25); scene.add(ax);
const lb = label('base (world)', 0.035); lb.position.set(0.02, 0, 0.27); scene.add(lb); groups.labels.push(lb);
const frameLabels = { board: 'board', port_a: 'port A', port_b: 'port B', holder_sfp: 'SFP holder', holder_sc: 'SC holder', sfp_grip_parked: 'SFP grip', sc_grip_parked: 'SC grip' };
for (const [name, f] of Object.entries(S.frames)) {
  if (name === 'base') continue;
  const a = new THREE.AxesHelper(name === 'board' ? 0.1 : 0.03); a.matrixAutoUpdate = false; a.matrix.copy(M4(f.T)); scene.add(a); groups.frames.push(a);
  const l = label(frameLabels[name] || name, 0.028, CONF(f.confidence) === '#e0463c' ? '#a02018' : '#222');
  l.position.setFromMatrixPosition(M4(f.T)); l.position.z += 0.025; scene.add(l); groups.labels.push(l);
}
function frustum(c, color) {
  const aspect = c.size[0] / c.size[1], hv = Math.tan(THREE.MathUtils.degToRad(c.fov_v_deg / 2)), hh = hv * aspect, d = 0.12;
  const p = [[0, 0, 0], [-hh * d, -hv * d, d], [hh * d, -hv * d, d], [hh * d, hv * d, d], [-hh * d, hv * d, d]].map((a) => new THREE.Vector3(...a));
  const idx = [0, 1, 0, 2, 0, 3, 0, 4, 1, 2, 2, 3, 3, 4, 4, 1];
  const g = new THREE.BufferGeometry().setFromPoints(idx.map((i) => p[i]));
  const lines = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, depthTest: false })); lines.renderOrder = 8;
  const grp = new THREE.Group(); grp.add(lines);
  const l = label(c.name, 0.03); l.position.set(0, 0, 0); grp.add(l); groups.labels.push(l);
  return grp;
}
S.cameras.cam1.name = 'cam1 (top, fixed)'; S.cameras.cam2.name = 'cam2 (gripper)';
const fr1 = frustum(S.cameras.cam1, 0x1f78ff); fr1.matrixAutoUpdate = false; fr1.matrix.copy(M4(S.cameras.cam1.T)); scene.add(fr1); groups.cams.push(fr1);
const fr2 = frustum(S.cameras.cam2, 0xff8a1f); fr2.matrixAutoUpdate = false; fr2.matrix.copy(M4(S.cameras.cam2.T)); frames[6].add(fr2); groups.cams.push(fr2);

// ------------------------------------------------------------- TCP path and key poses
const tr = S.trajectory;
const pts = tr.tcp_xyz.map((p) => new THREE.Vector3(...p));
const pathLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: dark ? 0x4cd6a3 : 0x0f9d6b }));
scene.add(pathLine); groups.path.push(pathLine);
const keySel = $('keys');
S.key_poses.forEach((k, i) => {
  const dot = new THREE.Mesh(new THREE.SphereGeometry(0.007), new THREE.MeshBasicMaterial({ color: 0xffb020 }));
  dot.position.set(...k.tcp.slice(0, 3)); scene.add(dot); groups.path.push(dot);
  const l = label(k.name, 0.022); l.position.copy(dot.position); l.position.z += 0.02; scene.add(l); groups.labels.push(l);
  keySel.add(new Option(`${i + 1}. ${k.name}`, i));
});

// ------------------------------------------------------------- UI: joints, time, views
const deg = (r) => THREE.MathUtils.radToDeg(r);
const jrows = [];
for (let i = 0; i < 6; i++) {
  const r = document.createElement('div'); r.className = 'row';
  r.innerHTML = `<span>J${i + 1}</span><input type="range" min="-400" max="400" step="0.5"><span class="mono"></span>`;
  $('joints').append(r);
  const s = r.children[1], v = r.children[2];
  s.addEventListener('input', () => { stopPlay(); q[i] = THREE.MathUtils.degToRad(+s.value); update(); });
  jrows.push({ s, v });
}
function setQ(qv, w) {
  for (let i = 0; i < 6; i++) q[i] = qv[i];
  if (w !== undefined) setWidth(w);
  update();
}
const dur = tr.t[tr.t.length - 1];
$('t').max = dur;
let playing = false, tNow = 0, lastW = 0.0;
const interp = (arr, t) => {
  let lo = 0, hi = tr.t.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (tr.t[m] <= t) lo = m; else hi = m; }
  const f = (t - tr.t[lo]) / Math.max(tr.t[hi] - tr.t[lo], 1e-9), a = arr[lo], b = arr[hi];
  return Array.isArray(a) ? a.map((x, i) => x + (b[i] - x) * Math.min(Math.max(f, 0), 1)) : a + (b - a) * Math.min(Math.max(f, 0), 1);
};
const qAt = (t) => interp(tr.q, t);
// plug carried by the gripper between grasp and release
const pa = tr.plug_attach;
const tcpAt = (qv) => fk(qv, false).multiply(tcpOff);
const Tg = tcpAt(qAt(pa.t0)), Tr = tcpAt(qAt(pa.t1));
let plugOffset = null;
function updatePlug(t, T_tcp) {
  const p = plugs.sfp_plug; if (!p) return;
  plugOffset = plugOffset || Tg.clone().invert().multiply(p.park);
  let T;
  if (t < pa.t0) T = p.park;
  else if (t <= pa.t1) T = T_tcp.clone().multiply(plugOffset);
  else T = Tr.clone().multiply(plugOffset);
  p.holder.matrix.copy(T);
}
function update(t) {
  fk(q);
  Tflange.copy(fk(q, false));
  const Ttcp = Tflange.clone().multiply(tcpOff);
  const pos = new THREE.Vector3().setFromMatrixPosition(Ttcp);
  const tt = t === undefined ? (playing ? tNow : null) : t;
  if (tt !== null) updatePlug(tt, Ttcp);
  jrows.forEach(({ s, v }, i) => { s.value = deg(q[i]); v.textContent = deg(q[i]).toFixed(1) + '°'; });
  $('info').innerHTML = `TCP x ${pos.x.toFixed(3)}<br>TCP y ${pos.y.toFixed(3)}<br>TCP z ${pos.z.toFixed(3)} m<br>gripper ${(Math.abs(jawR.position.x) * 2000).toFixed(0)} mm` +
    (tt !== null ? `<br>t ${tt.toFixed(1)} s<br>stage ${tr.stage[Math.min(tr.t.length - 1, Math.round(tt * tr.rate_hz))] ?? ''}` : '');
}
function setTime(t) {
  tNow = Math.min(Math.max(t, 0), dur);
  $('t').value = tNow; $('tl').textContent = `${tNow.toFixed(1)} / ${dur.toFixed(0)} s`;
  const w = interp(tr.w, tNow); setWidth(w);
  for (let i = 0; i < 6; i++) q[i] = qAt(tNow)[i];
  update(tNow);
}
function stopPlay() { playing = false; $('bPlay').textContent = 'Play'; }
$('t').addEventListener('input', () => { stopPlay(); setTime(+$('t').value); });
$('bPlay').onclick = () => { playing = !playing; $('bPlay').textContent = playing ? 'Pause' : 'Play'; if (playing && tNow >= dur) tNow = 0; };
$('bHome').onclick = () => { stopPlay(); setQ(S.robot.home_joints, 0.06); plugOffset && updatePlug(-1, tcpAt(q)); };
keySel.onchange = () => { stopPlay(); const k = S.key_poses[+keySel.value]; setTime(k.t_play_s); };
const showMap = { cLabels: 'labels', cPath: 'path', cFrames: 'frames', cCams: 'cams', cTable: 'table' };
for (const [id, g] of Object.entries(showMap)) $(id).onchange = () => groups[g].forEach((o) => (o.visible = $(id).checked));

// views
function view(name) {
  const bt = new THREE.Vector3().setFromMatrixPosition(M4(S.frames.board.T));
  const v = {
    iso: [[1.35, -1.0, 0.95], [0.4, 0.05, 0.2]],
    top: [[bt.x, bt.y - 0.03, 1.8], [bt.x, bt.y, 0]],
    side: [[0.4, -1.8, 0.45], [0.4, 0.05, 0.25]],
    front: [[2.0, 0.05, 0.5], [0.3, 0.05, 0.25]],
  }[name];
  if (name === 'cam1') {
    const c = S.cameras.cam1, T = M4(c.T), p = new THREE.Vector3().setFromMatrixPosition(T);
    const fwd = new THREE.Vector3(0, 0, 1).transformDirection(T), up = new THREE.Vector3(0, -1, 0).transformDirection(T);
    camera.position.copy(p); camera.up.copy(up); camera.fov = c.fov_v_deg; camera.updateProjectionMatrix();
    controls.target.copy(p.clone().addScaledVector(fwd, 0.85)); controls.update(); return;
  }
  camera.up.set(0, 0, 1); camera.fov = 40; camera.updateProjectionMatrix();
  camera.position.set(...v[0]); controls.target.set(...v[1]); controls.update();
}
document.querySelectorAll('[data-view]').forEach((b) => (b.onclick = () => view(b.dataset.view)));

// legend
const lg = $('legend');
[['#2e9e5b', 'high / definition'], ['#e8a317', 'medium (fitted or CAD)'], ['#e0463c', 'low (estimate, e.g. z, cam2, SC grip)']].forEach(([c, t]) => (lg.innerHTML += `<div><span class="sw" style="background:${c}"></span>${t}</div>`));
for (const nm of ['board', 'port_a', 'port_b', 'holder_sfp', 'sc_grip_parked'])
  lg.innerHTML += `<div class="mono"><span class="sw" style="background:${CONF(S.frames[nm].confidence)}"></span>${nm}</div>`;

// live mode: polls live.json written by live_state.py (read-only)
let liveTimer = null;
$('cLive').onchange = () => {
  clearInterval(liveTimer);
  if (!$('cLive').checked) { $('liveSt').innerHTML = '<small>off</small>'; return; }
  stopPlay();
  const poll = async () => {
    try {
      const j = await (await fetch('live.json?' + Date.now(), { cache: 'no-store' })).json();
      const age = Date.now() / 1000 - j.time;
      if (j.ok && j.joints) { setQ(j.joints, j.gripper_width_m ?? undefined); }
      $('liveSt').textContent = `${j.ok ? 'mode ' + (j.mode ?? '?') : 'error: ' + j.error} | age ${age.toFixed(1)} s${age > 3 ? ' (stale)' : ''}`;
    } catch (e) { $('liveSt').textContent = 'no live.json (start live_state.py)'; }
  };
  poll(); liveTimer = setInterval(poll, 500);
};

// ------------------------------------------------------------- loop
function resize() { renderer.setSize(innerWidth, innerHeight, false); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); }
addEventListener('resize', resize); resize();
let prev = performance.now();
function loop(now) {
  const dt = (now - prev) / 1000; prev = now;
  if (playing) { setTime(tNow + dt * +$('speed').value); if (tNow >= dur) stopPlay(); }
  controls.update(); renderer.render(scene, camera); requestAnimationFrame(loop);
}
await Promise.all(jobs);
setWidth(0.06); setQ(S.robot.home_joints);
const qs = new URLSearchParams(location.search);
view(qs.get('view') || 'iso');
if (qs.has('t')) setTime(+qs.get('t'));
$('msg').remove();
window.__ready = true;
requestAnimationFrame(loop);
