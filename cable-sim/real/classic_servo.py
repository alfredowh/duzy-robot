"""Classical wrist servo: teach one aligned image, then match image patches. No training.

The wrist camera moves with the hand. When the plug is aligned above its port, the wrist image is
the same at every board position (only the far background changes). Thus one aligned reference
image per plug is sufficient.

Teach (teach_classic.py):
  1. At the aligned pose A (plug 15 mm above the port, on its axis), record the reference image.
  2. Move by small known steps q (x, y, z mm, rz deg in the action frame V) and record images.
  3. Pixels that do not move during these steps belong to the hand (jaws, plug). Select textured
     patches on the moving part (port, card, adapter). Measure the pixel shift of each patch for
     each step and fit the image Jacobian J: shift = J q.
  4. Select one textured hand patch at the plug tip. Its shift on a later grasp shows how the plug
     moved in the jaws.

Servo (ClassicModel, the same interface as the CNN Model):
  shift of the port patches -> q (pose of the hand relative to A) by robust least squares.
  shift of the plug patch -> grasp change d (mm, x and y in V).
  The action toward the aligned pose for the current grasp is about -d - q.

Patch tracking uses normalized cross-correlation for the integer shift, then ECC for the
sub-pixel shift. 1 mm is about 2 px in the 1024 x 768 frame, so sub-pixel accuracy is necessary.
"""
import json
from pathlib import Path

import cv2
import numpy as np

AXES = ["x", "y", "z", "rx", "ry", "rz"]
DEFAULT_DOFS = ("x", "y", "z", "rx", "ry", "rz")
DEFAULT_ROI = (384, 152, 256, 256)  # the CNN crop: x, y, w, h in the 1024 x 768 frame


def gray(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    return cv2.GaussianBlur(g.astype(np.float32), (3, 3), 0.8)


def track(ref, cur, box, search, ecc=True):
    """Shift (dx, dy) in px of the patch box=(x, y, w, h) of ref in cur, and the NCC score."""
    x, y, w, h = box
    H, W = cur.shape
    tpl = ref[y:y + h, x:x + w]
    x0, y0 = max(0, x - search), max(0, y - search)
    x1, y1 = min(W, x + w + search), min(H, y + h + search)
    r = cv2.matchTemplate(cur[y0:y1, x0:x1], tpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (mx, my) = cv2.minMaxLoc(r)
    dx, dy = mx + x0 - x, my + y0 - y
    # Parabolic sub-pixel peak, used when ECC fails.
    sx = sy = 0.0
    if 0 < mx < r.shape[1] - 1:
        a, b, c = r[my, mx - 1], r[my, mx], r[my, mx + 1]
        sx = 0.5 * (a - c) / (a - 2 * b + c + 1e-12)
    if 0 < my < r.shape[0] - 1:
        a, b, c = r[my - 1, mx], r[my, mx], r[my + 1, mx]
        sy = 0.5 * (a - c) / (a - 2 * b + c + 1e-12)
    fx, fy = dx + sx, dy + sy
    if ecc:
        # ECC finds the warp with cur(warp(p)) = tpl(p). p is in template pixels, the warp in
        # window pixels. Start at the NCC peak.
        m = 4
        xa, ya = x + dx - m, y + dy - m
        if xa >= 0 and ya >= 0 and xa + w + 2 * m <= W and ya + h + 2 * m <= H:
            win = cur[ya:ya + h + 2 * m, xa:xa + w + 2 * m]
            warp = np.array([[1, 0, m + sx], [0, 1, m + sy]], np.float32)
            try:
                _, warp = cv2.findTransformECC(tpl, win, warp, cv2.MOTION_TRANSLATION,
                                               (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4),
                                               None, 1)
                ex, ey = warp[0, 2] - m, warp[1, 2] - m
                if abs(ex - sx) < 1.5 and abs(ey - sy) < 1.5:
                    fx, fy = dx + ex, dy + ey
            except cv2.error:
                pass
    return np.array([fx, fy]), float(score)


def texture(g, box):
    x, y, w, h = box
    eig = cv2.cornerMinEigenVal(g[y:y + h, x:x + w], 5)
    return float(np.mean(eig))


def select_patches(g, allowed, roi, size, n, min_gap):
    """Textured patches (x, y, w, h) inside roi with all pixels allowed, spread out."""
    x0, y0, w0, h0 = roi
    cands = []
    step = max(4, size // 4)
    for y in range(y0, y0 + h0 - size + 1, step):
        for x in range(x0, x0 + w0 - size + 1, step):
            if allowed[y:y + size, x:x + size].all():
                cands.append((texture(g, (x, y, size, size)), x, y))
    cands.sort(reverse=True)
    chosen = []
    for t, x, y in cands:
        if all(max(abs(x - a), abs(y - b)) >= min_gap for _, a, b in chosen):
            chosen.append((t, x, y))
        if len(chosen) == n:
            break
    return [(x, y, size, size) for _, x, y in chosen]


# ----------------------------------------------------------------------------- teaching
def teach(ref_bgr, probes, roi=DEFAULT_ROI, dofs=DEFAULT_DOFS, n_patches=12, size=28, search=24,
          plug_box=None, grasp_gain=None, axis_A=None, log=print):
    """Build the reference. probes: list of (q, bgr) with q a 6-vector action of the probe from A.
    axis_A: Z axis of the action frame V at A in robot base coordinates (for the tilt from the robot)."""
    ref = gray(ref_bgr)
    roi = tuple(int(v) for v in roi)
    x0, y0, w0, h0 = roi
    k = [AXES.index(d) for d in dofs]
    # Hand mask: pixels with small change in every probe image.
    change = np.zeros_like(ref)
    for _, bgr in probes:
        change = np.maximum(change, cv2.GaussianBlur(np.abs(gray(bgr) - ref), (9, 9), 3))
    moving = change > 6.0
    in_roi = np.zeros(ref.shape, bool)
    in_roi[y0:y0 + h0, x0:x0 + w0] = True
    # Flat pixels do not change under motion either. Classify only edge pixels.
    grad = cv2.magnitude(cv2.Sobel(ref, cv2.CV_32F, 1, 0), cv2.Sobel(ref, cv2.CV_32F, 0, 1))
    edges = grad > 20
    hand = in_roi & edges & ~cv2.dilate(moving.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    # Keep hand blobs of a useful size only; single static edges in the world are noise.
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(hand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)))
    hand = np.isin(lab, [i for i in range(1, n_lab) if stats[i, cv2.CC_STAT_AREA] > 150]) & hand
    hand_wide = cv2.dilate(hand.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    world_ok = in_roi & ~hand_wide
    patches = select_patches(ref, world_ok, roi, size, 3 * n_patches, size // 2)
    log(f"teach: {hand.sum()} hand pixels, {len(patches)} candidate world patches")

    Q = np.array([np.asarray(q, float)[k] for q, _ in probes])
    gs = [gray(b) for _, b in probes]
    D = np.array([[track(ref, g, p, search)[0] for p in patches] for g in gs])  # P x N x 2
    rows = []
    for i, p in enumerate(patches):
        Ji, res, *_ = np.linalg.lstsq(Q, D[:, i, :], rcond=None)  # K x 2
        rms = float(np.sqrt(np.mean((Q @ Ji - D[:, i, :]) ** 2)))
        rows.append((rms, i, Ji.T))
    rows.sort()
    keep = [r for r in rows if r[0] < 0.35][:n_patches]
    if len(keep) < 4:
        raise RuntimeError(f"only {len(keep)} patches track the probe motion (need 4). "
                           "Check the light and that the port is in the ROI.")
    patches = [patches[i] for _, i, _ in keep]
    J = np.concatenate([Ji for _, _, Ji in keep])  # 2N x K
    log(f"teach: {len(patches)} patches, fit rms {np.mean([r[0] for r in keep]):.3f} px, "
        f"J condition {np.linalg.cond(J):.1f}")
    for d, col in zip(dofs, J.T):
        log(f"teach: {d}: {np.linalg.norm(col) / np.sqrt(len(patches)):.2f} px per unit (rms over patches)")

    if plug_box is None:
        # The plug tip is the hand part nearest to the port: the textured hand patch nearest to
        # the centre of the world patches.
        core = in_roi & ~cv2.dilate(moving.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        hp = select_patches(ref, core, roi, 20, 12, 6)
        hp = [p for p in hp if texture(ref, p) > 0.15 * texture(ref, patches[0])]
        if hp:
            c = np.mean([[x + w / 2, y + h / 2] for x, y, w, h in patches], 0)
            plug_box = min(hp, key=lambda p: np.hypot(p[0] + 10 - c[0], p[1] + 10 - c[1]))
    if plug_box is None:
        log("teach: no plug patch found. Grasp compensation is off.")
    data = dict(roi=roi, dofs=list(dofs), patches=[list(map(int, p)) for p in patches], J=J.tolist(),
                search=search, plug_box=list(map(int, plug_box)) if plug_box is not None else None,
                grasp_gain=grasp_gain, probes=Q.tolist(),
                axis_A=None if axis_A is None else [float(v) for v in axis_A])
    return data, ref_bgr, hand


def save(folder, data, ref_bgr, hand=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "classic.json").write_text(json.dumps(data, indent=1))
    cv2.imwrite(str(folder / "reference.png"), ref_bgr)
    view = ref_bgr.copy()
    if hand is not None:
        view[hand] = (0.5 * view[hand] + (0, 0, 120)).astype(np.uint8)
    draw(view, data)
    cv2.imwrite(str(folder / "reference_patches.png"), view)


def draw(img, data, shifts=None, plug_shift=None):
    x, y, w, h = data["roi"]
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 200, 255), 1)
    for i, (px, py, pw, ph) in enumerate(data["patches"]):
        if shifts is not None:
            sx, sy = shifts[i]
            px, py = int(round(px + sx)), int(round(py + sy))
        cv2.rectangle(img, (px, py), (px + pw, py + ph), (0, 255, 0), 1)
    if data.get("plug_box"):
        px, py, pw, ph = data["plug_box"]
        if plug_shift is not None:
            px, py = int(round(px + plug_shift[0])), int(round(py + plug_shift[1]))
        cv2.rectangle(img, (px, py), (px + pw, py + ph), (255, 0, 255), 1)


# ----------------------------------------------------------------------------- servo
class ClassicModel:
    """Drop-in for real_common.Model: __call__(bgr) gives the action [x, y, z mm, rotvec deg]."""

    kind, device = "classic", "cpu"

    def __init__(self, folder, grasp_gain=None, use_grasp=False, use_tilt=True, ridge=None):
        folder = Path(folder)
        self.folder = folder
        self.data = json.loads((folder / "classic.json").read_text())
        self.ref = gray(cv2.imread(str(folder / "reference.png")))
        self.crop = tuple(self.data["roi"])
        self.k = [AXES.index(d) for d in self.data["dofs"]]
        self.J = np.array(self.data["J"])
        gg = grasp_gain if grasp_gain is not None else self.data.get("grasp_gain")
        self.grasp_gain = 0.8 if gg is None else gg
        self.use_grasp = use_grasp and self.data.get("plug_box") is not None
        self.use_tilt = use_tilt
        self.ridge = self.data.get("ridge", 0.0) if ridge is None else ridge  # px^2, 0: unbiased
        self.hint = None  # (tcp, grip): set before each call to take rx, ry from the robot pose
        self.last = {}

    def measure(self, bgr):
        g = gray(bgr)
        P = self.data["patches"]
        S = np.array([track(self.ref, g, p, self.data["search"])[0] for p in P])
        scores = np.array([track(self.ref, g, p, self.data["search"], ecc=False)[1] for p in P])
        return g, S, scores

    def known_tilt(self):
        """rx, ry (deg) of the hand relative to A from the robot pose, or None.

        The board is level and the robot base is fixed, so the axis of the action frame at A is the
        same in base coordinates at every board position. Only the yaw changes with the board.
        """
        if self.hint is None or self.data.get("axis_A") is None:
            return None
        tcp, grip = self.hint
        v = tcp @ np.linalg.inv(grip)
        z = v[:3, :3].T @ np.asarray(self.data["axis_A"])  # the aligned axis in the current V
        # V = V_A @ step(q): for small angles, R_q^T e_z = (-q_ry, q_rx, 1).
        return np.degrees([np.arctan2(z[1], z[2]), -np.arctan2(z[0], z[2])])

    def __call__(self, bgr):
        g, S, scores = self.measure(bgr)
        n = len(S)
        use = scores > 0.6
        J = self.J
        # DOFs from the robot pose: remove their image shift, then solve for the others.
        fixed = {}
        tilt = self.known_tilt() if self.use_tilt else None
        if tilt is not None and 3 in self.k and 4 in self.k:
            fixed = {self.k.index(3): tilt[0], self.k.index(4): tilt[1]}
        free = [i for i in range(len(self.k)) if i not in fixed]
        Sf = S.ravel().copy()
        for i, v in fixed.items():
            Sf -= J[:, i] * v
        Jf = J[:, free]
        qf = np.zeros(len(free))
        for _ in range(4):
            if use.sum() < 3:
                raise RuntimeError(f"only {use.sum()} port patches match (need 3). Is the port in view?")
            rows = np.repeat(use, 2)
            # Optional ridge damping. Motion along the camera ray changes the image little, so
            # pixel noise gives large errors there. Damping biases the result toward zero and the
            # loop then stops early, so the default is 0 and the loop uses a lower gain.
            A, b = Jf[rows], Sf[rows]
            qf = np.linalg.solve(A.T @ A + self.ridge * np.eye(len(free)), A.T @ b)
            res = np.linalg.norm((Jf @ qf - Sf).reshape(n, 2), axis=1)
            limit = max(0.6, 3 * np.median(res[use]))
            new = use & (res < limit)
            if (new == use).all():
                break
            use = new
        q = np.zeros(len(self.k))
        q[free] = qf
        for i, v in fixed.items():
            q[i] = v
        pose = np.zeros(6)
        pose[self.k] = q
        # Grasp change: the plug tip patch moved in the hand-fixed image.
        d = np.zeros(2)
        plug_shift, plug_score = None, None
        if self.use_grasp:
            plug_shift, plug_score = track(self.ref, g, tuple(self.data["plug_box"]), 12)
            kx, ky = self.k.index(0), self.k.index(1)
            # Mean port Jacobian for x and y, 2 x 2: port shift per mm of hand motion.
            Jxy = J[:, [kx, ky]].reshape(n, 2, 2)[use].mean(0)
            if plug_score > 0.6:
                d = -self.grasp_gain * np.linalg.solve(Jxy, plug_shift)
        target = np.zeros(6)
        target[:2] = -d
        action = target - pose
        self.last = dict(pose=pose, grasp_mm=d, used=int(use.sum()), total=n,
                         residual_px=float(np.median(res[use])), shifts=S, plug_shift=plug_shift,
                         plug_score=plug_score, min_score=float(scores.min()), tilt_from_robot=bool(fixed))
        return action

    def overlay(self, img):
        if self.last:
            draw(img, self.data, self.last["shifts"], self.last["plug_shift"])
            L = self.last
            cv2.putText(img, f"classic: {L['used']}/{L['total']} patches, res {L['residual_px']:.2f} px, "
                             f"grasp {L['grasp_mm'][0]:+.2f} {L['grasp_mm'][1]:+.2f} mm",
                        (10, 24), 0, 0.6, (0, 255, 0), 2)
        else:
            draw(img, self.data)
