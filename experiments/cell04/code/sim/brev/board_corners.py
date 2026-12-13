"""Sub-pixel board corners in a cam1 frame by line fits of its four edges (dark board on the white table).

    board_corners(img, windows) -> {(x, y, z) board point: (u, v)}; windows give the scan ranges per edge.
The board frame is Michal's /World: near edge (holders, robot side) y = -H/2, NIC/x_neg side, top face z = 12 mm.
"""
import cv2
import numpy as np

W, H, T = 0.2125, 0.25, 0.012


def _fit(g, axis, rng, search, sign):
    pts = []
    for s in rng:
        prof = g[s, search[0]:search[1]] if axis == "v" else g[search[0]:search[1], s]
        d = np.diff(prof) * sign
        i = int(np.argmax(d))
        if d[i] < 6:
            continue
        x = float(i)
        if 0 < i < len(d) - 1:
            x += 0.5 * (d[i - 1] - d[i + 1]) / (d[i - 1] - 2 * d[i] + d[i + 1])
        pts.append((search[0] + x + 0.5, s) if axis == "v" else (s, search[0] + x + 0.5))
    P = np.array(pts, np.float32)
    ln = cv2.fitLine(P, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    n = np.array([-ln[1], ln[0]])
    return ln, float(np.abs((P - ln[2:]) @ n).mean()), len(P)


def _inter(a, b):
    p, d, q, e = a[2:], a[:2], b[2:], b[:2]
    t = np.linalg.solve(np.array([d, -e]).T, q - p)
    return p + t[0] * d


def board_corners(img, win):
    """win: dict near/far/x_pos/x_neg -> (axis, scan range, search window, sign)."""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float), (5, 5), 1.2)
    L = {k: _fit(g, *v) for k, v in win.items()}
    C = {(-W / 2, -H / 2, T): _inter(L["near"][0], L["x_neg"][0]), (W / 2, -H / 2, T): _inter(L["near"][0], L["x_pos"][0]),
         (W / 2, H / 2, T): _inter(L["far"][0], L["x_pos"][0]), (-W / 2, H / 2, T): _inter(L["far"][0], L["x_neg"][0])}
    return C, {k: (round(v[1], 2), v[2]) for k, v in L.items()}
