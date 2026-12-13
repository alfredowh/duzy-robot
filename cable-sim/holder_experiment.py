"""Offline cam1 test. Learn two holder centres on the fixed board from RGB."""
import argparse
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from pxr import Usd
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from camera_config import MAST, MAST_SIZE, disable_cable
from parked_pose import cad_templates, edges, estimate, holder_frame, locate, project, transform
from sim_camera import Camera, ROOT, camera_matrix
from vision_run import offset_board

LABELS = ("SFP", "SC")
# Pixel centres in a 4x reduced crop of the saved 1920 x 1200 pinhole view.
SIZE = (240, 160)
CROP = np.array([[.25, 0, -192.375], [0, .25, -32.375], [0, 0, 1]])


def config():
    stage = Usd.Stage.Open(str(ROOT / "cable_cell.usda"))
    stage.SetEditTarget(stage.GetSessionLayer())
    disable_cable(stage)
    P = camera_matrix(stage, MAST, *MAST_SIZE)
    cad = cad_templates(P, MAST_SIZE)
    return stage, P, cad


def layout(cad, offset):
    board = holder_frame(*offset, 0)
    return np.stack([(board @ np.r_[cad[label].origin, 1])[:3] for label in LABELS])


def offsets(count, seed):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        yaw = rng.uniform(-12, 12)
        yield rng.uniform(-25, 25), rng.uniform(-36, -106.25*abs(np.sin(np.deg2rad(yaw)))), yaw


def place(stage, offset):
    stage.GetSessionLayer().Clear()
    disable_cable(stage)
    offset_board(stage, offset)


def generate(path):
    stage, P, cad = config()
    camera = Camera(stage)
    images, centres = [], []
    for offset in offsets(480, 802):
        place(stage, offset)
        rgb = camera.render(CROP @ P, SIZE)
        images.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        centres.append(project(CROP @ P, layout(cad, offset)))
    np.savez_compressed(path, frames=np.stack(images), uv=np.stack(centres), P=P)


def network():
    from torch import nn
    layers = [nn.PixelUnshuffle(4)]
    channels = 16
    for dilation in (1, 1, 2, 2, 1):
        layers.extend([nn.Conv2d(channels, 24, 3, padding=dilation, dilation=dilation, bias=False),
                       nn.BatchNorm2d(24), nn.ReLU()])
        channels = 24
    return nn.Sequential(*layers, nn.Conv2d(24, 2, 1))


def augment(gray, rng):
    img = gray.astype(np.float32)
    # Vary local contrast, light, defocus and sensor noise in the reduced crop.
    img = 128 + (img-128)*rng.uniform(.55, 1.15) + rng.uniform(-35, 35)
    img += np.linspace(-1, 1, SIZE[0])*rng.uniform(-28, 28)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(.25, 2.2))
    img += rng.normal(0, rng.uniform(.5, 6), gray.shape)
    return np.clip(img, 0, 255)


def grid():
    y, x = np.indices((SIZE[1]//4, SIZE[0]//4))
    return np.stack((x, y), -1).reshape(-1, 2).astype(np.float32)*4+1.5


def normalize(images):
    x = torch.from_numpy(images).float()[:, None]
    return (x-x.mean((2, 3), keepdim=True))/x.std((2, 3), keepdim=True).clamp(min=10)


def train(path, weights):
    rng = np.random.default_rng(116)
    torch.manual_seed(32)
    model = network()
    data = np.load(path)
    images, uv = data["frames"], data["uv"]
    d2 = ((uv[:, :, None] - grid())**2).sum(-1)
    target = torch.from_numpy(-d2/18).float().softmax(-1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 30)
    for epoch in range(30):
        loss_sum = 0.
        for batch in np.array_split(rng.permutation(len(images)), 20):
            x = normalize(np.stack([augment(images[i], rng) for i in batch]))
            out = model(x).flatten(2).log_softmax(-1)
            loss = -(out*target[batch]).sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        scheduler.step()
        if (epoch+1) % 5 == 0:
            print("epoch", epoch+1, "loss", round(loss_sum/20, 4), flush=True)
            torch.save(dict(state=model.state_dict(), P=data["P"].tolist()), weights)


def init_torch():
    global torch
    if os.environ.get("CORRECTION_SITE"):
        sys.path.append(os.environ["CORRECTION_SITE"])
    import torch
    torch.set_num_threads(5)
    cv2.setNumThreads(1)


def peaks(logits, P, height):
    # Keep several candidates. Repeated features can have similar scores.
    cells = grid()
    dilation = cv2.dilate(logits, np.ones((5, 5), np.uint8))
    scores = logits.ravel()
    ids = np.flatnonzero((scores == dilation.ravel()) & (scores > scores.max()-5))
    for idx in ids[np.argsort(-scores[ids])[:6]]:
        region = np.linalg.norm(cells-cells[idx], axis=1) <= 10
        weights = np.exp(scores[region]-scores[idx])
        pixel = np.average(cells[region], axis=0, weights=weights)
        A = P[:2] - pixel[:, None]*P[2]
        xy = -np.linalg.solve(A[:, :2], A[:, 2]*height+A[:, 3])
        yield xy, scores[idx]


def predict(model, rgb, P, cad):
    if rgb.shape != (1200, 1920, 3):
        raise ValueError("This experiment expects the saved 1920 x 1200 pinhole view.")
    crop = cv2.cvtColor(rgb[128:768, 768:1728], cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(crop, SIZE, interpolation=cv2.INTER_AREA)
    with torch.inference_mode():
        heatmaps = model(normalize(gray[None]))[0].numpy()
    candidates = [list(peaks(m, CROP @ P, cad[label].height))
                  for m, label in zip(heatmaps, LABELS)]
    nominal = layout(cad, (0, 0, 0))[:, :2]
    u, v = nominal[1]-nominal[0]
    best, result = -np.inf, None
    for a, first in candidates[0]:
        for b, second in candidates[1]:
            dx, dy = b-a
            yaw = np.arctan2(u*dy-v*dx, u*dx+v*dy)
            # Reject inconsistent centre spacing and poses outside the search range.
            mismatch = abs(np.hypot(dx, dy)-np.hypot(u, v))
            if abs(yaw) > np.deg2rad(20) or mismatch > .004:
                continue
            score = first+second - .5*(mismatch/.002)**2
            if score > best:
                best = score
                c, s = np.cos(yaw), np.sin(yaw)
                result = (nominal-nominal.mean(0)) @ np.array([[c, s], [-s, c]]) + (a+b)/2
    return result


def edge_holder(img, P, cad):
    """Repeat the production holder step without its plug fit or rejection gates."""
    distance = cv2.distanceTransform(255-edges(img), cv2.DIST_L2, 5)

    def residual(q):
        pose = holder_frame(*q, cad.height)
        uv = project(P, transform(pose, cad.holder))
        return map_coordinates(distance, uv.T[::-1], order=1, cval=50, output=float)

    initial = locate(P, distance, cad)
    fit = least_squares(residual, initial, loss="soft_l1", f_scale=2, max_nfev=40)
    return fit.x[:2], np.mean(residual(fit.x) < 2.5)


def benchmark(weights):
    stage, P, cad = config()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    np.testing.assert_allclose(state["P"], P, atol=1e-5)
    model = network()
    model.load_state_dict(state["state"])
    model.eval()
    camera = Camera(stage)
    results = {sigma: [] for sigma in (0, 2, 4, 6)}
    for offset in [(0, 0, 0), (12, -16, 7), (-18, -20, -9), *offsets(9, 509)]:
        place(stage, offset)
        rgb = camera.overhead(P)
        truth = layout(cad, offset)[:, :2]
        for sigma, rows in results.items():
            img = cv2.GaussianBlur(rgb, (0, 0), sigma) if sigma else rgb
            xy = predict(model, img, P, cad)
            for i, label in enumerate(LABELS):
                try:
                    holder = estimate(img, P, cad[label]).holder
                    edge = 1000*np.linalg.norm(holder[:2, 3]-truth[i])
                except RuntimeError as err:
                    if "Insufficient RGB edge support" not in str(err):
                        raise
                    edge = np.nan
                centre, support = edge_holder(img, P, cad[label])
                raw = np.linalg.norm(centre-1000*truth[i])
                cnn = 1000*np.linalg.norm(xy[i]-truth[i]) if xy is not None else np.nan
                rows.append([edge, raw, raw if support >= .75 else np.nan, cnn])
    print("Offline cam1. Saved USD pinhole. Both plugs parked. Cable off.")
    print("480 training scenes. 12 test scenes, two holders per scene. Same renderer.")
    print("Added Gaussian sigma (native px), method, returned, within 2 mm, median and p95 XY error (mm) on returned holders.")
    print("Full pipeline checks holder and plug. All errors refer to holder centres only.")
    print("Raw edges omit rejection. Gated edges check only holder support. CNN checks pair geometry.")
    for sigma, rows in results.items():
        for name, errors in zip(["full", "raw edges", "gated edges", "CNN"], np.asarray(rows).T):
            good = errors[np.isfinite(errors)]
            stats = np.percentile(good, [50, 95]).round(3) if len(good) else "-"
            print(sigma, name, len(good), (good < 2).sum(), stats)

    # This thumbnail has empty holders. It cannot validate a pick or a metric error.
    example = ROOT / "media/real_overhead.png"
    if example.exists():
        thumb = cv2.cvtColor(cv2.imread(str(example)), cv2.COLOR_BGR2RGB)
        pair = predict(model, cv2.resize(thumb, MAST_SIZE), P, cad)
        print("Real thumbnail with old simulation projection. Pair gate:",
              "rejected" if pair is None else "passed, no ground truth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--train", type=Path, metavar="DATASET", help="Render and train first.")
    args = parser.parse_args()
    init_torch()
    if args.train:
        generate(args.train)
        train(args.train, args.weights)
    benchmark(args.weights)
