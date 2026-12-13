"""Fused cam1 + cam2 insertion-correction network, and the estimator the robot calls.

Inputs: two 256x256 crops (fusion_prep.crop + prep), either may be missing (zeros + a presence flag).
Outputs, in socket axes about the plug tip: dx, dy (mm), phi = rotation vector (deg, x, y, z), height (mm),
each with a standard deviation. Applying d and phi brings the plug onto the socket axis in the socket's orientation.
"""
import numpy as np
import torch
from torch import nn

import fusion_prep as fp

TARGETS = ("dx_mm", "dy_mm", "rx_deg", "ry_deg", "rz_deg", "height_mm")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)   # ImageNet statistics (RGB)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def scales(stage_cfg):
    """per-target normalisation: the half range of each target in this stage"""
    lo, hi = stage_cfg["height"]
    return np.array([stage_cfg["xy"], stage_cfg["xy"], *stage_cfg["rot"], (hi - lo) / 2], np.float32), (hi + lo) / 2


class SpatialSoftmax(nn.Module):
    """K expected (x, y) feature locations: keeps where things are, which pooling throws away"""
    def __init__(self, channels, k=32):
        super().__init__()
        self.proj = nn.Conv2d(channels, k, 1)
        self.temp = nn.Parameter(torch.ones(1))

    def forward(self, f):
        b, _, h, w = f.shape
        a = torch.softmax(self.proj(f).flatten(2) / self.temp, -1).view(b, -1, h, w)
        ys = torch.linspace(-1, 1, h, device=f.device, dtype=a.dtype)
        xs = torch.linspace(-1, 1, w, device=f.device, dtype=a.dtype)
        return torch.cat([(a.sum(2) * xs).sum(-1), (a.sum(3) * ys).sum(-1)], 1)


def encoder(pretrained):
    import torchvision
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    try:
        net = torchvision.models.resnet18(weights=weights)
    except Exception as e:   # offline: train from scratch rather than fail
        print("pretrained weights unavailable:", e)
        net = torchvision.models.resnet18(weights=None)
    return nn.Sequential(*list(net.children())[:-2])   # to the 512 x 8 x 8 feature map


class FusionNet(nn.Module):
    def __init__(self, pretrained=True, keypoints=32):
        super().__init__()
        self.enc = nn.ModuleList([encoder(pretrained), encoder(pretrained)])   # cam1, cam2: separate weights
        self.kp = nn.ModuleList([SpatialSoftmax(512, keypoints), SpatialSoftmax(512, keypoints)])
        feat = 2 * keypoints + 512
        self.head = nn.Sequential(nn.Linear(2 * feat + 2, 512), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 2 * len(TARGETS)))

    def forward(self, cam1, cam2, present):
        """cam*: B x 3 x 256 x 256 normalised; present: B x 2 (1 = camera image given)"""
        feats = []
        for i, x in enumerate((cam1, cam2)):
            f = self.enc[i](x)
            v = torch.cat([self.kp[i](f), f.mean((2, 3))], 1)
            feats.append(v * present[:, i:i + 1])
        out = self.head(torch.cat([*feats, present], 1))
        mu, log_sigma = out.chunk(2, 1)
        return mu, log_sigma.clamp(-7, 3)


def to_tensor(bgr_batch):
    """list of 256x256 BGR uint8 (already prep'd) -> normalised float tensor"""
    x = np.stack(bgr_batch)[..., ::-1].astype(np.float32) / 255
    x = (x - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


class Estimator:
    """robot side: estimate(cam2_bgr, cam1_bgr=None, cam1_centre=None) -> dict (same shape as PR #11 estimators)

    cam1_centre: where the plug tip should be in cam1, in 1920x1200 pixel-boundary coordinates
    (fusion_prep.project_cam1 of the TCP pose and the taught grasp). Without it cam1 is not used.
    Frames may be any resolution with the cameras' aspect ratios (cam1 16:10, cam2 4:3)."""
    def __init__(self, checkpoint, device="cpu"):
        ck = torch.load(checkpoint, map_location=device, weights_only=False)
        self.cfg = ck["config"]
        self.net = FusionNet(pretrained=False).to(device).eval()
        self.net.load_state_dict(ck["model"])
        self.device = device
        self.scale = np.array(self.cfg["scale"], np.float32)
        self.offset = np.array(self.cfg["offset"], np.float32)

    @torch.no_grad()
    def estimate(self, cam2_bgr=None, cam1_bgr=None, cam1_centre=None):
        blank = np.zeros((fp.OUT, fp.OUT, 3), np.uint8)
        use1 = cam1_bgr is not None and cam1_centre is not None
        use2 = cam2_bgr is not None
        if not (use1 or use2):
            raise ValueError("no camera image")
        c1 = fp.prep(fp.crop(cam1_bgr, "cam1", cam1_centre, self.cfg["cam1_box"])) if use1 else blank
        c2 = fp.prep(fp.crop(cam2_bgr, "cam2", fp.CAM2_CENTRE, self.cfg["cam2_box"])) if use2 else blank
        x1, x2 = to_tensor([c1]).to(self.device), to_tensor([c2]).to(self.device)
        present = torch.tensor([[float(use1), float(use2)]], device=self.device)
        mu, ls = self.net(x1 * present[:, :1, None, None], x2 * present[:, 1:, None, None], present)
        mu = mu[0].cpu().numpy() * self.scale + self.offset
        sigma = np.exp(ls[0].cpu().numpy()) * self.scale
        out = {k: float(v) for k, v in zip(TARGETS, mu)}
        out.update({"sigma": {k: float(v) for k, v in zip(TARGETS, sigma)},
                    "views_used": [n for n, u in (("cam1", use1), ("cam2", use2)) if u],
                    "plug": self.cfg["plug"], "stage": self.cfg["stage"]})
        return out
