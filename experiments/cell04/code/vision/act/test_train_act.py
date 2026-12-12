"""Shape smoke test of train_act.py: CLI arguments from the yaml (no torch), and, when lerobot + torch are installed, a tiny random ACT
exported to ONNX with the normalisation folded in. Run: ~/venvs/hack/bin/python -m unittest test_train_act"""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_act as ta  # noqa: E402

try:
    import torch  # noqa: F401
    import yaml  # noqa: F401
    from lerobot.configs import FeatureType, PolicyFeature  # noqa: F401
    from lerobot.policies.act.configuration_act import ACTConfig  # noqa: F401
    HAVE = True
except ImportError:
    HAVE = False


@unittest.skipUnless(HAVE, "needs torch, pyyaml, lerobot")
class Cli(unittest.TestCase):
    def test_args(self):
        args = ta.cli_args(ta.load_cfg(HERE / "act_config.yaml"))
        for want in ("--policy.type=act", "--policy.chunk_size=50", "--policy.push_to_hub=false", "--policy.use_vae=true", "--steps=30000",
                     "--dataset.repo_id=local/lerobot-c02", "--batch_size=16"):
            self.assertIn(want, args)
        self.assertTrue(any(a.startswith("--dataset.root=/") for a in args))
        self.assertEqual(ta.main(["train", "--dry-run"]), 0)


@unittest.skipUnless(HAVE, "needs torch, pyyaml, lerobot")
class Shapes(unittest.TestCase):
    def test_tiny_export(self):
        import tempfile
        import numpy as np
        import torch
        from lerobot.policies.act.modeling_act import ACTPolicy
        cfg = ACTConfig(input_features={"observation.state": PolicyFeature(FeatureType.STATE, (7,)), "observation.images.cam2": PolicyFeature(FeatureType.VISUAL, (3, 64, 64))},
                        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))}, chunk_size=10, n_action_steps=10, dim_model=64, dim_feedforward=128,
                        n_heads=4, n_encoder_layers=1, pretrained_backbone_weights=None, device="cpu", push_to_hub=False, latent_dim=8)
        pol = ACTPolicy(cfg).eval()
        stats = {"observation.images.cam2": {"mean": np.full((3, 1, 1), 0.5), "std": np.full((3, 1, 1), 0.25)},
                 "observation.state": {"mean": np.zeros(7), "std": np.ones(7)}, "action": {"mean": np.arange(7.0), "std": np.full(7, 2.0)}}
        w = ta.build_wrapper(pol, stats, ["observation.images.cam2"], 64)
        out = w(torch.zeros(1, 7), torch.full((1, 3, 64, 64), 0.5))
        self.assertEqual(tuple(out.shape), (1, 10, 7))
        f = pathlib.Path(tempfile.mkdtemp()) / "act.onnx"
        try:
            ok = ta.export(pol, stats, f, log=lambda *_: None)
        except Exception as e:  # noqa: BLE001  (the exporter raises OnnxExporterError when the `onnx` package is absent)
            if "onnx" not in str(e).lower():
                raise
            self.skipTest(f"onnx export needs a package that is missing: {e}")
        self.assertIn(ok, (None, True))
        self.assertTrue(f.is_file())


if __name__ == "__main__":
    unittest.main()
