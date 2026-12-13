"""merge_coco.py: class-name gate, layout, val split. Run: python3 tests/test_merge_coco.py"""
import importlib.util
import json
import pathlib
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("merge_coco", HERE.parent / "40_train_c2_yolox" / "merge_coco.py")
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)


def make_set(d: pathlib.Path, n, names=("sfp_plug", "board")):
    (d / "images").mkdir(parents=True)
    cats = [{"id": i + 10, "name": c} for i, c in enumerate(names)]
    imgs, anns = [], []
    for i in range(n):
        (d / "images" / f"{i}.jpg").write_bytes(b"\xff\xd8x")
        imgs.append({"id": i, "file_name": f"{i}.jpg", "width": 100, "height": 80})
        anns.append({"id": i, "image_id": i, "category_id": cats[0]["id"], "bbox": [1, 2, 10, 20], "area": 200})
    (d / "annotations.json").write_text(json.dumps({"images": imgs, "annotations": anns, "categories": cats}))
    return d


class Merge(unittest.TestCase):
    def test_merge_layout_and_ids(self):
        with tempfile.TemporaryDirectory() as t:
            t = pathlib.Path(t)
            s, h, out = make_set(t / "s", 20), make_set(t / "h", 6), t / "out"
            self.assertEqual(mc.main(["--synth", str(s), "--hand", str(h / "annotations.json"), "--out", str(out), "--copy"]), 0)
            summ = json.loads((out / "summary.json").read_text())
            self.assertEqual(summ["val"][0], 3)  # half of 6 real images
            self.assertEqual(summ["train"][0], 20 + 3)
            tr = json.loads((out / "annotations" / "instances_train.json").read_text())
            self.assertEqual([c["name"] for c in tr["categories"]], mc.CLASSES)
            self.assertEqual({a["category_id"] for a in tr["annotations"]}, {1})  # sfp_plug -> id 1
            self.assertTrue((out / "train" / tr["images"][0]["file_name"]).is_file())

    def test_unknown_class_fails_closed(self):
        with tempfile.TemporaryDirectory() as t:
            t = pathlib.Path(t)
            s = make_set(t / "s", 3, names=("sfp_plug", "cable"))
            with self.assertRaises(SystemExit):
                mc.main(["--synth", str(s), "--out", str(t / "o")])

    def test_missing_input_refuses(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(mc.main(["--synth", t + "/nope", "--out", t + "/o"]), 2)
            self.assertEqual(mc.main(["--out", t + "/o"]), 2)
            self.assertEqual(mc.main(["--out", t + "/o", "--dry-run"]), 0)


if __name__ == "__main__":
    unittest.main()
