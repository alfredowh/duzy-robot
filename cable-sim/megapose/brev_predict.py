"""Run the same RGB model on all crops. Only the local scorer has reference poses."""
import json
import os
from pathlib import Path
import time

import torch
from megapose.datasets.object_dataset import RigidObjectDataset
from megapose.scripts.run_inference_on_example import (
    load_detections, load_observation_tensor, make_object_dataset, save_predictions,
)
from megapose.utils.load_model import NAMED_MODELS, load_named_model


@torch.no_grad()
def main():
    name = "megapose-1.0-RGB-multi-hypothesis"
    examples = sorted((Path(os.environ["MEGAPOSE_DATA_DIR"])/"examples").iterdir())
    objects = {}
    for folder in examples:
        obj = make_object_dataset(folder)[0]
        if obj.label in objects and obj.mesh_path.read_bytes() != objects[obj.label].mesh_path.read_bytes():
            raise ValueError(f"Different meshes for {obj.label}")
        objects[obj.label] = obj
    if len(examples) != 8 or len(objects) != 4:
        raise ValueError("Expected eight examples of four distinct objects")
    dataset = RigidObjectDataset(list(objects.values()))
    estimator = load_named_model(name, dataset, n_workers=2, bsz_images=16).cuda()
    results = {}
    for folder in examples:
        obs = load_observation_tensor(folder).cuda()
        detections = load_detections(folder)
        torch.cuda.synchronize()
        start = time.monotonic()
        prediction, _ = estimator.run_inference_pipeline(
            obs, detections=detections, **NAMED_MODELS[name]["inference_parameters"]
        )
        torch.cuda.synchronize()
        print(folder.name, round(time.monotonic() - start, 2), "s")
        save_predictions(folder, prediction)
        results[folder.name] = json.loads((folder/"outputs/object_data.json").read_text())
    print("Peak PyTorch allocation (GiB)", round(torch.cuda.max_memory_allocated()/2**30, 2))
    Path("predictions.json").write_text(json.dumps(results, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
