"""Where does adding synthetic data actually hurt?

For every finished checkpoint this records, per test image, the image-level anomaly score
(max of the anomaly map, exactly what pr_list_sp uses). From that we get:

  * per-defect-type AUROC (that defect vs the 60 real 'good' images)
  * the score distribution on real 'good' images -- the synthetic 'pass' renders are fed
    in as NORMAL training data, so if they sit in a different domain the model's notion of
    normal widens and real normals start scoring higher
  * the separation gap between good and each defect

Writes one row per (run, image) so anything else can be sliced later.
"""
import csv
import os
import sys

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

R = "/media/nvme0n1p1/projects/AnomalyDetection/ad-dataset-generation_main/baselines/Revisiting-Reverse-Distillation"
sys.path.insert(0, R)
from dataset.dataset import MVTecDataset_test, get_data_transforms   # noqa: E402
from model.de_resnet import de_wide_resnet50_2                       # noqa: E402
from model.resnet import wide_resnet50_2                             # noqa: E402
from utils.utils_test import cal_anomaly_map                         # noqa: E402
from utils.utils_train import MultiProjectionLayer                   # noqa: E402

M = f"{R}/experiments_202608/transistor_matrix"
MVTEC = "/media/nvme0n1p1/datasets/anomaly_datasets/mvtec/transistor"
dev = "cuda"
CONDS = ["real"] + [f"synt{lv}" for lv in (50, 100, 150, 200, 500, 1000, 1500, 2000)]

tf, gt_tf = get_data_transforms(256, 256)
ds = MVTecDataset_test(root=MVTEC, transform=tf, gt_transform=gt_tf, types=["all"])
dl = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False)

encoder, bn = wide_resnet50_2(pretrained=True)
encoder = encoder.to(dev).eval()
bn = bn.to(dev)
decoder = de_wide_resnet50_2(pretrained=False).to(dev)
proj = MultiProjectionLayer(base=64).to(dev)

out = open(f"{M}/per_image_scores.csv", "w", newline="", buffering=1)
w = csv.writer(out)
w.writerow(["run", "cond", "seed", "idx", "type", "label", "score"])

for cond in CONDS:
    for seed in (111, 222, 333):
        name = f"RD_transistor_{cond}_s{seed}"
        ck = f"{M}/{name}/transistor/wres50_transistor.pth"
        if not os.path.exists(ck):
            continue
        sd = torch.load(ck, map_location=dev)
        proj.load_state_dict(sd["proj"]); bn.load_state_dict(sd["bn"])
        decoder.load_state_dict(sd["decoder"])
        proj.eval(); bn.eval(); decoder.eval()

        with torch.no_grad():
            for i, (img, gt, label, typ, _) in enumerate(dl):
                img = img.to(dev)
                inputs = encoder(img)
                feats = proj(inputs)
                outputs = decoder(bn(feats))
                amap, _ = cal_anomaly_map(inputs, outputs, img.shape[-1], amap_mode="a")
                amap = gaussian_filter(amap, sigma=4)
                t = typ[0] if isinstance(typ, (list, tuple)) else str(typ)
                w.writerow([name, cond, seed, i, t, int(label.item()), f"{float(np.max(amap)):.6f}"])
        print(f"  {name} done", flush=True)

out.close()
print(f"written: {M}/per_image_scores.csv")
