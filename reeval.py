"""Re-score the 27 finished checkpoints on only the defects the synthetic data covers.

The synthetic bins contain cut-lead and damaged only, but the matrix was scored on the
full MVTec transistor test set, which also has bent_lead and misplaced. This re-runs
evaluation on good + cut_lead + damaged_case (80 of the 100 images) so the synthetic
conditions are judged on what they were actually trained for. No retraining: each run's
saved wres50_transistor.pth is loaded as-is.

'all' is recomputed too, as a check that this harness reproduces metrics_results.csv.
"""
import csv
import os
import sys

import torch

R = "/media/nvme0n1p1/projects/AnomalyDetection/ad-dataset-generation_main/baselines/Revisiting-Reverse-Distillation"
sys.path.insert(0, R)
os.environ.setdefault("RD_GPU_AUROC", "1")          # identical numbers, ~50x faster
from dataset.dataset import MVTecDataset_test, get_data_transforms   # noqa: E402
from model.de_resnet import de_wide_resnet50_2                       # noqa: E402
from model.resnet import wide_resnet50_2                             # noqa: E402
from utils.utils_test_opt import evaluation_multi_proj               # noqa: E402
from utils.utils_train import MultiProjectionLayer                   # noqa: E402

M = f"{R}/experiments_202608/transistor_matrix"
MVTEC = "/media/nvme0n1p1/datasets/anomaly_datasets/mvtec/transistor"
SUBSET = ["cut_lead", "damaged_case"]
dev = "cuda"

CONDS = [("real", None)] + [(f"synt{lv}", lv) for lv in (50, 100, 150, 200, 500, 1000, 1500, 2000)]
RUNS = [(c, s) for c, _ in CONDS for s in (111, 222, 333)]

tf, gt_tf = get_data_transforms(256, 256)
loaders = {}
for tag, types in (("all", ["all"]), ("subset", SUBSET)):
    ds = MVTecDataset_test(root=MVTEC, transform=tf, gt_transform=gt_tf, types=types)
    loaders[tag] = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False)
    print(f"  {tag}: {len(ds)} images", flush=True)

encoder, bn = wide_resnet50_2(pretrained=True)
encoder = encoder.to(dev).eval()
bn = bn.to(dev)
decoder = de_wide_resnet50_2(pretrained=False).to(dev)
proj = MultiProjectionLayer(base=64).to(dev)

out = open(f"{M}/reeval_subset.csv", "w", newline="", buffering=1)
w = csv.writer(out)
w.writerow(["run", "cond", "seed",
            "all_auroc_sp", "all_auroc_px", "all_aupro",
            "sub_auroc_sp", "sub_auroc_px", "sub_aupro"])

for cond, seed in RUNS:
    name = f"RD_transistor_{cond}_s{seed}"
    ckpt = f"{M}/{name}/transistor/wres50_transistor.pth"
    if not os.path.exists(ckpt):
        print(f"  {name}: no checkpoint", flush=True)
        continue
    sd = torch.load(ckpt, map_location=dev)
    proj.load_state_dict(sd["proj"])
    bn.load_state_dict(sd["bn"])
    decoder.load_state_dict(sd["decoder"])
    proj.eval(); bn.eval(); decoder.eval()

    res = {}
    for tag in ("all", "subset"):
        px, sp, pro = evaluation_multi_proj(encoder, proj, bn, decoder, loaders[tag], dev)
        res[tag] = (sp, px, pro)
    w.writerow([name, cond, seed, *res["all"], *res["subset"]])
    print(f"  {name:<28} all {res['all'][0]:.4f}/{res['all'][1]:.4f}/{res['all'][2]:.4f}"
          f"   subset {res['subset'][0]:.4f}/{res['subset'][1]:.4f}/{res['subset'][2]:.4f}",
          flush=True)

out.close()
print(f"\nwritten: {M}/reeval_subset.csv")
