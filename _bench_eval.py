"""RD++ 평가(evaluation_multi_proj) 1회 비용 측정.

run_202608.sh 는 --num_eval_epoch_start 를 안 줬으므로 epoch 1 부터 280번 평가한다.
1회 비용 × 280 이 실제 학습 시간에 그대로 더해지므로 실측한다.
"""
import os, sys, time, resource

PROJ = "/media/nvme0n1p1/projects/AnomalyDetection/ad-dataset-generation_main/baselines/Revisiting-Reverse-Distillation"
sys.path.insert(0, PROJ)
os.chdir(PROJ)

import cv2
import numpy as np
import torch

if os.environ.get("BENCH_CV2_THREADS"):
    cv2.setNumThreads(int(os.environ["BENCH_CV2_THREADS"]))
if os.environ.get("BENCH_TORCH_THREADS"):
    torch.set_num_threads(int(os.environ["BENCH_TORCH_THREADS"]))

from dataset.dataset import MVTecDataset_test, get_data_transforms
from model.resnet import wide_resnet50_2
from model.de_resnet import de_wide_resnet50_2
from utils.utils_train import MultiProjectionLayer
from utils.utils_test import evaluation_multi_proj

device = "cuda"
data_transform, gt_transform = get_data_transforms(256, 256)
test_data = MVTecDataset_test(
    root="/media/nvme0n1p1/datasets/anomaly_datasets/mvtec/screw",
    transform=data_transform,
    gt_transform=gt_transform,
)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False, pin_memory=True)
print(f"[data] test images = {len(test_data)}")

encoder, bn = wide_resnet50_2(pretrained=True)
encoder, bn = encoder.to(device), bn.to(device)
encoder.eval()
decoder = de_wide_resnet50_2(pretrained=False).to(device)
proj_layer = MultiProjectionLayer(base=64).to(device)

def cpu_time():
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime

w0, c0 = time.perf_counter(), cpu_time()
auroc_px, auroc_sp, aupro_px = evaluation_multi_proj(encoder, proj_layer, bn, decoder, test_loader, device)
wall, cpu = time.perf_counter() - w0, cpu_time() - c0

print(f"[result] eval 1회: wall={wall:.1f}s  cpu={cpu:.1f}s  cores_busy={cpu/wall:.1f}")
print(f"[result] (미학습 모델이므로 점수는 무의미) px={auroc_px} sp={auroc_sp} pro={aupro_px}")
print(f"[result] 280 epoch 매 epoch 평가 시 총 평가시간 = {wall*280/3600:.1f}시간")
print(f"[result] 마지막 10 epoch만 평가 시 = {wall*10/60:.1f}분")
