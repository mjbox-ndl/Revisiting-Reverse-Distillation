"""RD++ 데이터로더 CPU 병목 측정. run_202608.sh 와 동일한 데이터 구성.

측정: 20 배치 로딩 wall time, 프로세스 CPU time, 스레드 설정값.
CPU_time / wall_time = 실제로 점유한 코어 수.
"""
import os, sys, time, resource

PROJ = "/media/nvme0n1p1/projects/AnomalyDetection/ad-dataset-generation_main/baselines/Revisiting-Reverse-Distillation"
sys.path.insert(0, PROJ)
os.chdir(PROJ)

import cv2
import numpy as np
import torch
from dataset.dataset import MVTecDataset_train, get_data_transforms

NW = int(os.environ.get("BENCH_NUM_WORKERS", "0"))
NBATCH = int(os.environ.get("BENCH_NBATCH", "20"))
if os.environ.get("BENCH_CV2_THREADS"):
    cv2.setNumThreads(int(os.environ["BENCH_CV2_THREADS"]))
if os.environ.get("BENCH_TORCH_THREADS"):
    torch.set_num_threads(int(os.environ["BENCH_TORCH_THREADS"]))

data_transform, gt_transform = get_data_transforms(256, 256)
train_data = MVTecDataset_train(
    root="/media/nvme0n1p1/datasets/anomaly_datasets/mvtec/screw/train",
    transform=data_transform,
    real_num=-1,
    synth_path="/media/nvme0n1p1/datasets/anomaly_datasets/synthetic_topo_2026/screw_20260227_bins/bin_050_00",
    synth_num=-1,
    augmentation=None,
    is_adding_noise_for_synth=False,
)
loader = torch.utils.data.DataLoader(
    train_data, batch_size=16, shuffle=True, pin_memory=True, num_workers=NW
)

try:
    import numba
    nb_threads = numba.get_num_threads()
except Exception as e:
    nb_threads = f"n/a ({e})"

print(f"[cfg] num_workers={NW}  cv2.getNumThreads={cv2.getNumThreads()}  "
      f"torch.get_num_threads={torch.get_num_threads()}  numba.get_num_threads={nb_threads}")
print(f"[cfg] OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}  "
      f"NUMBA_NUM_THREADS={os.environ.get('NUMBA_NUM_THREADS')}")
print(f"[data] len={len(train_data)}  batches/epoch={len(loader)}")

# 첫 배치는 numba JIT 컴파일 포함 -> 워밍업으로 제외
it = iter(loader)
t0 = time.perf_counter()
b = next(it)
print(f"[warmup] first batch (numba JIT 포함): {time.perf_counter()-t0:.2f}s")

def cpu_time():
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime)

w0, c0 = time.perf_counter(), cpu_time()
n = 0
for i, batch in enumerate(it):
    n += 1
    if n >= NBATCH:
        break
wall = time.perf_counter() - w0
cpu = cpu_time() - c0

print(f"[result] {n} batches: wall={wall:.2f}s  cpu={cpu:.2f}s  "
      f"cores_busy={cpu/wall:.1f}  per_batch={wall/n*1000:.0f}ms")
print(f"[result] 추정 epoch 데이터로딩 시간 = {wall/n*len(loader):.1f}s "
      f"({len(loader)} batches)")
