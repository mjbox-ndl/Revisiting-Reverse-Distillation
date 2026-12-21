"""Smoke test for patched DataLoader: spawn workers, iterate a few batches, verify GPU pipeline."""
import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
os.environ["BLIS_NUM_THREADS"] = "4"
import torch
torch.set_num_threads(4)
torch.set_num_interop_threads(2)
import cv2
cv2.setNumThreads(0)

import sys
import time
import random
import numpy as np

sys.path.insert(0, '/media/nvme0n1p1/projects/AnomalyDetection/topo-2026/Revisiting-Reverse-Distillation')
from dataset.dataset import MVTecDataset_train, get_data_transforms
from model.resnet import wide_resnet50_2

def seed_worker(worker_id):
    s = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(s); random.seed(s)

def main():
    SEED = 111
    BATCH = 16
    NUM_WORKERS = 8
    N_BATCHES = 30

    print(f"[cfg] cv2.getNumThreads={cv2.getNumThreads()} torch.get_num_threads={torch.get_num_threads()}")

    data_transform, _ = get_data_transforms(256, 256)
    train_path = '/media/nvme0n1p1/projects/AnomalyDetection/topo-2026/datasets/real/screw/train'
    synth_folder = '/media/nvme0n1p1/projects/AnomalyDetection/topo-2026/datasets/synthetic/screw_2d_synthetic/50'
    train_data = MVTecDataset_train(
        root=train_path, transform=data_transform,
        real_num=-1, synth_path=synth_folder, synth_num=-1,
        augmentation=None, is_adding_noise_for_synth=False,
    )
    g = torch.Generator(); g.manual_seed(SEED)
    loader = torch.utils.data.DataLoader(
        train_data, batch_size=BATCH, shuffle=True, pin_memory=True,
        num_workers=NUM_WORKERS, persistent_workers=True, prefetch_factor=4,
        worker_init_fn=seed_worker, generator=g,
    )
    print(f"[cfg] dataset len={len(train_data)} batches/epoch={len(loader)}")

    # Optional: forward through encoder to exercise GPU
    encoder, bn = wide_resnet50_2(pretrained=True)
    encoder.cuda().eval()
    bn.cuda().eval()

    t_iter_start = time.time()
    batch_times = []
    last = time.time()
    for i, (img, img_noise, _path) in enumerate(loader):
        img = img.cuda(non_blocking=True)
        img_noise = img_noise.cuda(non_blocking=True)
        with torch.no_grad():
            _ = encoder(img)
            _ = encoder(img_noise)
        torch.cuda.synchronize()
        now = time.time()
        batch_times.append(now - last)
        last = now
        if i + 1 >= N_BATCHES:
            break
    total = time.time() - t_iter_start
    print(f"[ok] iterated {len(batch_times)} batches in {total:.2f}s "
          f"(first batch {batch_times[0]:.2f}s, mean of rest {sum(batch_times[1:])/max(1,len(batch_times)-1):.3f}s)")
    print(f"[ok] no SEGV. throughput ~ {len(batch_times)*BATCH/total:.1f} samples/sec")

if __name__ == '__main__':
    import torch.multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    mp.set_sharing_strategy('file_system')
    main()
