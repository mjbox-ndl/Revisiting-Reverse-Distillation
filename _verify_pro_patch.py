"""패치된 utils.utils_test.compute_pro 가 원본과 동일한 값을 내는지 검증.

원본 구현(pandas tail 포함)을 그대로 인라인으로 복원해 두고, 실제 gt 마스크로 비교한다.
"""
import sys, time, glob

sys.path.insert(0, "/media/nvme0n1p1/projects/AnomalyDetection/ad-dataset-generation_main/baselines/Revisiting-Reverse-Distillation")

import cv2
import numpy as np
import pandas as pd
from numpy import ndarray
from skimage import measure
from sklearn.metrics import auc
from statistics import mean

cv2.setNumThreads(1)

from utils.utils_test import compute_pro as compute_pro_patched


def compute_pro_original(masks: ndarray, amaps: ndarray, num_th: int = 200):
    """패치 이전 utils/utils_test.py:190 원본 그대로 (pandas tail 포함)."""
    d = {'pro': [], 'fpr': [], 'threshold': []}
    binary_amaps = np.zeros_like(amaps, dtype=bool)

    min_th = amaps.min()
    max_th = amaps.max()
    delta = (max_th - min_th) / num_th

    for th in np.arange(min_th, max_th, delta):
        binary_amaps[amaps <= th] = 0
        binary_amaps[amaps > th] = 1

        pros = []
        for binary_amap, mask in zip(binary_amaps, masks):
            for region in measure.regionprops(measure.label(mask)):
                axes0_ids = region.coords[:, 0]
                axes1_ids = region.coords[:, 1]
                tp_pixels = binary_amap[axes0_ids, axes1_ids].sum()
                pros.append(tp_pixels / region.area)

        inverse_masks = 1 - masks
        fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
        fpr = fp_pixels / inverse_masks.sum()

        d['pro'].append(mean(pros))
        d['fpr'].append(fpr)
        d['threshold'].append(th)
    df = pd.DataFrame(d)
    df = df[df["fpr"] < 0.3]
    df["fpr"] = df["fpr"] / df["fpr"].max()
    return auc(df["fpr"], df["pro"])


gt_files = sorted(glob.glob(
    "/media/nvme0n1p1/datasets/anomaly_datasets/mvtec/screw/ground_truth/*/*.png"))
# 결함 유형 5종을 골고루 (앞쪽만 쓰면 한 유형에 몰림)
picked = gt_files[::max(1, len(gt_files) // 20)][:20]
print(f"[data] gt masks = {len(picked)} (전체 {len(gt_files)}장 중 균등 샘플)")

rng = np.random.RandomState(0)
cases = []
for f in picked:
    m = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    m = (cv2.resize(m, (256, 256), interpolation=cv2.INTER_NEAREST) > 127).astype(int)
    a = cv2.GaussianBlur(rng.rand(256, 256).astype(np.float32), (0, 0), 8)
    cases.append((m[np.newaxis, :, :], a[np.newaxis, :, :]))

t0 = time.perf_counter()
orig = [compute_pro_original(m, a) for m, a in cases]
t_orig = time.perf_counter() - t0

t0 = time.perf_counter()
new = [compute_pro_patched(m, a) for m, a in cases]
t_new = time.perf_counter() - t0

identical = all(o == n for o, n in zip(orig, new))
maxdiff = max(abs(o - n) for o, n in zip(orig, new))
print(f"[correct] 모든 값 비트 단위 동일: {identical}   최대 절대차: {maxdiff:.3e}")
print(f"[sample ] 원본 {orig[:3]}")
print(f"[sample ] 패치 {new[:3]}")
print(f"[time] 원본 {t_orig:.2f}s -> 패치 {t_new:.2f}s  ({t_orig/t_new:.1f}x)")
print(f"[추정] 이상 이미지 119장/eval: {t_orig/len(cases)*119:.1f}s -> {t_new/len(cases)*119:.1f}s")
