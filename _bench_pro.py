"""compute_pro 의 루프 불변 계산 검증 + 최적화판 비교.

utils/utils_test.py:216 의 threshold 루프 안에서 measure.label(mask) / regionprops 를
매 threshold 마다 다시 계산한다. 그러나 mask 는 threshold 와 무관하므로 200회 전부
같은 결과다 -> 루프 밖으로 끌어내면 동일한 값을 200배 적은 라벨링으로 얻는다.

이 스크립트는 (1) 결과가 비트 단위로 같은지, (2) 얼마나 빨라지는지 측정한다.
"""
import os, sys, time, glob

sys.path.insert(0, "/media/nvme0n1p1/projects/AnomalyDetection/ad-dataset-generation_main/baselines/Revisiting-Reverse-Distillation")

import cv2
import numpy as np
from numpy import ndarray
from skimage import measure
from sklearn.metrics import auc, roc_auc_score
from statistics import mean

cv2.setNumThreads(1)


def compute_pro_orig(masks: ndarray, amaps: ndarray, num_th: int = 200):
    """utils/utils_test.py:190 원본과 동일 로직."""
    d = {"pro": [], "fpr": [], "threshold": []}
    binary_amaps = np.zeros_like(amaps, dtype=bool)
    min_th, max_th = amaps.min(), amaps.max()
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
        d["pro"].append(mean(pros))
        d["fpr"].append(fpr)
        d["threshold"].append(th)

    pro = np.array(d["pro"])
    fpr = np.array(d["fpr"])
    pro = pro[fpr < 0.3]
    fpr = fpr[fpr < 0.3]
    if fpr.max() > 0:
        fpr = fpr / fpr.max()
    return auc(fpr, pro)


def compute_pro_hoisted(masks: ndarray, amaps: ndarray, num_th: int = 200):
    """label/regionprops 를 threshold 루프 밖으로. 나머지 연산 순서는 원본과 동일."""
    d = {"pro": [], "fpr": [], "threshold": []}
    binary_amaps = np.zeros_like(amaps, dtype=bool)
    min_th, max_th = amaps.min(), amaps.max()
    delta = (max_th - min_th) / num_th

    # threshold 와 무관한 부분: 이미지별 region 좌표/면적
    regions_per_img = []
    for mask in masks:
        regs = []
        for region in measure.regionprops(measure.label(mask)):
            regs.append((region.coords[:, 0], region.coords[:, 1], region.area))
        regions_per_img.append(regs)

    inverse_masks = 1 - masks
    inv_sum = inverse_masks.sum()

    for th in np.arange(min_th, max_th, delta):
        binary_amaps[amaps <= th] = 0
        binary_amaps[amaps > th] = 1
        pros = []
        for binary_amap, regs in zip(binary_amaps, regions_per_img):
            for a0, a1, area in regs:
                tp_pixels = binary_amap[a0, a1].sum()
                pros.append(tp_pixels / area)
        fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
        d["pro"].append(mean(pros))
        d["fpr"].append(fp_pixels / inv_sum)
        d["threshold"].append(th)

    pro = np.array(d["pro"])
    fpr = np.array(d["fpr"])
    pro = pro[fpr < 0.3]
    fpr = fpr[fpr < 0.3]
    if fpr.max() > 0:
        fpr = fpr / fpr.max()
    return auc(fpr, pro)


# ---- 실제 MVTec screw gt 마스크로 측정 (evaluation_multi_proj 은 이상 이미지 1장씩 호출) ----
gt_files = sorted(glob.glob(
    "/media/nvme0n1p1/datasets/anomaly_datasets/mvtec/screw/ground_truth/*/*.png"))[:15]
print(f"[data] gt masks = {len(gt_files)}")

rng = np.random.RandomState(0)
cases = []
for f in gt_files:
    m = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    m = (cv2.resize(m, (256, 256), interpolation=cv2.INTER_NEAREST) > 127).astype(int)
    # anomaly map: 부드러운 랜덤 맵 (region 수는 mask 로만 결정되므로 타이밍에 영향 없음)
    a = cv2.GaussianBlur(rng.rand(256, 256).astype(np.float32), (0, 0), 8)
    cases.append((m[np.newaxis, :, :], a[np.newaxis, :, :]))

t0 = time.perf_counter()
orig = [compute_pro_orig(m, a) for m, a in cases]
t_orig = time.perf_counter() - t0

t0 = time.perf_counter()
hoist = [compute_pro_hoisted(m, a) for m, a in cases]
t_hoist = time.perf_counter() - t0

same = all(o == h for o, h in zip(orig, hoist))
maxdiff = max(abs(o - h) for o, h in zip(orig, hoist))
print(f"[correct] 비트 단위 동일: {same}   최대 절대차: {maxdiff:.3e}")
print(f"[time] 원본   {t_orig:.2f}s  ({t_orig/len(cases)*1000:.0f}ms/이미지)")
print(f"[time] 최적화 {t_hoist:.2f}s  ({t_hoist/len(cases)*1000:.0f}ms/이미지)")
print(f"[time] 배율 {t_orig/t_hoist:.1f}x")
print(f"[추정] 이상 이미지 119장 기준: 원본 {t_orig/len(cases)*119:.1f}s -> 최적화 {t_hoist/len(cases)*119:.1f}s")

# roc_auc_score 비용 (test 160장 x 256x256 픽셀)
n = 160 * 256 * 256
y = rng.randint(0, 2, n)
s = rng.rand(n)
t0 = time.perf_counter()
roc_auc_score(y, s)
print(f"[roc_auc] {n:,} 픽셀 roc_auc_score = {time.perf_counter()-t0:.2f}s")
