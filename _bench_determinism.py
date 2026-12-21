"""스레드 캡이 simplex noise 결과값을 바꾸는지 검증.

주의: Simplex_CLASS.__init__ -> newSeed() 가 np.random.randint 로 시드를 뽑으므로
객체 생성 '전에' 시드를 고정해야 두 실행이 같은 permutation 테이블을 쓴다.
"""
import os, sys, hashlib
sys.path.insert(0, "/media/nvme0n1p1/projects/AnomalyDetection/ad-dataset-generation_main/baselines/Revisiting-Reverse-Distillation")
import numpy as np, numba
from dataset.noise import Simplex_CLASS

np.random.seed(1234)          # <-- 객체 생성 전에 고정
sn = Simplex_CLASS()
np.random.seed(1234)

out = []
for i in range(5):
    h, w = 20 + i, 25 + i
    out.append(sn.rand_3d_octaves((3, h, w), 6, 0.6))

blob = np.concatenate([a.ravel() for a in out])
print(f"numba_threads={numba.get_num_threads()}")
print(f"sha256={hashlib.sha256(np.ascontiguousarray(blob)).hexdigest()[:24]}")
print(f"sum={blob.sum():.20e}  min={blob.min():.20e}  max={blob.max():.20e}  n={blob.size}")
np.save(os.environ.get("OUT_NPY", "/tmp/noise_out.npy"), blob)
