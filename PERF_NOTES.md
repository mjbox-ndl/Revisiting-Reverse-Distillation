# RD++ transistor matrix — performance investigation (2026-08-21 ~ 08-22)

Record of what was measured, what was changed, and what was deliberately **not** changed
during the 27-run transistor matrix (`experiments_202608/transistor_matrix`).

**Decision: keep the current settings. The Sinkhorn optimisation below is documented but
NOT applied**, because it alters the loss definition and the matrix is a paper-method
reproduction.

> **2026-08-24 — this file is not complete on its own.** Sections 1-5 stop at 08-22 17:59.
> The encoder-freeze fix and the concurrency measurements came an hour later and are in
> **section 6**; the file list in section 5 is superseded by **section 7**. If you are here
> to make training faster, start at section 6, and inventory `main*.py` in this
> directory and `/media/nvme0n1p1/projects/_*` for work newer than this file
> before writing anything.
>
> **Section 8 is the operational one**: the silent no-ops that have cost the most time
> here (openrsync transferring nothing, container-root defeating rm/pkill/flock, pgrep
> matching its own ssh command, detached c4d renders dying). Read it before wiring any
> multi-host pipeline.

---

## 1. Changes that WERE applied

All four are numerically neutral to the training algorithm. `main.py.bak_*` backups exist.

| # | Change | Why | Effect on results |
|---|---|---|---|
| 1 | `--num_workers` default 8, `persistent_workers`, `prefetch_factor=4`, `worker_init_fn` | DataLoader ran with `num_workers=0`, serialising decode with training | **RNG realisation differs** (each worker has its own stream) — equivalent to a different seed, not a method change. Distribution unchanged. |
| 2 | `NUMBA_THREADING_LAYER=workqueue`, `NUMBA_NUM_THREADS=1` (set in `main.py` before numba import) | `dataset/noise.py` uses numba `@njit/prange`; its default threading layer is not fork-safe, so all 8 workers segfaulted immediately | none |
| 3 | `cv2.setNumThreads(0)` in parent + `seed_worker` | cv2 spawns a 64-thread pool; forked workers inherited it and crashed | none |
| 4 | `plt.close('all')` after `savefig` | `plt.subplots()` every epoch, never closed → ~600 figures over 300 epochs, RSS 5.9 GB | none (plotting only). RSS 5.9 GB → 3.2 GB |
| 5 | `loss.detach().cpu().item()` → `.detach().double()`, one `float()` per epoch | 3 GPU syncs per batch = 417 per epoch, each stalling the main thread | none — the three running-loss variables are used **only** at the `loss_*.append(...)` and `wandb.log(...)` lines; they never reach `backward()` or `optimizer.step()`. `.double()` keeps float64 accumulation so values are bit-identical to `.item()`. |

Data: synthetic bins were pre-resized 512 → 256 (`bin_*_00_256`). The loader forces
`cv2.resize(..., (256,256))` regardless, so the only difference is uint8 rounding —
verified max pixel delta **0.002 (= 0.5/255)**.

---

## 2. Where the time actually goes

Measured with per-op `torch.cuda.synchronize()` instrumentation, real-only config,
24 epochs, values stable to within 3%:

| op | s/epoch | share |
|---|---:|---:|
| **`proj_loss` (geomloss Sinkhorn)** | **4.34** | **59%** |
| `backward` (incl. backprop through the Sinkhorn graph) | 1.74 | 24% |
| `encoder` x2 | 0.30 | 4% |
| `decoder` | 0.20 | 3% |
| `proj_layer` | 0.14 | 2% |
| h2d / distill loss / optimizer / accumulation | 0.10 | 1% |

Ruled out by direct measurement, in this order:

- **disk I/O** — nvme1n1 at 3 MB/s, `%util` 0.58, `iowait` 0%; dataset fits in page cache
- **CPU capacity** — 64 logical cores (Threadripper 7970X, 32C/64T); only ~2 busy,
  system 97% idle. Cores 32/34 at 74–82% are the two jobs' main threads
- **DataLoader** — `t_data` = **0.19 s/epoch**; 8 workers deliver 358 img/s against a
  31.5 samples/s demand (11.4x headroom). Pre-resizing the 1024px MVTec data or packing
  it into HDF5 would save at most 6.5 s/epoch of work that is **already hidden**
- **GPU thermal/power** — 57–70 °C, 165 W of 450 W, 2605–2619 MHz, throttle reasons `0x0`
- **`compute_pro` (AUPRO)** — 1.24 s of the 22.3 s eval (6%); an 8-process pool makes it
  6.5x faster with bit-identical output, but that is ~1% of an epoch. Not worth it.
- **matplotlib leak** — fixed (see §1.4); was real but not the cause of the slowdown
- **"progressive slowdown"** — does not exist. A 35-epoch instrumented run gave
  92.9 s (epochs 1–12) vs 93.4 s (epochs 13–34). What looked like degradation was
  `t_eval` variance (13.8–27.4 s) sampled over 3–4 epoch windows.

---

## 3. The Sinkhorn finding (documented, NOT applied)

`utils/utils_train.py: Revisit_RDLoss`:

```python
geomloss.SamplesLoss(loss='sinkhorn', p=2, blur=0.05,
                     diameter=10000000, scaling=0.95, ...)
```

`diameter=1e7` with `scaling=0.95`, `blur=0.05` makes geomloss anneal epsilon over
`log(blur/diameter)/log(scaling)` ≈ **372 steps**, three calls per batch → >1100
sequential 16x16 updates. Tiny kernels, so the GPU idles (sm 17–46%) while the main
thread pegs one core launching them. The real data is a softmax output whose diameter
is <= 1; 1e7 is arbitrary.

### The term contributes nothing

| measurement | value |
|---|---|
| `loss_ssot` on real transistor features (8 batches) | **-4.19e-11** (sign flips per batch) |
| share of `L_proj` (0.000400) | **0.0000%** |
| `L_proj` share of `total_loss` (7.44, from wandb) | 0.16% |
| **‖∂loss_ssot/∂θ‖ / ‖∂total/∂θ‖** | **2.50e-13** |
| float32 epsilon | 1.19e-07 |

The gradient is **~475,000x below float32 resolution** — it cannot move a weight.
Cause is structural: `softmax` over ~1e6 dimensions makes every vector near-uniform
(~1e-6 per entry), so the Sinkhorn divergence between two of them is numerically zero.

### Variant benchmark (real-only, seed 333, 20 epochs each, identical conditions)

| variant | s/epoch | speedup | AUROC_sp @20 |
|---|---:|---:|---:|
| `default` (current) | 16.80 | 1.00x | 0.9146 |
| `autodiam` (`diameter=None`) | 13.55 | 1.24x | 0.9646 |
| `fastscale` (`diameter=1, scaling=0.5`) | 13.15 | 1.28x | 0.9662 |
| `off` (term removed) | 13.30 | 1.26x | 0.9642 |

The AUROC spread is **training noise, not a quality difference** — `default` itself went
0.9587 (e10) → 0.9625 (e15) → 0.9146 (e20), and completed runs oscillate by ±0.03 between
epochs. With a 1e-13 gradient the trajectories diverge through floating-point chaos, not
through any change in the objective.

### Projected saving if applied

Saving is a flat **232 ms/batch**, so it scales with batch count:

| condition | batches | current | autodiam | reduction |
|---|---:|---:|---:|---:|
| real only | 14 | 19.1 s | 15.8 s | -17.3% |
| synt500 | 45 | 38.8 | 28.4 | -26.8% |
| synt1500 | 108 | 78.9 | 53.8 | -31.8% |
| synt2000 | 139 | 98.6 | 66.4 | -32.7% |

Whole remaining matrix (measured 2026-08-22 17:38, 3/27 done):
**34.5 h → 26.4 h, i.e. -23.5% (8.1 h saved)**.

### Why it was not applied

`autodiam` changes the loss definition, and this matrix is a reproduction of the paper's
method. The speedup is real and the numerical impact is provably nil, but mixing settings
across runs — or restating the method — is a scientific decision, not a performance one.

**To apply later**, everything is in place and production files are untouched:

```bash
# main_exp.py + utils/utils_train_exp.py are copies with a runtime switch
RD_SINKHORN_MODE=autodiam python main_exp.py ...    # default | autodiam | fastscale | off
RD_MAX_EPOCH=20 ...                                  # optional epoch cap for quick A/B
```

---

## 4. Where the 22.3 s eval goes  (resolved 2026-08-22)

An earlier note here claimed transistor eval was 2.7x slower per image than screw
(0.223 vs 0.081 s/img). **That comparison was wrong**: the screw figure came from the
tqdm bar, which wraps only the dataloader loop, while the transistor figure came from
instrumentation around the whole `evaluation_multi_proj` call. `roc_auc_score` runs
*after* the loop and is not in the bar.

Actual breakdown for transistor (100 test images):

| part | s/epoch | share of eval |
|---|---:|---:|
| **`roc_auc_score` over all pixels** | **9.0** | **40%** |
| dataloader loop (forward + `cal_anomaly_map`) | ~12.1 | 54% |
| `compute_pro` (AUPRO) | 1.24 | 6% |

`gt_list_px` / `pr_list_px` hold every pixel of every test image: 100 x 256 x 256 =
**6.6 M** elements, which sklearn sorts single-threaded once per epoch. Measured
directly: 9.01 s at 6.6 M px (and 18.98 s at screw's 10.5 M px). That is ~10% of a
93 s epoch, spent every epoch.

Both categories are 1024x1024 on disk, so resolution is not a factor:

| | resolution | test | good / anomalous | regions per mask |
|---|---|---:|---|---:|
| transistor | 1024x1024 | 100 | 60 / 40 | 1.1 |
| screw | 1024x1024 | 160 | 41 / 119 | 1.1 |

### Pre-scaling the real MVTec data to 256 — not worth it

The synthetic bins are pre-resized; the real train/test images are still 1024px and are
resized every epoch. Measured ceiling:

| | current | if pre-resized | saving |
|---|---:|---:|---:|
| test, 100 imgs | 20.0 ms/img = 2.0 s | 0.1 s | <= 1.9 s |
| train, 213 imgs | 22.4 ms/img = 4.8 s | 0.2 s | 0 — already hidden (`t_data` = 0.19 s) |

Under 2% of an epoch, and mostly hidden by the 8 workers. The real cost is the
`roc_auc_score` above, which is independent of the source resolution (it operates on the
256x256 anomaly maps).

### Remaining lever

Computing the pixel AUROC on the GPU (sort-based AUC in torch) would recover most of the
9 s. Mathematically identical up to float error, but it touches metric code and needs
verification, so it was not attempted while the matrix was running.

## 5. Files

| path | purpose |
|---|---|
| `main.py` | production, with changes §1 |
| `main.py.bak_before_itemfix`, `main.py.bak_20260822` | backups |
| `main_exp.py`, `utils/utils_train_exp.py` | Sinkhorn variant switch (`RD_SINKHORN_MODE`) |
| `main_prof.py` | phase-level timers (data/compute/eval/plot/save) |
| `main_prof2.py` | op-level timers inside the training loop |
| `run_matrix_202608.sh` | matrix launcher (`run` / `status` / `plan`) |

---

## 6. Encoder freeze + concurrency  (2026-08-22 19:00, applied 2026-08-24)

> **Read this before optimising anything here.** §1-§5 above were written at 17:59 on 08-22;
> `main_opt.py` landed at 19:00 and is **not** mentioned in them. On 08-24 that gap cost a
> re-derivation of the whole finding from scratch. The file list in §5 is now stale — see §7.

### The problem

`main.py:200-201`

```python
inputs = encoder(img)
inputs_noise = encoder(img_noise)
```

The encoder is `.eval()` and appears in **neither** optimizer (`optimizer_proj` = proj_layer,
`optimizer_distill` = decoder + bn), but its parameters still have `requires_grad=True`. So
autograd builds a graph through **two** wide_resnet50_2 forward passes, retains their
activations, computes encoder gradients in `backward()`, and discards them. Nothing consumes
them: they are never stepped and never zeroed.

### The fix

`main_opt.py`, `RD_FREEZE_ENCODER=1`:

```python
for _p in encoder.parameters():
    _p.requires_grad_(False)
```

Gradients w.r.t. proj/bn/decoder are unaffected — the encoder is strictly upstream of them, so
stopping autograd at the encoder output changes nothing that is optimised.

### Verified identical, not approximately

`_optexp/base.log` (unfrozen) vs `_optexp/opt.log` (frozen + `RD_GPU_AUROC=1`), seed 333,
10 epochs, same data:

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| base Sample AUROC | 0.6021 | 0.8821 | 0.8733 | 0.9442 | 0.7458 | 0.9492 | 0.9458 | 0.9463 | 0.9583 | 0.9587 |
| opt Sample AUROC | 0.6021 | 0.8821 | 0.8733 | 0.9442 | 0.7458 | 0.9492 | 0.9458 | 0.9463 | 0.9583 | 0.9587 |

Pixel AUROC and AUPRO match on all 10 as well. Re-confirmed 08-24 against a live matrix run
(`run_real_s111`, seed 111): epochs 1-3 gave 0.7150 / 0.8700 / 0.8992 either way.

Unlike the Sinkhorn change in §3, this alters **no** loss definition, so there is no reason not
to apply it.

| | before | after |
|---|---:|---:|
| peak allocation | ~12 GB | **6.84 GiB** |
| s/epoch (real only) | 15.10 | **9.46** |

### RD_GPU_AUROC=1

`utils/utils_test_opt.py` computes the pixel AUROC as a Mann-Whitney U with mid-ranks on the
GPU instead of `sklearn.roc_auc_score` over 6.6 M elements — the 9 s/epoch identified in §4.
Same 10/10 match above. Affects `auroc_px` only; `auroc_sp` never went through it.

### Concurrency ceiling: 2 jobs per 24 GB card

6.84 GiB peak is what makes a second job fit. Measured:

| configuration | s/epoch per job | aggregate | GPU high-water |
|---|---:|---:|---:|
| synt2000 x 1 (`_scale`) | 64.6 | 1.00x | ~7.7 GB |
| real x 2 (`_optexp/dualA,dualB`) | 10.2 -> 11.2 | 1.82x | ~15.4 GB |
| synt2000 x 3 (`_scale3`) | 108.8 | 1.78x | **23,532 / 24,564 MiB** |

Three jobs run without OOM but buy nothing: aggregate throughput saturates at two, because the
GPU is already at ~95% SM. At one job per GPU the card sits at **38-46%** — that idle fraction,
not the clock, is what the second job is buying.

**Use 2 per GPU.** Three leaves ~1 GB of headroom for no gain.

### Applied to the 27-run confirmation matrix (08-24)

`_matrix27/_worker.sh`: `main_opt.py` + both switches, four workers (two per GPU), and a
failed job goes back on the queue once in case contention does produce an OOM.
Projected 40 h -> ~14 h.

## 7. Files (supersedes §5)

| path | purpose |
|---|---|
| `main.py` | production, changes §1 only — **not** the fastest path |
| `main_opt.py` | **use this**: `RD_FREEZE_ENCODER`, `RD_GPU_AUROC`, `RD_MAX_EPOCH` |
| `utils/utils_test_opt.py` | GPU pixel AUROC, used by `main_opt.py` |
| `main_exp.py`, `utils/utils_train_exp.py` | Sinkhorn variant switch (`RD_SINKHORN_MODE`) |
| `main_mem.py` | 08-24 re-derivation of the freeze via `torch.no_grad()`; redundant with `main_opt.py`, kept only as a second independent confirmation |
| `main_fast.py` | byte-identical copy of `main.py`; no optimisation in it despite the name |
| `main_prof.py`, `main_prof2.py` | phase- and op-level timers |
| `main.py.bak_before_itemfix`, `main.py.bak_20260822` | backups |
| `run_matrix_202608.sh` | original matrix launcher |
| `/media/nvme0n1p1/projects/_optexp` | freeze A/B + 2-way concurrency evidence |
| `/media/nvme0n1p1/projects/_scale`, `_scale3` | 1-way and 3-way concurrency evidence |
| `/media/nvme0n1p1/projects/_matrix27` | 27-run confirmation matrix (improved render settings) |

---

## 8. Silent no-ops: the failure mode of this pipeline  (2026-08-24)

Everything below cost real GPU time and **none of it raised an error**. The pipeline runs
win render -> mac -> local1 -> bins -> training, and every stage downstream of a no-op accepts
empty input. `main.py` in particular takes a missing `--synth_folder` and prints
`Synthetic data: 0` without complaint.

### 8.1 openrsync silently transferred nothing — 21 runs wasted

macOS ships `openrsync`, not GNU rsync. It rejects `--info=none` (and `--info=stats2`):

```
rsync: unrecognized option `--info=none'   # exit 1, zero files moved
```

`fetch_chunk` discarded that exit code, so `m27_A` and `m27_B1` stayed empty on local1, every
bin was skipped, and **21 of the 27 matrix runs trained on 213 real images and 0 synthetic**.
The tell was in the results, not the logs: every scale collapsed onto the real-only score, so
all three seeds gave the same three numbers at every scale.

    seed 111 -> 0.9875     seed 222 -> 0.9896     seed 333 -> 0.9908   (identical at 50..1000)

The log said so plainly and nobody read it: `staged A: good=0 bad=0`.

Three layers had to change, because fixing only the transfer would have let the next variant
through:

| layer | before | now |
|---|---|---|
| transfer | `rsync -a --info=none`, exit ignored | plain `rsync -a`, exit checked, **png count compared to 1000** |
| `stage_matrix27.py` | `print("skip bin_N")` and continue | `raise SystemExit("FATAL bin_N")` |
| worker | passes `--synth_folder` unconditionally | counts `bin$n/pass`, refuses to train if != n |

### 8.2 Container-root ownership defeats host-side commands

`ad_cuda` / `ad_cuda_gpu1` run as root with `/media` mounted, so everything they create is
root-owned while the ssh session is `jbmoon`. This bit three times in one session:

| command | what actually happened |
|---|---|
| `pkill -f '_worker.sh'` | exit 0, workers still running, kept pulling jobs |
| `flock <lockfile>` | Permission denied — queue serialisation gone |
| `rm -rf run_synth*` | Permission denied per file; **stale invalid runs left in place**, and a later status check read them as completed runs |

Go back in through the container:

```bash
docker exec ad_cuda rm -rf <path>
ns=$(grep NSpid /proc/<hostpid>/status | awk '{print $3}')   # host PID -> namespace PID
docker exec ad_cuda kill -9 $ns
docker exec ad_cuda chmod 666 <shared file>
```

### 8.3 pgrep patterns match the ssh command that carries them

`ssh local1 "pgrep -cf 'main.py --save_folder'"` matches the `bash -c` running it, so the count
never reaches zero and a wait loop never exits. Same for `pgrep -f '_worker.sh [01]$'`. Use a
bracket so the pattern text differs from what it matches:

```bash
pgrep -cf '[m]ain\.py --save_folder'
pgrep -cf '[_]worker.sh [01]$'
```

(An earlier variant of this killed its own shell: `pkill -f "main.py"` matched itself.)

### 8.4 Detached c4d renders die with the ssh session

`Start-Process -WindowStyle Hidden` over ssh: Commandline.exe initialises, logs the plugin
banner, never reaches `Loading Project`, and exits when the session closes. The output dir stays
empty, which downstream is indistinguishable from a slow render. Every render that has ever
worked here was launched with a **blocking** `ssh win "cmd /c ...\render.bat"` held open for its
full duration. Guard: after launching, wait ~4 min and require `Loading Project` in render.log.

Two earlier "final" renders also silently reused old frames and produced byte-identical numbers
— once because a PowerShell `-replace` never changed the output path, once because resetting the
output dir deleted the config the generator needed, so scene generation died and the render
proceeded over stale files.

### 8.5 The rule

Assert the **observable count** at every stage boundary, and make it fatal. Exit codes are not
enough on this pipeline.

```bash
got=$(ls "$dst" | wc -l); [ "$got" = "$want" ] || { echo "FATAL: $got != $want"; exit 1; }
```

And when a result looks suspiciously clean — identical values across conditions that should
differ — suspect a no-op before believing the number.
