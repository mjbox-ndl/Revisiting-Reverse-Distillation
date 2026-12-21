#!/usr/bin/env bash
# transistor matrix, phase 2: the 22 runs that are still outstanding, on main_opt.py
# with two jobs per GPU (four concurrent).
#
# Verified before switching: main_opt.py reproduces main.py exactly -- 10 epochs of
# Sample AUROC / Pixel AUROC / AUPRO matched to the printed precision, so the 5 runs
# already finished on main.py do not need redoing.
#   RD_FREEZE_ENCODER=1  encoder is in no optimizer; freezing drops its stored activations
#                        and its unused backward. peak alloc 11-12 GiB -> 6.84 GiB.
#   RD_GPU_AUROC=1       pixel AUROC by torch sort instead of list.extend + sklearn.
#                        11.76 s -> 0.23 s per epoch, agrees to 2.2e-16.
#
# Two per GPU, not three: measured three at once on synt2000 leaves only 1,032 MiB
# (4.2%) of headroom, and the three processes drift in and out of phase over 300 epochs,
# so their peaks eventually coincide. Two leaves ~8.9 GiB.
#
# One shared queue, longest job first, so four workers self-balance.
#   ./run_matrix_v2.sh          launch
#   ./run_matrix_v2.sh status   progress
#   ./run_matrix_v2.sh stop     stop workers, leave the queue intact
set -u
ROOT=/media/nvme0n1p1/projects/AnomalyDetection/ad-dataset-generation_main/baselines/Revisiting-Reverse-Distillation
BINS=/media/nvme0n1p1/datasets/anomaly_datasets/synthetic_topo_2026/transistor_20260821_bins
OUT=$ROOT/experiments_202608/transistor_matrix
Q=$OUT/_queue_v2.txt
LOCK=$OUT/_queue_v2.lock
SEEDS="111 222 333"
LEVELS="1500 1000 500 200 150 100 50 0"      # descending; 0 == real only

case "${1:-run}" in
status)
    echo "done: $(find "$OUT" -name metrics_results.csv | wc -l)/27"
    echo "queue remaining: $(wc -l < "$Q" 2>/dev/null || echo '-')"
    echo "workers: $(pgrep -fc '[_]worker_v2.sh' || echo 0)  (expect 4)"
    for d in "$OUT"/RD_transistor_*/; do
        [ -d "$d" ] || continue
        n=$(basename "$d")
        if [ -f "$d/metrics_results.csv" ]; then
            printf '  %-30s DONE %s\n' "$n" "$(tail -1 "$d/metrics_results.csv")"
        else
            ep=$(tr '\r' '\n' < "$OUT/logs/$n.log" 2>/dev/null | grep -aoE '[0-9]+/300' | tail -1)
            [ -n "$ep" ] && printf '  %-30s .... %s\n' "$n" "$ep"
        fi
    done
    exit 0 ;;
stop)
    for p in $(pgrep -f '[_]worker_v2.sh'); do
        ns=$(grep NSpid /proc/$p/status 2>/dev/null | awk '{print $3}')
        op=$(ps -o ppid= -p $p 2>/dev/null | tr -d ' ')
        ons=$(grep NSpid /proc/$op/status 2>/dev/null | awk '{print $3}')
        for c in ad_cuda ad_cuda_gpu1; do docker exec $c kill -9 $ns $ons 2>/dev/null; done
    done
    sleep 5
    echo "workers left: $(pgrep -fc '[_]worker_v2.sh' || echo 0)  (running jobs keep going)"
    exit 0 ;;
esac

mkdir -p "$OUT/logs"
: > "$Q"
n=0
for lv in $LEVELS; do
    for s in $SEEDS; do
        if [ "$lv" = "0" ]; then
            label="RD_transistor_real_s${s}"; synth=""
        else
            label=$(printf 'RD_transistor_synt%s_s%s' "$lv" "$s")
            synth=$(printf '%s/bin_%03d_00_256' "$BINS" "$lv")
        fi
        [ -f "$OUT/$label/metrics_results.csv" ] && continue     # already finished
        echo "${label}|${synth}|${s}" >> "$Q"
        n=$((n+1))
    done
done
echo "queued $n outstanding jobs (of 27; $(find "$OUT" -name metrics_results.csv | wc -l) already done)"

cat > "$OUT/_worker_v2.sh" <<'WORKER'
#!/bin/bash
set -u
ROOT=/media/nvme0n1p1/projects/AnomalyDetection/ad-dataset-generation_main/baselines/Revisiting-Reverse-Distillation
OUT=$ROOT/experiments_202608/transistor_matrix
Q=$OUT/_queue_v2.txt
LOCK=$OUT/_queue_v2.lock
TAG=$1

source /root/miniconda3/etc/profile.d/conda.sh
conda activate rdp
cd "$ROOT" || exit 1
export PYTHONUNBUFFERED=1
export WANDB_MODE=${WANDB_MODE:-online}
export RD_FREEZE_ENCODER=1 RD_GPU_AUROC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation drift

pop () {
    exec 9>"$LOCK"; flock 9
    local job; job=$(head -1 "$Q" 2>/dev/null)
    [ -n "$job" ] && sed -i '1d' "$Q"
    flock -u 9; exec 9>&-
    printf '%s' "$job"
}

while :; do
    job=$(pop)
    [ -z "$job" ] && break
    label=${job%%|*}; rest=${job#*|}; synth=${rest%%|*}; seed=${rest##*|}
    if [ -f "$OUT/$label/metrics_results.csv" ]; then
        echo "[$TAG] skip $label"; continue
    fi
    args=(--save_folder "$OUT/$label"
          --data_folder /media/nvme0n1p1/datasets/anomaly_datasets/mvtec/
          --classes transistor --seed "$seed" --num_workers 8)
    [ -n "$synth" ] && args+=(--synth_folder "$synth")
    echo "[$TAG] START $label seed=$seed $(date '+%m-%d %H:%M:%S')"
    python main_opt.py "${args[@]}" > "$OUT/logs/$label.log" 2>&1
    echo "[$TAG] END   $label rc=$? $(date '+%m-%d %H:%M:%S')"
done
echo "[$TAG] queue empty"
WORKER
chmod +x "$OUT/_worker_v2.sh"

for pair in "ad_cuda g0a" "ad_cuda g0b" "ad_cuda_gpu1 g1a" "ad_cuda_gpu1 g1b"; do
    set -- $pair
    docker exec -d "$1" bash -c "bash '$OUT/_worker_v2.sh' $2 >> '$OUT/logs/_worker_$2.log' 2>&1"
    echo "launched $2 on $1"
    sleep 20                      # stagger so four model loads do not peak together
done
echo
echo "python procs: $(ps -eo cmd | grep -c '[m]ain_opt\.py')"
echo "follow with: ./run_matrix_v2.sh status"
