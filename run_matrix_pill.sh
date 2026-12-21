#!/usr/bin/env bash
# pill matrix: the transistor sweep from run_matrix_v2.sh, pointed at the pill
# bins rendered 2026-08-22 (Isaac Sim, 2000 pixel-registered good/bad pairs).
#
# Nine synthetic levels x three seeds = 27 runs. The levels are nested subsets --
# bin_050_00 is a subset of bin_100_00 is a subset of ... is a subset of
# bin_2000_00 -- so the curve measures "more of the same data", not "different
# data", which is the comparison the transistor sweep was built to make. Unlike
# transistor this includes the full 2000 level: the pill bins have one.
#
#   RD_FREEZE_ENCODER=1  encoder is in no optimizer; freezing drops its stored activations
#                        and its unused backward. peak alloc 11-12 GiB -> 6.84 GiB.
#   RD_GPU_AUROC=1       pixel AUROC by torch sort instead of list.extend + sklearn.
#                        11.76 s -> 0.23 s per epoch, agrees to 2.2e-16.
#
# Two jobs per GPU (four concurrent), one shared queue, longest job first, so the
# four workers self-balance. Two and not three: measured three at once on synt2000
# leaves only ~4% of the card free, and the processes drift in and out of phase
# over 300 epochs until their peaks eventually coincide.
#
#   ./run_matrix_pill.sh          launch
#   ./run_matrix_pill.sh status   progress
#   ./run_matrix_pill.sh stop     stop workers, leave the queue intact
set -u
ROOT=/media/nvme0n1p1/projects/AnomalyDetection/ad-dataset-generation_main/baselines/Revisiting-Reverse-Distillation
BINS=/media/nvme0n1p1/datasets/anomaly_datasets/synthetic_topo_2026/pill_20260822_bins
OUT=$ROOT/experiments_202608/pill_matrix
Q=$OUT/_queue_pill.txt
LOCK=$OUT/_queue_pill.lock
SEEDS="111 222 333"
LEVELS="2000 1500 1000 500 200 150 100 50 0"   # descending; 0 == real only
TOTAL=$(( $(echo $LEVELS | wc -w) * $(echo $SEEDS | wc -w) ))

case "${1:-run}" in
status)
    echo "done: $(find "$OUT" -name metrics_results.csv 2>/dev/null | wc -l)/$TOTAL"
    echo "queue remaining: $([ -f "$Q" ] && wc -l < "$Q" || echo '-')"
    echo "workers: $(pgrep -f '[_]worker_pill.sh' | wc -l)  (expect 4)"
    for d in "$OUT"/RD_pill_*/; do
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
    for p in $(pgrep -f '[_]worker_pill.sh'); do
        ns=$(grep NSpid /proc/$p/status 2>/dev/null | awk '{print $3}')
        op=$(ps -o ppid= -p $p 2>/dev/null | tr -d ' ')
        ons=$(grep NSpid /proc/$op/status 2>/dev/null | awk '{print $3}')
        for c in ad_cuda ad_cuda_gpu1; do docker exec $c kill -9 $ns $ons 2>/dev/null; done
    done
    sleep 5
    echo "workers left: $(pgrep -f '[_]worker_pill.sh' | wc -l)  (running jobs keep going)"
    exit 0 ;;
esac

# Fail loudly here rather than 27 times inside the workers, where the only trace
# would be an assert buried in a per-job log.
for lv in $LEVELS; do
    [ "$lv" = "0" ] && continue
    b=$(printf '%s/bin_%03d_00_256' "$BINS" "$lv")
    if [ ! -d "$b/pass" ] || [ ! -d "$b/fail" ]; then
        echo "missing bin: $b" >&2; exit 1
    fi
    np=$(ls "$b/pass" | wc -l); nf=$(ls "$b/fail" | wc -l)
    if [ "$np" != "$lv" ] || [ "$nf" != "$lv" ]; then
        echo "bin_$lv: pass=$np fail=$nf, expected $lv each" >&2; exit 1
    fi
done
echo "bins verified: $LEVELS"

mkdir -p "$OUT/logs"
: > "$Q"
n=0
for lv in $LEVELS; do
    for s in $SEEDS; do
        if [ "$lv" = "0" ]; then
            label="RD_pill_real_s${s}"; synth=""
        else
            label=$(printf 'RD_pill_synt%s_s%s' "$lv" "$s")
            synth=$(printf '%s/bin_%03d_00_256' "$BINS" "$lv")
        fi
        [ -f "$OUT/$label/metrics_results.csv" ] && continue     # already finished
        echo "${label}|${synth}|${s}" >> "$Q"
        n=$((n+1))
    done
done
echo "queued $n outstanding jobs (of $TOTAL; $(find "$OUT" -name metrics_results.csv 2>/dev/null | wc -l) already done)"
[ "$n" -eq 0 ] && { echo "nothing to do"; exit 0; }

cat > "$OUT/_worker_pill.sh" <<'WORKER'
#!/bin/bash
set -u
ROOT=/media/nvme0n1p1/projects/AnomalyDetection/ad-dataset-generation_main/baselines/Revisiting-Reverse-Distillation
OUT=$ROOT/experiments_202608/pill_matrix
Q=$OUT/_queue_pill.txt
LOCK=$OUT/_queue_pill.lock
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
          --classes pill --seed "$seed" --num_workers 8)
    [ -n "$synth" ] && args+=(--synth_folder "$synth")
    echo "[$TAG] START $label seed=$seed $(date '+%m-%d %H:%M:%S')"
    python main_opt.py "${args[@]}" > "$OUT/logs/$label.log" 2>&1
    echo "[$TAG] END   $label rc=$? $(date '+%m-%d %H:%M:%S')"
done
echo "[$TAG] queue empty"
WORKER
chmod +x "$OUT/_worker_pill.sh"

for pair in "ad_cuda g0a" "ad_cuda g0b" "ad_cuda_gpu1 g1a" "ad_cuda_gpu1 g1b"; do
    set -- $pair
    docker exec -d "$1" bash -c "bash '$OUT/_worker_pill.sh' $2 >> '$OUT/logs/_worker_$2.log' 2>&1"
    echo "launched $2 on $1"
    sleep 20                      # stagger so four model loads do not peak together
done
echo
echo "python procs: $(ps -eo cmd | grep -c '[m]ain_opt\.py')"
echo "follow with: ./run_matrix_pill.sh status"
