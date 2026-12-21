#!/bin/bash
# transistor RD++ matrix: 3 seeds x 9 conditions = 27 runs across both 4090s.
#
#   seeds      : 111 222 333
#   conditions : real-only, synth 50 100 150 200 500 1000 1500 2000  (256px bins)
#
# main.py is single-GPU, so one run = one GPU; ad_cuda sees GPU0 only and ad_cuda_gpu1
# sees GPU1 only, hence no CUDA_VISIBLE_DEVICES.
#
# Scheduling: each GPU gets a fixed queue chosen so both finish at the same time
# (39h45m each, predicted from measured epoch times). A plain shared queue would leave
# a 1h16m gap. If reality drifts from the estimate, a GPU that empties its own queue
# steals the SMALLEST remaining job from the other queue, so neither ever idles.
#
#   ./run_matrix_202608.sh          # launch
#   ./run_matrix_202608.sh status   # progress
#   ./run_matrix_202608.sh plan     # show the queues without running anything
#
set -u
ROOT=/media/nvme0n1p1/projects/AnomalyDetection/ad-dataset-generation_main/baselines/Revisiting-Reverse-Distillation
BINS=/media/nvme0n1p1/datasets/anomaly_datasets/synthetic_topo_2026/transistor_20260821_bins
OUT=$ROOT/experiments_202608/transistor_matrix
LOCK=$OUT/_queue.lock

# level:seed, longest first. Balanced split -- see the header note.
PLAN0="2000:111 2000:222 1500:111 1000:111 500:111 500:222 200:111 150:111 50:111 50:222 50:333 0:111 0:222 0:333"
PLAN1="2000:333 1500:222 1500:333 1000:222 1000:333 500:333 200:222 200:333 150:222 150:333 100:111 100:222 100:333"

emit () {           # plan -> queue lines "label|synth_folder|seed"
    for pair in $1; do
        lv=${pair%%:*}; seed=${pair##*:}
        if [ "$lv" = "0" ]; then
            echo "RD_transistor_real_s${seed}||${seed}"
        else
            printf 'RD_transistor_synt%s_s%s|%s/bin_%03d_00_256|%s\n' "$lv" "$seed" "$BINS" "$lv" "$seed"
        fi
    done
}

TOTAL=$(( $(echo $PLAN0 $PLAN1 | wc -w) ))

case "${1:-run}" in
plan)
    echo "GPU0 (ad_cuda)      $(echo $PLAN0 | wc -w) jobs"; emit "$PLAN0" | cut -d'|' -f1 | sed 's/^/  /'
    echo "GPU1 (ad_cuda_gpu1) $(echo $PLAN1 | wc -w) jobs"; emit "$PLAN1" | cut -d'|' -f1 | sed 's/^/  /'
    exit 0 ;;
status)
    echo "done: $(find "$OUT" -name metrics_results.csv 2>/dev/null | wc -l) / $TOTAL"
    for q in 0 1; do
        echo "GPU$q remaining: $(wc -l < "$OUT/_queue_gpu$q.txt" 2>/dev/null || echo '-')"
    done
    for d in "$OUT"/RD_transistor_*/; do
        [ -d "$d" ] || continue
        n=$(basename "$d")
        if [ -f "$d/metrics_results.csv" ]; then
            printf '  %-30s DONE %s\n' "$n" "$(tail -1 "$d/metrics_results.csv")"
        else
            ep=$(tr '\r' '\n' < "$OUT/logs/$n.log" 2>/dev/null | grep -aoE '[0-9]+/300' | tail -1)
            printf '  %-30s .... %s\n' "$n" "${ep:-starting}"
        fi
    done
    exit 0 ;;
esac

mkdir -p "$OUT/logs"
emit "$PLAN0" > "$OUT/_queue_gpu0.txt"
emit "$PLAN1" > "$OUT/_queue_gpu1.txt"
echo "queued $TOTAL jobs: $(wc -l < "$OUT/_queue_gpu0.txt") on GPU0, $(wc -l < "$OUT/_queue_gpu1.txt") on GPU1"

cat > "$OUT/_worker.sh" <<'WORKER'
#!/bin/bash
set -u
ROOT=/media/nvme0n1p1/projects/AnomalyDetection/ad-dataset-generation_main/baselines/Revisiting-Reverse-Distillation
OUT=$ROOT/experiments_202608/transistor_matrix
LOCK=$OUT/_queue.lock
GPU=$1
MYQ=$OUT/_queue_gpu$GPU.txt
OTHERQ=$OUT/_queue_gpu$((1 - GPU)).txt

source /root/miniconda3/etc/profile.d/conda.sh
conda activate rdp
cd "$ROOT" || exit 1
export PYTHONUNBUFFERED=1
export WANDB_MODE=${WANDB_MODE:-online}

pop () {                      # own queue head, else steal the other queue's smallest
    exec 9>"$LOCK"; flock 9
    local job stolen=0
    job=$(head -1 "$MYQ" 2>/dev/null)
    if [ -n "$job" ]; then
        sed -i '1d' "$MYQ"
    else
        job=$(tail -1 "$OTHERQ" 2>/dev/null)
        [ -n "$job" ] && { sed -i '$d' "$OTHERQ"; stolen=1; }
    fi
    flock -u 9; exec 9>&-
    [ "$stolen" = 1 ] && echo "[gpu$GPU] STOLE a job from the other queue" >&2
    printf '%s' "$job"
}

while :; do
    job=$(pop)
    [ -z "$job" ] && break
    label=${job%%|*}; rest=${job#*|}; synth=${rest%%|*}; seed=${rest##*|}
    if [ -f "$OUT/$label/metrics_results.csv" ]; then
        echo "[gpu$GPU] skip $label (already done)"; continue
    fi
    args=(--save_folder "$OUT/$label"
          --data_folder /media/nvme0n1p1/datasets/anomaly_datasets/mvtec/
          --classes transistor --seed "$seed" --num_workers 8)
    [ -n "$synth" ] && args+=(--synth_folder "$synth")
    echo "[gpu$GPU] START $label seed=$seed synth=${synth##*/} $(date +%m-%d\ %H:%M:%S)"
    python main.py "${args[@]}" > "$OUT/logs/$label.log" 2>&1
    echo "[gpu$GPU] END   $label rc=$? $(date +%m-%d\ %H:%M:%S)"
done
echo "[gpu$GPU] both queues empty, worker exiting"
WORKER
chmod +x "$OUT/_worker.sh"

# -d detaches inside the container: no host-side client process, so the workers survive
# this shell exiting, the ssh session dropping, and the terminal closing. They stop only
# if the container is stopped or the box reboots. Output must be redirected in-container
# because -d discards stdout.
for pair in "ad_cuda 0" "ad_cuda_gpu1 1"; do
    set -- $pair
    docker exec -d "$1" bash -c "bash '$OUT/_worker.sh' $2 >> '$OUT/logs/_worker_gpu$2.log' 2>&1"
    echo "launched detached worker on $1 (GPU$2)"
done
sleep 5
echo
echo "running: $(ps -eo cmd | grep -c '[m]ain\.py') python procs"
echo "follow with: ./run_matrix_202608.sh status"
