#!/usr/bin/env bash
# 동시 실행 검증용 짧은 런. $1 = save_folder 접미사
python main.py --save_folder ./_concur_test_$1 \
        --data_folder /media/nvme0n1p1/datasets/anomaly_datasets/mvtec/ \
        --num_epoch 5 \
        --synth_folder /media/nvme0n1p1/datasets/anomaly_datasets/synthetic_topo_2026/screw_20260227_bins/bin_050_00 \
        --classes screw
