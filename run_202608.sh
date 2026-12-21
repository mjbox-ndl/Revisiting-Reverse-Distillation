# python main.py --save_folder ./RD_aiv_screw_256_synt50_260309_bin_01 \
#         --data_folder /media/nvme0n1p1/datasets/anomaly_datasets/aiv_mvtec/ \
#         --num_epoch 300 \
#         --synth_folder /media/nvme0n1p1/datasets/anomaly_datasets/synthetic_topo_2026/aiv_synthetic_screw_20260309/bin_01_050_00 \
#         --classes aiv_screw_3

# # # aiv screw 20260415 재실험 goodonly만
# python main.py --save_folder ./RD_aiv_screw_256_synt50_260309_bin_01_good \
#         --data_folder /media/nvme0n1p1/datasets/anomaly_datasets/aiv_mvtec/ \
#         --num_epoch 300 \
#         --synth_folder /media/nvme0n1p1/datasets/anomaly_datasets/synthetic_topo_2026/aiv_synthetic_screw_20260309/bin_01_050_00 \
#         --classes aiv_screw_3

python main.py --save_folder ./RD_screw_synt50_2608_test \
        --data_folder /media/nvme0n1p1/datasets/anomaly_datasets/mvtec/ \
        --num_epoch 280 \
        --synth_folder /media/nvme0n1p1/datasets/anomaly_datasets/synthetic_topo_2026/screw_20260227_bins/bin_050_00 \
        --classes screw