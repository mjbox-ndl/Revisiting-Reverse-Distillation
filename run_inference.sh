

# CUDA_VISIBLE_DEVICES=0 python inference.py --checkpoint_folder ./RD_customparts_only_real_256 \
# --data_folder /media/nvme0n1p1/datasets/customparts/real/256 \
# --classes customparts \
# --output_folder ./experiments \
# --experiment_name real_test_1

# CUDA_VISIBLE_DEVICES=0 python inference.py --checkpoint_folder ./RD_customparts_only_real_256 \
# --data_folder /media/nvme0n1p1/datasets/customparts/real/256 \
# --classes customparts \
# --output_folder ./experiments \
# --experiment_name real_test_2

# CUDA_VISIBLE_DEVICES=0 python inference.py --checkpoint_folder ./RD_customparts_only_real_256 \
# --data_folder /media/nvme0n1p1/datasets/customparts/real/256 \
# --classes customparts \
# --output_folder ./experiments \
# --experiment_name real_test_3

# CUDA_VISIBLE_DEVICES=0 python inference.py --checkpoint_folder ./RD_customparts_real_synth_256_mask_correction \
# --data_folder /media/nvme0n1p1/datasets/customparts/real/256 \
# --classes customparts \
# --output_folder ./experiments \
# --experiment_name real+synth_test_1

# CUDA_VISIBLE_DEVICES=0 python inference.py --checkpoint_folder ./RD_customparts_real_synth_256_mask_correction \
# --data_folder /media/nvme0n1p1/datasets/customparts/real/256 \
# --classes customparts \
# --output_folder ./experiments \
# --experiment_name real+synth_test_2

# CUDA_VISIBLE_DEVICES=0 python inference.py --checkpoint_folder ./RD_customparts_real_synth_256_mask_correction \
# --data_folder /media/nvme0n1p1/datasets/customparts/real/256 \
# --classes customparts \
# --output_folder ./experiments \
# --experiment_name real+synth_test_3

# CUDA_VISIBLE_DEVICES=0 python inference.py --checkpoint_folder ./RD_pill_synt200_260226_bin02_256 \
# --data_folder /media/nvme0n1p1/datasets/anomaly_datasets/mvtec/ \
# --classes pill \
# --output_folder ./experiments \
# --types all \
# --experiment_name pill_bin02_256_all

# for types in color, crack, print, all
# for types in color combined contamination crack faulty_imprint pill_type scratch all; do
#     CUDA_VISIBLE_DEVICES=0 python inference.py --checkpoint_folder ./RD_pill_synt200_260226_bin02_256 \
#     --data_folder /media/nvme0n1p1/datasets/anomaly_datasets/mvtec/ \
#     --classes pill \
#     --output_folder ./experiments \
#     --types $types \
#     --experiment_name pill_bin02_256_$types
# done
# for types in color combined contamination crack faulty_imprint pill_type scratch all; do
#     CUDA_VISIBLE_DEVICES=0 python inference.py --checkpoint_folder ./RD_pill \
#     --data_folder /media/nvme0n1p1/datasets/anomaly_datasets/mvtec/ \
#     --classes pill \
#     --output_folder ./experiments \
#     --types $types \
#     --experiment_name pill_baseline_$types
# done

for types in manipulated_front scratch_head scratch_neck thread_side thread_top all; do
    CUDA_VISIBLE_DEVICES=0 python inference.py --checkpoint_folder ./RD_screw \
    --data_folder /media/nvme0n1p1/datasets/anomaly_datasets/mvtec/ \
    --classes screw \
    --output_folder ./experiments \
    --types $types \
    --experiment_name screw_baseline_$types
done

for types in manipulated_front scratch_head scratch_neck thread_side thread_top all; do
    CUDA_VISIBLE_DEVICES=0 python inference.py --checkpoint_folder ./RD_screw_synt200_260226 \
    --data_folder /media/nvme0n1p1/datasets/anomaly_datasets/mvtec/ \
    --classes screw \
    --output_folder ./experiments \
    --types $types \
    --experiment_name screw_synth_$types
done