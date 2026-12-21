num_epoch=300

CUDA_VISIBLE_DEVICES=1 python main.py --save_folder ./RD_customparts_real_synth_test_4 \
--data_folder /media/nvme0n1p1/datasets/customparts/real/256 \
--num_epoch ${num_epoch} \
--num_eval_epoch 10 \
--synth_folder /media/nvme0n1p1/datasets/customparts/synthetic/256_mask_correction/customparts \
--classes customparts

CUDA_VISIBLE_DEVICES=1 python main.py --save_folder ./RD_customparts_real_synth_test_5 \
--data_folder /media/nvme0n1p1/datasets/customparts/real/256 \
--num_epoch ${num_epoch} \
--num_eval_epoch_start 270 \
--num_eval_epoch 1 \
--synth_folder /media/nvme0n1p1/datasets/customparts/synthetic/256_mask_correction/customparts \
--classes customparts

CUDA_VISIBLE_DEVICES=1 python main.py --save_folder ./RD_customparts_real_synth_test_6 \
--data_folder /media/nvme0n1p1/datasets/customparts/real/256 \
--num_epoch ${num_epoch} \
--num_eval_epoch_start 270 \
--num_eval_epoch 1 \
--synth_folder /media/nvme0n1p1/datasets/customparts/synthetic/256_mask_correction/customparts \
--classes customparts
