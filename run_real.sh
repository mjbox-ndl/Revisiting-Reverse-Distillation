num_epoch=300

CUDA_VISIBLE_DEVICES=1 python main.py --save_folder ./RD_customparts_real_test_1 \
--data_folder /media/nvme0n1p1/datasets/customparts/real/256 \
--num_epoch ${num_epoch} \
--num_eval_epoch_start 270 \
--num_eval_epoch 1 \
--classes customparts

CUDA_VISIBLE_DEVICES=1 python main.py --save_folder ./RD_customparts_real_test_2 \
--data_folder /media/nvme0n1p1/datasets/customparts/real/256 \
--num_epoch ${num_epoch} \
--num_eval_epoch_start 270 \
--num_eval_epoch 1 \
--classes customparts

CUDA_VISIBLE_DEVICES=1 python main.py --save_folder ./RD_customparts_real_test_3 \
--data_folder /media/nvme0n1p1/datasets/customparts/real/256 \
--num_epoch ${num_epoch} \
--num_eval_epoch_start 270 \
--num_eval_epoch 1 \
--classes customparts
