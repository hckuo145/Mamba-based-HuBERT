##### Generate Dataset Manifest #####
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/wav2vec/wav2vec_manifest.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/valid \
#     --dest /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest --ext flac --valid-percent 0
# mv /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/train.tsv /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/valid.tsv

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/wav2vec/wav2vec_manifest.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/train \
#     --dest /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest --ext flac --valid-percent 0



##### Hubert Preprocessing - Iter 1 #####
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_mfcc_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ valid 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/mfcc
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_mfcc_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ train 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/mfcc

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/learn_kmeans.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/mfcc train 1 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/mfcc/kmeans.ckpt 100 --percent -1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/mfcc valid /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/mfcc/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/mfcc
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/mfcc train /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/mfcc/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/mfcc

# nshard=1
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/mfcc/valid_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/mfcc/valid.km
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/mfcc/train_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/mfcc/train.km

# for x in $(seq 0 $((100 - 1))); do
#   echo "$x 1"
# done >> /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/mfcc/dict.km.txt



##### Hubert-Trans-small Preprocessing - Iter 2 #####
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ valid \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_trans_small_iter1/checkpoints/checkpoint_best.pt 6 1 0                                \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_small_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ train \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_trans_small_iter1/checkpoints/checkpoint_best.pt 6 1 0                                \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_small_iter1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/learn_kmeans.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_small_iter1 train 1 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_small_iter1/kmeans.ckpt 500 --percent 0.1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_small_iter1 valid /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_small_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_small_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_small_iter1 train /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_small_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_small_iter1

# nshard=1
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_small_iter1/valid_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_small_iter1/valid.km
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_small_iter1/train_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_small_iter1/train.km
# 
# for x in $(seq 0 $((500 - 1))); do
#   echo "$x 1"
# done >> /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_small_iter1/dict.km.txt



##### Hubert-Trans-base Preprocessing - Iter 2 #####
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ valid \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_trans_base_iter1/checkpoints/checkpoint_best.pt 6 1 0                                \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_base_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ train \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_trans_base_iter1/checkpoints/checkpoint_best.pt 6 1 0                                \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_base_iter1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/learn_kmeans.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_base_iter1 train 1 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_base_iter1/kmeans.ckpt 500 --percent 0.1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_base_iter1 valid /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_base_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_base_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_base_iter1 train /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_base_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_base_iter1

# nshard=1
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_base_iter1/valid_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_base_iter1/valid.km
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_base_iter1/train_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_base_iter1/train.km

# for x in $(seq 0 $((500 - 1))); do
#   echo "$x 1"
# done >> /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_trans_base_iter1/dict.km.txt



##### Hubert-Mamba-small Preprocessing - Iter 2 #####
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ valid \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_mamba_small_iter1/checkpoints/checkpoint_best.pt 6 1 0                                                       \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_small_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ train \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_mamba_small_iter1/checkpoints/checkpoint_best.pt 6 1 0                                                       \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_small_iter1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/learn_kmeans.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_small_iter1 train 1 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_small_iter1/kmeans.ckpt 500 --percent 0.1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_small_iter1 valid /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_small_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_small_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_small_iter1 train /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_small_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_small_iter1
# 
# nshard=1
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_small_iter1/valid_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_small_iter1/valid.km
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_small_iter1/train_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_small_iter1/train.km
# 
# for x in $(seq 0 $((500 - 1))); do
#   echo "$x 1"
# done >> /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_small_iter1/dict.km.txt



##### Hubert-Mamba-base Preprocessing - Iter 2 #####
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ valid \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_mamba_base_iter1/checkpoints/checkpoint_best.pt 6 1 0                                \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_base_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ train \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_mamba_base_iter1/checkpoints/checkpoint_best.pt 6 1 0                                \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_base_iter1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/learn_kmeans.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_base_iter1 train 1 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_base_iter1/kmeans.ckpt 500 --percent 0.1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_base_iter1 valid /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_base_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_base_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_base_iter1 train /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_base_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_base_iter1

# nshard=1
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_base_iter1/valid_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_base_iter1/valid.km
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_base_iter1/train_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_base_iter1/train.km

# for x in $(seq 0 $((500 - 1))); do
#   echo "$x 1"
# done >> /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_base_iter1/dict.km.txt



##### Hubert-Mamba+MLP-small Preprocessing - Iter 2 #####
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ valid \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_mamba+mlp_small_iter1/checkpoints/checkpoint_best.pt 6 1 0                                \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba+mlp_small_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ train \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_mamba+mlp_small_iter1/checkpoints/checkpoint_best.pt 6 1 0                                \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba+mlp_small_iter1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/learn_kmeans.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba+mlp_small_iter1 train 1 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba+mlp_small_iter1/kmeans.ckpt 500 --percent 0.1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba+mlp_small_iter1 valid /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba+mlp_small_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba+mlp_small_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba+mlp_small_iter1 train /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba+mlp_small_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba+mlp_small_iter1

# nshard=1
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba+mlp_small_iter1/valid_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba+mlp_small_iter1/valid.km
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba+mlp_small_iter1/train_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba+mlp_small_iter1/train.km

# for x in $(seq 0 $((500 - 1))); do
#   echo "$x 1"
# done >> /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba+mlp_small_iter1/dict.km.txt



##### Hubert-ExtBiMamba-small Preprocessing - Iter 2 #####
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ valid \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_extbimamba_small_iter1/checkpoints/checkpoint_best.pt 6 1 0                                                     \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_small_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ train \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_extbimamba_small_iter1/checkpoints/checkpoint_best.pt 6 1 0                                                     \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_small_iter1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/learn_kmeans.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_small_iter1 train 1 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_small_iter1/kmeans.ckpt 500 --percent 0.1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_small_iter1 valid /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_small_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_small_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_small_iter1 train /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_small_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_small_iter1

# nshard=1
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_small_iter1/valid_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_small_iter1/valid.km
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_small_iter1/train_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_small_iter1/train.km
# 
# for x in $(seq 0 $((500 - 1))); do
#   echo "$x 1"
# done >> /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_small_iter1/dict.km.txt



##### Hubert-ExtBiMamba-base Preprocessing - Iter 2 #####
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ valid \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_extbimamba_base_iter1/checkpoints/checkpoint_best.pt 6 1 0                                                      \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_base_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ train \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_extbimamba_base_iter1/checkpoints/checkpoint_best.pt 6 1 0                                                      \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_base_iter1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/learn_kmeans.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_base_iter1 train 1 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_base_iter1/kmeans.ckpt 500 --percent 0.1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_base_iter1 valid /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_base_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_base_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_base_iter1 train /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_base_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_base_iter1
# 
# nshard=1
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_base_iter1/valid_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_base_iter1/valid.km
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_base_iter1/train_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_base_iter1/train.km
# 
# for x in $(seq 0 $((500 - 1))); do
#   echo "$x 1"
# done >> /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_extbimamba_base_iter1/dict.km.txt



##### Hubert-InnBiMamba-small Preprocessing - Iter 2 #####
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ valid \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_innbimamba_small_iter1/checkpoints/checkpoint_best.pt 6 1 0                                                     \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_small_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ train \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_innbimamba_small_iter1/checkpoints/checkpoint_best.pt 6 1 0                                                     \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_small_iter1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/learn_kmeans.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_small_iter1 train 1 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_small_iter1/kmeans.ckpt 500 --percent 0.1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_small_iter1 valid /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_small_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_small_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_small_iter1 train /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_small_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_small_iter1

# nshard=1
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_small_iter1/valid_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_small_iter1/valid.km
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_small_iter1/train_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_small_iter1/train.km
# 
# for x in $(seq 0 $((500 - 1))); do
#   echo "$x 1"
# done >> /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_small_iter1/dict.km.txt



##### Hubert-InnBiMamba-base Preprocessing - Iter 2 #####
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ valid \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_innbimamba_base_iter1/checkpoints/checkpoint_best.pt 6 1 0                                                      \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_base_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ train \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_innbimamba_base_iter1/checkpoints/checkpoint_best.pt 6 1 0                                                      \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_base_iter1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/learn_kmeans.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_base_iter1 train 1 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_base_iter1/kmeans.ckpt 500 --percent 0.1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_base_iter1 valid /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_base_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_base_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_base_iter1 train /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_base_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_base_iter1
# 
# nshard=1
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_base_iter1/valid_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_base_iter1/valid.km
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_base_iter1/train_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_base_iter1/train.km
# 
# for x in $(seq 0 $((500 - 1))); do
#   echo "$x 1"
# done >> /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba_base_iter1/dict.km.txt



#### Hubert-InnBiMamba+MLP-base Preprocessing - Iter 2 #####
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ valid \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_innbimamba+mlp_base_iter1/checkpoints/checkpoint_best.pt 6 1 0                                \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba+mlp_base_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_hubert_feature.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest/ train \
#     /home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_innbimamba+mlp_base_iter1/checkpoints/checkpoint_best.pt 6 1 0                                \
#     /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba+mlp_base_iter1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/learn_kmeans.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba+mlp_base_iter1 train 1 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba+mlp_base_iter1/kmeans.ckpt 500 --percent 0.1

# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba+mlp_base_iter1 valid /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba+mlp_base_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba+mlp_base_iter1
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/examples/hubert/simple_kmeans/dump_km_label.py /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba+mlp_base_iter1 train /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba+mlp_base_iter1/kmeans.ckpt 1 0 /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba+mlp_base_iter1

# nshard=1
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba+mlp_base_iter1/valid_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba+mlp_base_iter1/valid.km
# for rank in $(seq 0 $((nshard - 1))); do
#   cat /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba+mlp_base_iter1/train_${rank}_${nshard}.km
# done > /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba+mlp_base_iter1/train.km

# for x in $(seq 0 $((500 - 1))); do
#   echo "$x 1"
# done >> /home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba+mlp_base_iter1/dict.km.txt
