##### Hubert-InnBiMamba+MLP-small Training - Iter 1 #####
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/fairseq_cli/hydra_train.py                   \
#     --config-dir /home/hckuo/MambaSpeechSSL/fairseq-mamba/fairseq/examples/hubert/config/pretrain \
#     --config-name hubert_innbimamba+mlp_small_iter1.yaml                                          \
#     task.data=/home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest                             \
#     task.label_dir=/home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/mfcc                    \
#     task.labels='["km"]'                                                                          \
#     model.label_rate=100                                                                          \
#     dataset.max_tokens=5600000                                                                    \
#     +optimization.update_freq='[2]' 


##### Hubert-InnBiMamba+MLP-small Training - Iter 2 - Init #####
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/fairseq_cli/hydra_train.py                             \
#     --config-dir /home/hckuo/MambaSpeechSSL/fairseq-mamba/fairseq/examples/hubert/config/pretrain           \
#     --config-name hubert_innbimamba+mlp_small_iter2.yaml                                                    \
#     task.data=/home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest                                       \
#     task.label_dir=/home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba+mlp_small_iter1 \
#     task.labels='["km"]'                                                                                    \
#     model.label_rate=50                                                                                     \
#     dataset.max_tokens=280000                                                                               \
#     checkpoint.save_interval_updates=200                                                                    \
#     +optimization.update_freq='[4]'                                                                   


##### Hubert-InnBiMamba+MLP-small Training - Iter 2 #####
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/fairseq_cli/hydra_train.py                                                               \
#     --config-dir /home/hckuo/MambaSpeechSSL/fairseq-mamba/fairseq/examples/hubert/config/pretrain                                             \
#     --config-name hubert_innbimamba+mlp_small_iter2.yaml                                                                                      \
#     task.data=/home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest                                                                         \
#     task.label_dir=/home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_innbimamba+mlp_small_iter1                                   \
#     task.labels='["km"]'                                                                                                                      \
#     model.label_rate=50                                                                                                                       \
#     dataset.max_tokens=2800000                                                                                                                \
#     distributed_training.distributed_world_size=2                                                                                             \
#     +optimization.update_freq='[2]'                                                                                                           \
#     checkpoint.restore_file=/home/hckuo/MambaSpeechSSL/fairseq-mamba/outputs/hubert_innbimamba+mlp_small_iter2/checkpoints/checkpoint_init.pt \
#     checkpoint.reset_optimizer=True                                                                                                           \
#     checkpoint.reset_lr_scheduler=True                                                                                                        \
#     checkpoint.reset_meters=True                                                                                                              \
#     checkpoint.reset_dataloader=True
