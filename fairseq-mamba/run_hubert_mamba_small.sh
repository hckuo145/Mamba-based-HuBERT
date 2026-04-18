#### Hubert-Mamba-small Training - Iter 1 #####
# /home/hckuo/miniconda3/envs/mamba/bin/python fairseq/fairseq_cli/hydra_train.py                   \
#     task.data=/home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest                             \
#     task.label_dir=/home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/mfcc                    \
#     task.labels='["km"]'                                                                          \
#     model.label_rate=100                                                                          \
#     dataset.max_tokens=5600000                                                                    \
#     +optimization.update_freq='[2]'                                                               \
#     --config-dir /home/hckuo/MambaSpeechSSL/fairseq-mamba/fairseq/examples/hubert/config/pretrain \
#     --config-name hubert_mamba_small_iter1.yaml

### Hubert-Mamba-small Training - Iter 2 #####
/home/hckuo/miniconda3/envs/mamba/bin/python fairseq/fairseq_cli/hydra_train.py                    \
    task.data=/home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/manifest                              \
    task.label_dir=/home/hckuo/MambaSpeechSSL/dataset/LibriSpeech/feature/hubert_mamba_small_iter1 \
    task.labels='["km"]'                                                                           \
    model.label_rate=50                                                                            \
    dataset.max_tokens=2800000                                                                     \
    +optimization.update_freq='[4]'                                                                \
    --config-dir /home/hckuo/MambaSpeechSSL/fairseq-mamba/fairseq/examples/hubert/config/pretrain  \
    --config-name hubert_mamba_small_iter2.yaml
