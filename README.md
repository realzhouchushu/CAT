# CAT

**Convolutional Audio Transformer Pre-training with External Representation Regularization**

[Paper v3](paper/main_v3.pdf) · [Training recipes](recipes/README.md) · [Experiment logs](results/README.md) · [Model weights](#model-weights)

CAT combines a multi-resolution audio encoder with representation regularization from a frozen teacher. This repository includes encoder pretraining, downstream classification fine-tuning, and the SLAM-AAC captioning pipeline. The recipes cover the baseline, single-component ablations, both CAT depths, and the parameter sweeps used to study MR and RR.

## Results from paper v3

### Audio classification

AudioSet columns report mAP (%). ESC-50 and Speech Commands v2 report accuracy (%). CAT results are the mean and half-width of the 95% t confidence interval across six fine-tuning runs.

| Encoder | Parameters | AS-2M | AS-20K | ESC-50 | SPC-V2 |
|---|---:|---:|---:|---:|---:|
| CAT (11 layers) | 91M | 50.16 ± 0.07 | 47.69 ± 0.09 | 98.48 ± 0.09 | 98.36 ± 0.09 |
| CAT (12 layers) | 98M | **50.35 ± 0.09** | **47.76 ± 0.09** | **98.58 ± 0.08** | 98.33 ± 0.07 |

### Audio captioning on Clotho

These are the audio-captioning results reported in v3. The evaluation uses frozen audio encoders, Vicuna with LoRA, and CLAP-Refine. All scores are scaled by 100.

| Encoder | METEOR | CIDEr-D | SPICE | SPIDEr | SPIDEr-FL | FENSE |
|---|---:|---:|---:|---:|---:|---:|
| BEATs | 15.7 | 32.4 | 11.0 | 21.7 | 21.5 | 44.6 |
| EAT | 19.2 | 51.6 | 14.6 | 33.1 | 33.0 | 53.4 |
| Audio-MAE | 16.2 | 36.2 | 11.7 | 23.9 | 23.9 | 44.1 |
| AST | 16.8 | 38.6 | 12.0 | 25.3 | 24.9 | 45.6 |
| LAION-CLAP | 18.2 | 46.0 | 13.6 | 29.8 | 29.6 | 50.7 |
| M2D-CLAP (2025) | 18.9 | 48.4 | 14.4 | 31.4 | 31.3 | 53.0 |
| **CAT (12 layers)** | **19.8** | **51.8** | 14.6 | **33.2** | 33.0 | 53.4 |

On the nine-task [EVAR](https://github.com/nttcslab/eval-audio-repr) linear probing benchmark, v3 reports an average accuracy of **73.5%** for 12-layer CAT and **71.3%** for the baseline. The complete benchmark and ablation tables are in [paper v3](paper/main_v3.pdf).

## Quick start

Clone the project and install the [encoder or caption environment](recipes/README.md#environment) for the stage you want to run. The commands below use local paths for the data and checkpoints.

~~~bash
git clone https://github.com/realzhouchushu/CAT.git
cd CAT

# CAT encoder pretraining
python recipes/run_encoder.py pretrain cat-12l \
  --data /data/audioset/rr-clap-manifest --output runs/encoder/cat12

# Supervised encoder fine-tuning
python recipes/run_encoder.py finetune as2m \
  --data /data/as2m/manifest --weights-file /data/as2m/weights.csv \
  --checkpoint runs/encoder/cat12/checkpoint_last.pt \
  --output runs/encoder/cat12-as2m

# Caption pretraining and Clotho SFT
python recipes/run_caption.py pretrain cat12l \
  --llm lmsys/vicuna-7b-v1.5 --encoder runs/encoder/cat12-as2m/checkpoint_best.pt \
  --train /data/aac/pretrain.jsonl --validation /data/clotho/validation.jsonl \
  --output runs/caption/cat12-pretrain

python recipes/run_caption.py sft cat12l \
  --llm lmsys/vicuna-7b-v1.5 --encoder runs/encoder/cat12-as2m/checkpoint_best.pt \
  --checkpoint runs/caption/cat12-pretrain/aac_epoch_3_step_30764/model.pt \
  --train /data/clotho/development.jsonl --validation /data/clotho/validation.jsonl \
  --output runs/caption/cat12-sft
~~~

The example 94K checkpoint path assumes 31,618 batches per epoch. Select the emitted checkpoint for your manifest. Use the [evaluation recipe](recipes/README.md#caption-evaluation) for beam search, CLAP-Refine, the six Clotho metrics, and per-epoch evaluation.

## Ablations and logs

- [Encoder recipes](recipes/encoder.yaml) cover baseline, RR only, MR only, 11- and 12-layer CAT, resolution sets, teacher encoders, RR alignment layers, weights, objectives, and mean-pooling and concatenation controls.
- [Caption recipes](recipes/caption.yaml) cover 11 encoders across pretraining, SFT, and evaluation. They include official EAT, local baseline, RR, MR, both CAT models, AST, Audio-MAE, LAION-CLAP, BEATs and M2D-CLAP.
- [Experiment logs](results/README.md) include the 110 evaluated Clotho checkpoints from the December 2026 rerun, per-validation SFT measurements, Caption pretraining logs, and numeric Fairseq logs. The validation-selected checkpoint summaries are available separately from the per-epoch results.

## Model weights

**Hugging Face release pending.** The model collection URL and checkpoint revisions will be added here.

| Planned artifact | Format |
|---|---|
| CAT encoder pretraining weights for 11 and 12 layers | Fairseq checkpoint |
| AudioSet encoder fine-tuning weights and ablation checkpoints | Fairseq checkpoint |
| Caption pretraining and Clotho SFT adapters | Trainable linear projector and LoRA weights, with a separate encoder and Vicuna checkpoint |

## Acknowledgements

CAT is built on [fairseq](https://github.com/facebookresearch/fairseq) and [EAT](https://github.com/cwx-worst-one/EAT). The caption pipeline is adapted from [SLAM-LLM](https://github.com/X-LANCE/SLAM-LLM) and uses [aac-metrics](https://github.com/Labbeti/aac-metrics). The frozen representation benchmark follows [EVAR](https://github.com/nttcslab/eval-audio-repr). See the retained license files for each component.
