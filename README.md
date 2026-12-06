# CAT

**Convolutional Audio Transformer Pre-training with External Representation Regularization**

[Paper](paper/main_v3.pdf) · [Model weights](#model-weights)

CAT learns audio representations with multi-resolution patch embeddings and representation regularization from a frozen teacher. This repository provides training and evaluation for audio classification, SLAM-AAC captioning on Clotho, and EVAR linear probing.

## Results

### Audio classification

AudioSet columns report mAP (%). ESC-50 and Speech Commands v2 report accuracy (%). CAT results are the mean and half-width of the 95% t confidence interval across six fine-tuning runs.

| Encoder | Parameters | AS-2M | AS-20K | ESC-50 | SPC-V2 |
|---|---:|---:|---:|---:|---:|
| CAT (11 layers) | 91M | 50.16 ± 0.07 | 47.69 ± 0.09 | 98.48 ± 0.09 | 98.36 ± 0.09 |
| CAT (12 layers) | 98M | **50.35 ± 0.09** | **47.76 ± 0.09** | **98.58 ± 0.08** | 98.33 ± 0.07 |

### Audio captioning on Clotho

The evaluation uses frozen audio encoders, Vicuna with LoRA, and CLAP-Refine. All scores are scaled by 100.

| Encoder | METEOR | CIDEr-D | SPICE | SPIDEr | SPIDEr-FL | FENSE |
|---|---:|---:|---:|---:|---:|---:|
| BEATs | 15.7 | 32.4 | 11.0 | 21.7 | 21.5 | 44.6 |
| EAT | 19.2 | 51.6 | 14.6 | 33.1 | 33.0 | 53.4 |
| Audio-MAE | 16.2 | 36.2 | 11.7 | 23.9 | 23.9 | 44.1 |
| AST | 16.8 | 38.6 | 12.0 | 25.3 | 24.9 | 45.6 |
| LAION-CLAP | 18.2 | 46.0 | 13.6 | 29.8 | 29.6 | 50.7 |
| M2D-CLAP (2025) | 18.9 | 48.4 | 14.4 | 31.4 | 31.3 | 53.0 |
| **CAT (12 layers)** | **19.8** | **51.8** | 14.6 | **33.2** | 33.0 | 53.4 |

On the nine-task [EVAR](https://github.com/nttcslab/eval-audio-repr) linear probing benchmark, 12-layer CAT and the baseline achieve average accuracies of **73.5%** and **71.3%**, respectively. The complete benchmark and ablation tables are in [the paper](paper/main_v3.pdf).

## Installation

Use Python 3.10 and matching PyTorch, torchaudio, and torchvision wheels. The encoder environment uses pip 24.0 for Fairseq's Hydra dependencies. Select wheels for your CUDA version from the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/).

```bash
git clone https://github.com/realzhouchushu/CAT.git
cd CAT
python3.10 -m venv .venv-encoder
source .venv-encoder/bin/activate
python -m pip install pip==24.0
# Example for CUDA 12.8.
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install timm==1.0.20 librosa==0.10.2.post1 numpy==1.26.4 \
  soundfile h5py tensorboard huggingface-hub==0.36.0
python -m pip install -e .
export CAT_DATA="$PWD/data"
```

## Data preparation

### Download the classification datasets

| Dataset | Splits and download |
| --- | --- |
| AudioSet | Use the unbalanced training split for AS-2M, the balanced training split for AS-20K, and the official evaluation split for both. Obtain split metadata from [Google AudioSet](https://research.google.com/audioset/download.html) and audio through the [Hugging Face mirror](https://huggingface.co/datasets/confit/audioset-qiuqiangkong). |
| Speech Commands v2 | Download and extract the [v0.02 archive](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz) to `$CAT_DATA/spcv2/raw`. Keep the class subdirectories and official split lists. |
| ESC-50 | Extract [ESC-50](https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip) to `$CAT_DATA/esc50` and keep the `audio/` directory and `meta/esc50.csv` with the five official folds. |

Accept the mirror's access terms and sign in with `hf auth login` before downloading AudioSet. Extract the audio archives and arrange the WAVs in `$CAT_DATA/audioset/raw/{unbal_train,bal_train,eval}`, one directory per split. Use clip filenames that match the supplied manifests, or generate matching manifests for your copy.

```bash
python examples/cat/data_preparation/download.py \
  --repo_id confit/audioset-qiuqiangkong --repo_type dataset \
  --local_dir "$CAT_DATA/audioset/download"
```

### Normalize audio and create manifests

CAT uses 16 kHz mono waveforms for feature extraction. Normalize each AudioSet split and ESC-50 before training. Speech Commands v2 is already distributed at 16 kHz. Keep the relative filenames and recompute sample counts after resampling.

```bash
mkdir -p "$CAT_DATA/preparation"
for split in unbal_train bal_train eval; do
  python examples/cat/data_preparation/process/normalize.py \
    --source_dir "$CAT_DATA/audioset/raw/$split" \
    --target_dir "$CAT_DATA/audioset/wav_16k/$split" \
    --sample_rate 16000 --num_processes 8 \
    --log_file "$CAT_DATA/preparation/audioset-$split.log"
done

python examples/cat/data_preparation/process/normalize.py \
  --source_dir "$CAT_DATA/esc50/ESC-50-master/audio" \
  --target_dir "$CAT_DATA/esc50/wav_16k" \
  --sample_rate 16000 --num_processes 8 \
  --log_file "$CAT_DATA/preparation/esc50.log"
```

For encoder pretraining, generate a Fairseq `train.tsv` from the flat AS-2M audio directory. The first line is the audio root. Each later row contains a relative WAV path and its sample count separated by a tab.

```bash
python examples/cat/data_preparation/process/get_tsv.py \
  "$CAT_DATA/audioset/wav_16k/unbal_train" \
  --dest "$CAT_DATA/manifests/as2m-pretrain"
```

For downstream classification, copy the supplied templates to `$CAT_DATA/manifests` with `cp -r examples/cat/data_manifest/SFT_* "$CAT_DATA/manifests/"`. Set the first line of each TSV to the corresponding audio root. Keep each `train.lbl` or `eval.lbl` in the same row order as its TSV. If some AudioSet files are unavailable, filter the matching rows from both files and from the AS-2M training weights. For normalized ESC-50, update the TSV sample counts to match the normalized WAVs.

| Task | Manifest template | Audio roots for train and eval |
| --- | --- | --- |
| AS-2M | [SFT_AS2M](examples/cat/data_manifest/SFT_AS2M) | `audioset/wav_16k/unbal_train` and `audioset/wav_16k/eval` |
| AS-20K | [SFT_AS20k](examples/cat/data_manifest/SFT_AS20k) | `audioset/wav_16k/bal_train` and `audioset/wav_16k/eval` |
| ESC-50 | [SFT_ESC_50](examples/cat/data_manifest/SFT_ESC_50) | `esc50/wav_16k` for all five folds |
| Speech Commands v2 | [SFT_SPC_2](examples/cat/data_manifest/SFT_SPC_2) | `spcv2/raw` for both splits |

### Prepare teacher features for representation regularization

For CAT and RR, extract a frozen teacher embedding from each unmasked training clip. Save one `.npy` per clip with the same basename as the WAV. The default CAT recipe expects a 512-dimensional pooled audio embedding from [LAION-CLAP](https://github.com/LAION-AI/CLAP). See the [CLAP extraction example](recipes/README.md#clap-teacher-features) for generating the feature files. The repository also provides extraction entry points for [AST](examples/cat/rr_feature_preparation/ast/src/feature_extractor.py), [Audio-MAE](examples/cat/rr_feature_preparation/AudioMAE/feature_extractor.py), [BEATs](examples/cat/rr_feature_preparation/feat_extract_beats.py), and [Dasheng](examples/cat/rr_feature_preparation/feat_extract_dasheng.py).

Build the RR JSON manifest in a separate directory so the trainer reads `train.json` for CAT. Check the match count printed by the script to catch missing embeddings.

```bash
python examples/cat/data_preparation/process/get_tsv_w_features.py \
  --tsv_path "$CAT_DATA/manifests/as2m-pretrain/train.tsv" \
  --clap_folder "$CAT_DATA/features/clap" \
  --output_path "$CAT_DATA/manifests/as2m-rr/train.json"
```

## Encoder pretraining

Run the 12-layer CAT recipe with the RR manifest. The baseline uses the plain TSV manifest. The [encoder recipe guide](recipes/README.md#encoder-ablation-recipes) lists additional configurations and explains GPU, batch size, and checkpoint overrides.

```bash
python recipes/run_encoder.py pretrain cat-12l \
  --data "$CAT_DATA/manifests/as2m-rr" --output runs/encoder/cat12

python recipes/run_encoder.py pretrain baseline \
  --data "$CAT_DATA/manifests/as2m-pretrain" --output runs/encoder/baseline
```

## Downstream classification fine-tuning

Start each task from the same encoder pretraining checkpoint. AS-2M and AS-20K report mAP. Speech Commands v2 uses the official test split. For ESC-50, run all five held-out folds and average the accuracies.

```bash
ENCODER_PRETRAIN=runs/encoder/cat12/checkpoint_last.pt

python recipes/run_encoder.py finetune as2m \
  --data "$CAT_DATA/manifests/SFT_AS2M" \
  --weights-file "$CAT_DATA/manifests/SFT_AS2M/weights.csv" \
  --checkpoint "$ENCODER_PRETRAIN" --output runs/encoder/cat12-as2m

python recipes/run_encoder.py finetune as20k \
  --data "$CAT_DATA/manifests/SFT_AS20k" \
  --checkpoint "$ENCODER_PRETRAIN" --output runs/encoder/cat12-as20k

for fold in 01 02 03 04 05; do
  python recipes/run_encoder.py finetune esc50 \
    --data "$CAT_DATA/manifests/SFT_ESC_50/test$fold" \
    --checkpoint "$ENCODER_PRETRAIN" --output "runs/encoder/cat12-esc50-$fold"
done

python recipes/run_encoder.py finetune spcv2 \
  --data "$CAT_DATA/manifests/SFT_SPC_2" \
  --checkpoint "$ENCODER_PRETRAIN" --output runs/encoder/cat12-spcv2
```

## SLAM-AAC captioning

### Prepare the environment and caption datasets

Activate the separate [Caption environment](recipes/README.md#caption-training-and-evaluation). Obtain Clotho, AudioCaps, MACS, WavCaps, and the paraphrased Clotho captions using the [SLAM-AAC data instructions](https://github.com/X-LANCE/SLAM-LLM/blob/main/examples/slam_aac/README.md#data-preparation) and the [dataset download tools](https://github.com/Labbeti/aac-datasets).

Build a JSONL pretraining manifest from paraphrase-augmented Clotho development, AudioCaps training, MACS training, and the WavCaps training subset. Use Clotho development and validation manifests for SFT. Each row contains a unique `key`, an absolute audio `source` path, and a caption `target`. Verify that the files decode, especially after extracting or relocating WavCaps, and keep validation and evaluation clips out of the pretraining manifest. See the [manifest format](recipes/README.md#caption-manifests) for the evaluation files.

### Pretrain and fine-tune

The CAT example freezes the AudioSet-fine-tuned encoder and trains the projector and Vicuna LoRA adapters. Use the same encoder checkpoint and Vicuna revision for pretraining, SFT, and evaluation. The pretraining command uses the paper's 100K-update budget. Set `--epochs` high enough for your manifest to reach that budget.

```bash
LLM=lmsys/vicuna-7b-v1.5
CAPTION_ENCODER=runs/encoder/cat12-as2m/checkpoint_best.pt

python recipes/run_caption.py pretrain cat12l \
  --llm "$LLM" --encoder "$CAPTION_ENCODER" \
  --train "$CAT_DATA/aac/pretrain.jsonl" --validation "$CAT_DATA/clotho/validation.jsonl" \
  --max-updates 100000 --epochs 4 --output runs/caption/cat12-pretrain

# Select the last saved projector and LoRA checkpoint from this run.
CAPTION_PRETRAIN=$(find runs/caption/cat12-pretrain -name model.pt | sort -V | tail -n 1)
python recipes/run_caption.py sft cat12l \
  --llm "$LLM" --encoder "$CAPTION_ENCODER" --checkpoint "$CAPTION_PRETRAIN" \
  --train "$CAT_DATA/clotho/development.jsonl" --validation "$CAT_DATA/clotho/validation.jsonl" \
  --epochs 10 --output runs/caption/cat12-sft
```

### Evaluate Clotho with CLAP-Refine

Download the official [SLAM-AAC CLAP-Refine checkpoint and configuration](https://github.com/X-LANCE/SLAM-LLM/blob/main/examples/slam_aac/README.md#inference). Set `text_encoder_args.path` in the YAML to the matching text model. Install Java and run `python -m aac_metrics.download` in the Caption environment.

Use one decode row and five reference rows per Clotho audio. The reference keys end in `_1` through `_5` and share the decode key as their base. The evaluator decodes beams 2–8, applies CLAP-Refine, and writes the six metrics to `metrics.json`.

```bash
python recipes/run_caption.py eval cat12l \
  --llm "$LLM" --encoder "$CAPTION_ENCODER" \
  --checkpoint runs/caption/cat12-sft/best-val.pt \
  --inference "$CAT_DATA/clotho/evaluation_single.jsonl" \
  --references "$CAT_DATA/clotho/evaluation.jsonl" \
  --refine-checkpoint "$CAT_DATA/slam-clap/best_model.pt" \
  --refine-config "$CAT_DATA/slam-clap/clap_config.yaml" \
  --output runs/caption/cat12-eval
```

For automatic evaluation after each SFT epoch, see [the watcher command](recipes/README.md#caption-evaluation).

## EVAR linear probing

Use the encoder environment and the final encoder pretraining checkpoint. Clone the pinned EVAR revision, then follow its [installation instructions](https://github.com/nttcslab/eval-audio-repr/blob/88ba7728896484b22e02187dedbb86fc61fc8177/README.md#2-setup) for dependencies and external modules. Follow its [dataset guide](https://github.com/nttcslab/eval-audio-repr/blob/88ba7728896484b22e02187dedbb86fc61fc8177/Preparing-datasets.md) to download and prepare 16 kHz audio in `work/16k/` and split metadata in `evar/metadata/` in the EVAR checkout.

```bash
source .venv-encoder/bin/activate
git clone https://github.com/nttcslab/eval-audio-repr.git ../eval-audio-repr
git -C ../eval-audio-repr checkout 88ba7728896484b22e02187dedbb86fc61fc8177

# Run after EVAR dependencies, audio and split metadata are in place.
python recipes/run_evar.py --evar ../eval-audio-repr \
  --checkpoint runs/encoder/cat12/checkpoint_last.pt
```

The default suite uses ESC-50, UrbanSound8K, Speech Commands v2, VoxCeleb1, VoxForge, CREMA-D, GTZAN, NSynth and Surge. It caches frozen encoder features, then fits a linear classifier for seeds 42–47. Use `--tasks esc50` to run a single task.

## Model weights

Download the CAT-11L and CAT-12L pretrained encoders from [Hugging Face](https://huggingface.co/zhouchushu/ConvolutionalAudioTransformer). Both are Fairseq checkpoints released under Apache 2.0. See the [model card](https://huggingface.co/zhouchushu/ConvolutionalAudioTransformer#extract-audio-features) for feature extraction and downstream fine-tuning.

| Model | Checkpoint |
| --- | --- |
| CAT-11L | [cat-11l-pretrained.pt](https://huggingface.co/zhouchushu/ConvolutionalAudioTransformer/blob/main/cat-11l-pretrained.pt) |
| CAT-12L | [cat-12l-pretrained.pt](https://huggingface.co/zhouchushu/ConvolutionalAudioTransformer/blob/main/cat-12l-pretrained.pt) |

## Acknowledgements

CAT is built on [fairseq](https://github.com/facebookresearch/fairseq) and [EAT](https://github.com/cwx-worst-one/EAT). The caption pipeline is adapted from [SLAM-LLM](https://github.com/X-LANCE/SLAM-LLM) and uses [aac-metrics](https://github.com/Labbeti/aac-metrics). The frozen representation benchmark follows [EVAR](https://github.com/nttcslab/eval-audio-repr). See the retained license files for each component.
