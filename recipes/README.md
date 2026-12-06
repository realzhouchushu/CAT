# Reproduce CAT experiments

The launchers run from any working directory and accept local data and checkpoint paths. Add the required assets before running on GPUs. The recipe files hold the model and optimizer settings, and both launchers support `--dry-run` for inspection.

## Environment

The released recipes use Python 3.10, PyTorch and torchaudio 2.8.0. Use the [PyTorch installer](https://pytorch.org/get-started/previous-versions/) for CUDA wheels that match your machine. Encoder training and caption training use separate Hydra environments.

### Encoder training

Follow the [encoder installation steps](../README.md#installation) from the repository root.

### Caption training and evaluation

The Caption environment uses Hydra 1.3.2 and OmegaConf 2.3.0, so install the vendored Fairseq code without its older dependency pins.

~~~bash
python3.10 -m venv .venv-caption
source .venv-caption/bin/activate
# Install PyTorch 2.8.0 and the matching torchaudio and torchvision wheels.
python -m pip install -r recipes/requirements-caption.txt
python -m pip install -e . --no-deps --no-build-isolation
git submodule update --init examples/cat/audio_caption/src/slam_llm/models/AudioMAE
~~~

- The EAT-family recipes load the version of the Fairseq user module used for Caption checkpoint compatibility. Use `--encoder-user-dir` to select another compatible module.
- AST uses timm 0.4.5. Audio-MAE uses the pinned AudioMAE submodule and its upstream checkpoint. BEATs uses the Microsoft iter3+ AS-2M fine-tuned checkpoint.
- For LAION-CLAP, check out [LAION-AI/CLAP](https://github.com/LAION-AI/CLAP) at `cc8f7654fc8b718434cf9ac6e6faf72f78c2797b` and install its dependencies. Apply [the PyTorch 2.6+ checkpoint loading patch](../patches/laion-clap-torch26.patch) to that checkout and set `AAC_LAION_CLAP_SRC=/absolute/path/to/CLAP/src`. The recorded run used `music_audioset_epoch_15_esc_90.14.pt`.
- For M2D-CLAP, check out [nttcslab/m2d](https://github.com/nttcslab/m2d) at `3d0c4de9447c404a8d3f9f37e04f53bc902e09b3`, install its dependencies, and set `AAC_M2D_DIR=/absolute/path/to/m2d`. The recorded encoder uses the 2025 model with 3,840-dimensional frame features. Its Caption training uses BF16 autocast.
- Evaluation also requires Java and the METEOR, SPICE and FENSE assets. Prepare the [aac-metrics cache](https://github.com/Labbeti/aac-metrics) with `python -m aac_metrics.download`. Supply the trained SLAM-AAC CLAP-Refine checkpoint and its YAML, with the text-encoder path set to a local copy or a Hugging Face model identifier.

## Data

### Encoder manifests

For AudioSet encoder pretraining, use a Fairseq `train.tsv` with the local audio root on the first line and `relative_path<TAB>sample_count` thereafter. RR recipes read per-clip frozen teacher vectors from `train.json` with `wav_path`, `clap_path`, `mel_path` and `num_frame`. The field name `clap_path` is also used for AST and Audio-MAE targets. Training reads unmasked teacher features and masks the student input. See [manifest examples](../examples/cat/data_manifest) and [teacher feature extraction](../examples/cat/rr_feature_preparation).

For classification, prepare the `train` and `eval` TSV manifests, corresponding label files, and `label_descriptors.csv` for each task. AS-2M uses a weighted training sampler and requires `--weights-file`. Run ESC-50 separately for each of the five folds. The seed can be set with `--seed`.

### CLAP teacher features

Install LAION-CLAP in a separate environment using the [pinned checkout and checkpoint-loading patch](#caption-training-and-evaluation). Download [`music_audioset_epoch_15_esc_90.14.pt`](https://huggingface.co/lukewys/laion_clap/resolve/main/music_audioset_epoch_15_esc_90.14.pt) to `$CAT_DATA/models/laion-clap/`. The non-fusion HTSAT-base configuration produces one 512-dimensional embedding per clip.

~~~bash
PYTHONPATH="$AAC_LAION_CLAP_SRC${PYTHONPATH:+:$PYTHONPATH}" python - <<'PYTHON'
from itertools import islice
from pathlib import Path
import os

import laion_clap
import numpy as np
import torch

data = Path(os.environ["CAT_DATA"])
manifest = data / "manifests/as2m-pretrain/train.tsv"
output = data / "features/clap"
output.mkdir(parents=True, exist_ok=True)

model = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base")
model.load_ckpt(str(data / "models/laion-clap/music_audioset_epoch_15_esc_90.14.pt"))
model.eval()
with manifest.open() as rows, torch.inference_mode():
    root = Path(rows.readline().strip())
    for batch in iter(lambda: list(islice(rows, 32)), []):
        paths = [root / row.split("\t", 1)[0] for row in batch]
        embeddings = model.get_audio_embedding_from_filelist([str(path) for path in paths])
        for path, embedding in zip(paths, embeddings):
            np.save(output / f"{path.stem}.npy", embedding)
PYTHON
~~~

### Caption manifests

Caption pretraining uses Clotho development with paraphrases, AudioCaps training, MACS training and a WavCaps subset. Prepare a JSONL file with `source` (absolute audio filename), `key`, `target` (caption), `prompt` (`<AAC>`), and `target_len` and `source_len` if your batching setup uses lengths. Keep the manifest order to reproduce a run. Check that every source file decodes before training because the original pipeline substitutes silence on decode failure.

~~~json
{"key":"audio_001_1","source":"/data/clotho/development/audio_001.wav","target":"Birds chirp over steady wind.","prompt":"<AAC>"}
~~~

Clotho SFT uses development and validation JSONL files. Evaluation needs a one-row-per-audio JSONL for decoding and a five-reference JSONL with keys `<audio_key>_1` through `<audio_key>_5`. Use the same base keys across both files. The [SLAM-AAC data guide](https://github.com/X-LANCE/SLAM-LLM/tree/main/examples/slam_aac) describes the public datasets and paraphrased Clotho files.

## Encoder ablation recipes

The encoder launcher uses [encoder.yaml](encoder.yaml) for CUDA world size, per-GPU batch size, and other model-specific overrides. Adjust `--gpus`, `--batch-size` or `--update-freq` together when preserving an effective batch size. Supply `--resume` with a full Fairseq checkpoint to continue an interrupted training run.

| Study | Pretraining recipe IDs |
|---|---|
| Depth-matched components | `baseline`, `rr`, `mr-12l`, `cat-12l` |
| Main CAT models | `cat-11l`, `cat-12l` |
| Resolution | `mr-r16`, `single-r8`, `single-r4`, `mr-r4-r16`, `mr-r8-r16`, `mr-12l`, `mr-r4-r8-r16-r32` |
| RR teacher | `rr` (CLAP), `rr-ast`, `rr-audiomae` |
| RR layer | `rr-d6`, `rr-d8`, `rr-d10`, `rr-d12` |
| RR weight | `rr-weight-0.1`, `rr` (1.0), `rr-weight-5` |
| RR objective | `rr` (MSE), `rr-ce`, `rr-l1`, `rr-cosine` |
| RR pretraining pooling | `rr-d12` (CLS), `rr-mean-pool` |

For the classification representation controls, use `finetune as20k`, `finetune as20k-mean`, or `finetune as20k-concat` with the appropriate pretraining checkpoint. The concatenation recipe reads teacher embeddings during fine-tuning and is separate from RR pretraining. To reproduce a component comparison, reuse the same dataset split, fine-tuning recipe, seeds, and evaluation settings across components.

~~~bash
python recipes/run_encoder.py pretrain rr-d8 \
  --data /data/audioset/rr-clap-manifest --output runs/rr-d8 --dry-run
python recipes/run_encoder.py finetune as2m --data /data/as2m/manifest \
  --weights-file /data/as2m/weights.csv \
  --checkpoint runs/rr-d8/checkpoint_last.pt --output runs/rr-d8-as2m
~~~

## Caption evaluation

The Clotho SFT recipe runs 10 epochs with validation every 500 batches. The trainer saves the adapter with the lowest validation loss as `best-val.pt` and writes an `epoch-NN.json` file when each epoch finishes. For pretraining with the paper's 100K-update schedule, see the [SLAM-AAC training commands](../README.md#pretrain-and-fine-tune).

~~~bash
python recipes/run_caption.py eval cat12l \
  --llm lmsys/vicuna-7b-v1.5 --encoder /models/cat12-as2m.pt \
  --checkpoint runs/caption/cat12-sft/best-val.pt \
  --inference /data/clotho/evaluation_single.jsonl \
  --references /data/clotho/evaluation.jsonl \
  --refine-checkpoint /models/slam-clap/best_model.pt \
  --refine-config /models/slam-clap/clap_config.yaml \
  --output runs/caption/cat12-eval
~~~

For background evaluation during training, run the same command with `watch` in place of `eval` and `--sft-run runs/caption/cat12-sft` in place of `--checkpoint`. Give the watcher its own GPU if it runs concurrently with SFT. The watcher evaluates each completed epoch using its validation-selected checkpoint and writes all six metrics to `epoch-NN/metrics.json`.

Each evaluation decodes beams 2 through 8, applies CLAP-Refine, and scores the complete 1,045-audio Clotho evaluation split with five references each. The evaluation watcher can be started again with the same arguments after cleaning an interrupted, incomplete evaluation directory.

## EVAR linear probing

Install [EVAR](https://github.com/nttcslab/eval-audio-repr) at
`88ba7728896484b22e02187dedbb86fc61fc8177` and prepare its nine dataset splits. The runner loads the bundled CAT adapter into EVAR, caches frozen features, and evaluates the linear head across seeds 42–47. The paper uses the 12-layer encoder pretraining checkpoint.

~~~bash
python recipes/run_evar.py --evar /path/to/eval-audio-repr \
  --checkpoint runs/encoder/cat12/checkpoint_last.pt
~~~
