# Experiment records

The [repository README](../README.md) uses the tables in [paper v3](../paper/main_v3.pdf) for the main results. The files in this directory record the December 2026 reruns and selected encoder ablations.

## Caption

| File | Contents |
|---|---|
| [clotho_sft_epochs.csv](caption/clotho_sft_epochs.csv) | All 110 finished Clotho evaluations across 11 encoders and 10 SFT epochs. Includes the selected checkpoint for each epoch, its validation loss, the epoch training loss and runtime, and six evaluation metrics. |
| [clotho_best_validation.csv](caption/clotho_best_validation.csv) | One row per model for the minimum validation loss over the full SFT run. |
| [clotho_validation_log.csv](caption/clotho_validation_log.csv) | Validation perplexity, loss and token accuracy at all 95 validation points for each model. |
| [pretrain_epoch_log.csv](caption/pretrain_epoch_log.csv) | Caption pretraining epoch loss, perplexity, and runtime for the resumed portions of the runs. |
| [pretrain_lineage.yaml](caption/pretrain_lineage.yaml) | Manifest variant, warm-start update, final saved update and precision of the Caption weights used for SFT. |

The v3 Caption table reports the matched third-epoch comparison for the listed encoders. The loss-selected table records a separate checkpoint selection rule. All Clotho evaluations cover 1,045 distinct audio clips. The exported validation logs capture the values printed by the trainer, and the epoch summary preserves the checkpoint validation loss at full precision.

The latest Caption SFT rerun uses the saved 94K Caption checkpoint for every encoder. The Baseline and RR chains use the local v8 Caption pretraining manifest and the remaining chains use v9_flat. Caption pretraining warm starts load projector and LoRA weights, restore the scheduler position, and reinitialize optimizer state. The launchers preserve the training behavior of the archived runs, including validation frequency and model mode handling.

## Encoder

[fairseq_log.csv](encoder/fairseq_log.csv) contains numeric training and validation fields from 12 archived Fairseq runs. The `stage`, `recipe`, and `split` columns identify each trace. Empty fields indicate a statistic that the corresponding log line omitted. Recipe IDs and data settings are in [encoder.yaml](../recipes/encoder.yaml).
