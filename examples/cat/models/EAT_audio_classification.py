# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# The code in this file is adapted from the BeiT implementation which can be found here:
# https://github.com/microsoft/unilm/tree/master/beit

import logging
import torch
import torchaudio
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass,field
from enum import Enum, auto
from typing import Any, Optional
from omegaconf import II, MISSING
from fairseq import checkpoint_utils, tasks
from omegaconf import open_dict
from fairseq.dataclass import FairseqDataclass
from fairseq.models import BaseFairseqModel, register_model
from fairseq.tasks import FairseqTask

from .mae import interpolate_pos_embed
from .mae import get_2d_sincos_pos_embed_flexible

logger = logging.getLogger(__name__)


# EAT utilize cls token for prediction in most downstream tasks
class PredictionMode(Enum):
    MEAN_POOLING = auto()
    CLS_TOKEN = auto()
    LIN_SOFTMAX = auto()
    # NOTE: (chushu) [2026.10.30]: R1 Major 4 baseline. Concatenate the
    # mean-pooled CAT patch features with the precomputed 512-d CLAP embedding
    # (no CLS readout, no alignment) before the classification head.
    CONCAT = auto()
    # NOTE: (chushu) [2025.08.29]: tmp useless
    CLAP_TYPE1 = auto()
    CLAP_TYPE2 = auto()
    CLAP_TYPE3 = auto()
    CLAP_TYPE4 = auto()
    CLAP_TYPE5 = auto()
    CLAP_TYPE6 = auto()
    # NOTE: (chushu) [2026.11.23]: concat readout with the CLS token on the CAT
    # side (instead of mean-pooled patch tokens) ++ the frozen 512-d CLAP
    # embedding. Appended last so the existing enum values do not shift.
    CONCAT_CLS = auto()

# we follow the work of data2vec 2.0 on image modality and Audio-MAE in EAT 
@dataclass
class MaeImageClassificationConfig(FairseqDataclass):
    model_path: str = MISSING
    no_pretrained_weights: bool = False
    linear_classifier: bool = False
    linear_layer: int = 0
    num_classes: int = 1000
    mixup: float = 0.0
    cutmix: float = 0.0
    label_smoothing: float = 0.0

    drop_path_rate: float = 0.1
    layer_decay: float = 0.65

    mixup_prob: float = 1.0
    mixup_switch_prob: float = 0.0
    mixup_mode: str = "batch"

    pretrained_model_args: Any = None
    data: str = II("task.data")

    norm_eps: Optional[float] = None

    remove_alibi: bool = False

    add_bottleneck: Optional[bool] = None

    # regularization overwrites
    encoder_dropout: float = 0
    post_mlp_drop: float = 0
    attention_dropout: float = 0
    activation_dropout: float = 0.0
    dropout_input: float = 0.0
    layerdrop: float = 0.0

    prenet_layerdrop: float = 0
    prenet_dropout: float = 0

    use_fc_norm: bool = True
    prediction_mode: PredictionMode = PredictionMode.CLS_TOKEN

    # R1 Major 4 follow-up (2026-11-02). Both default off, so every existing
    # recipe is bit-for-bit unchanged.
    # C1 clap_dropout: zero the whole frozen CLAP vector for a random fraction
    #   of training samples, so the concat head cannot fit from CLAP alone.
    # C2 concat_sep_norm: replace the joint LayerNorm(768+512) with one
    #   LayerNorm per branch, so the two halves cannot distort each other.
    clap_dropout: float = 0.0
    concat_sep_norm: bool = False

    no_decay_blocks: bool = True

    # settings for specific downstream task
    audio_mae: bool = field(default=False, metadata={"help": "if true, the task is to realize audio classification"})
    esc50_eval: bool = field(default=False, metadata={"help": "if true, the task is to finetune model on esc50 dataset"})
    spcv2_eval: bool = field(default=False, metadata={"help": "if true, the task is to finetune model on speech command v2 dataset"})
    target_length: int = field(default=1024,metadata={"help": "This setting will pad the input sequence will zeros."})

    # specaug for specific downstream task
    specaug: bool = field(default=False, metadata={"help": "if true, use the specaug technique (frame and frequency masked 30%)"})
    freqm: int = field(default=25, metadata={"help": "the mask ratio of frequency dimension in audio spectrogram by default"})
    timem: int = field(default=200, metadata={"help": "the mask ratio of time dimension in audio spectrogram by default"})
    mask_ratio: float = field(default=0.0, metadata={"help": "the mask ratio of both time and freq "})
    

def get_layer_id_for_vit(name, num_layers):
    """
    Assign a parameter with its layer id
    Following BEiT: https://github.com/microsoft/unilm/blob/master/beit/optim_factory.py#L33
    """
    if name in ["cls_token", "pos_embed"]:
        return 0
    elif name.startswith("patch_embed"):
        return 0
    elif name.startswith("rel_pos_bias"):
        return num_layers - 1
    elif name.startswith("blocks"):
        return int(name.split(".")[1]) + 1
    else:
        return num_layers


@register_model("mae_image_classification", dataclass=MaeImageClassificationConfig)
class MaeImageClassificationModel(BaseFairseqModel):
    def __init__(self, cfg: MaeImageClassificationConfig):
        super().__init__()
        self.cfg = cfg
        self.audio_mae = self.cfg.audio_mae
        self.esc50_eval = self.cfg.esc50_eval
        self.spcv2_eval = self.cfg.spcv2_eval
        self.target_length = self.cfg.target_length

        # adjust pre-training config into fine-tuning 
        if cfg.pretrained_model_args is None:
            state = checkpoint_utils.load_checkpoint_to_cpu(cfg.model_path, {})
            pretrained_args = state.get("cfg", None)

            pretrained_args.criterion = None
            pretrained_args.lr_scheduler = None

            logger.info(pretrained_args.model)

            with open_dict(pretrained_args.model):
                pretrained_args.model.drop_path_rate = cfg.drop_path_rate
                if cfg.norm_eps is not None:
                    pretrained_args.model.norm_eps = cfg.norm_eps

            cfg.pretrained_model_args = pretrained_args

            logger.info(pretrained_args)
        else:
            state = None
            pretrained_args = cfg.pretrained_model_args

        if "data" in pretrained_args.task:
            pretrained_args.task.data = cfg.data
        elif "image" in pretrained_args.task:
            pretrained_args.task.image.data = cfg.data
        
        if "add_bottleneck" in pretrained_args.model and cfg.add_bottleneck is not None:
            pretrained_args.model["add_bottleneck"] = cfg.add_bottleneck

        if "modalities" in pretrained_args.model:
            prenet_blocks = pretrained_args.model["modalities"]["image"]["prenet_depth"]
            model_blocks = pretrained_args.model["depth"]
            with open_dict(pretrained_args):
                dpr = np.linspace(0, cfg.drop_path_rate, model_blocks).tolist()
                pretrained_args.model["modalities"]["image"][
                    "start_drop_path_rate"
                ] = dpr[0]
                pretrained_args.model["modalities"]["image"][
                    "end_drop_path_rate"
                ] = max(0, dpr[prenet_blocks - 1])
                pretrained_args.model["start_drop_path_rate"] = dpr[prenet_blocks]
                pretrained_args.model["end_drop_path_rate"] = dpr[-1]

                if "mae_masking" in pretrained_args.model["modalities"]["image"]:
                    del pretrained_args.model["modalities"]["image"]["mae_masking"]

                if cfg.remove_alibi:
                    pretrained_args.model["modalities"]["image"][
                        "use_alibi_encoder"
                    ] = False
                    if (
                        state is not None
                        and "modality_encoders.IMAGE.alibi_bias" in state["model"]
                    ):
                        del state["model"]["modality_encoders.IMAGE.alibi_bias"]

                pretrained_args.model["encoder_dropout"] = cfg.encoder_dropout
                pretrained_args.model["post_mlp_drop"] = cfg.post_mlp_drop
                pretrained_args.model["attention_dropout"] = cfg.attention_dropout
                pretrained_args.model["activation_dropout"] = cfg.activation_dropout
                pretrained_args.model["dropout_input"] = cfg.dropout_input
                pretrained_args.model["layerdrop"] = cfg.layerdrop

                pretrained_args.model["modalities"]["image"][
                    "prenet_layerdrop"
                ] = cfg.prenet_layerdrop
                pretrained_args.model["modalities"]["image"][
                    "prenet_dropout"
                ] = cfg.prenet_dropout
                
                pretrained_args.model["modalities"]["image"]['target_length'] = cfg.target_length
        else:
            # not d2v multi
            with open_dict(pretrained_args):
                pretrained_args.model["drop_path_rate"] = cfg.drop_path_rate
                pretrained_args.model["block_dropout"] = cfg.encoder_dropout
                pretrained_args.model["attention_dropout"] = cfg.attention_dropout
                pretrained_args.model["activation_dropout"] = cfg.activation_dropout

        task = tasks.setup_task(pretrained_args.task)
        model = task.build_model(pretrained_args.model, from_checkpoint=True)

        self.d2v_multi = "data2vec_multi" in pretrained_args.model._name
        self.linear_classifier = cfg.linear_classifier

        self.model = model

        # adjust position embedding for specific downstream task (due to different fixed clip length) 
        if state is not None and not cfg.no_pretrained_weights:
            interpolate_pos_embed(model, state)

            if "modality_encoders.IMAGE.positional_encoder.pos_embed" in state["model"]:
                state["model"][
                    "modality_encoders.IMAGE.positional_encoder.positions"
                ] = state["model"][
                    "modality_encoders.IMAGE.positional_encoder.pos_embed"
                ]
                
                
                del state["model"][
                    "modality_encoders.IMAGE.positional_encoder.pos_embed"
                ]
            if "modality_encoders.IMAGE.encoder_mask" in state["model"]:
                del state["model"]["modality_encoders.IMAGE.encoder_mask"]
                
            # if cfg.esc50_eval:
            #     num_patches = 256
            #     embed_dim = 768
            #     pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim), requires_grad=False)
            #     emb = get_2d_sincos_pos_embed_flexible(pos_embed.shape[-1],(32,8),cls_token=False)
            #     pos_embed.data.copy_(torch.from_numpy(emb[:num_patches,:]).float().unsqueeze(0))
            #     state['model']["modality_encoders.IMAGE.fixed_positional_encoder.positions"] = pos_embed
            #     state['model']['_ema']["modality_encoders.IMAGE.fixed_positional_encoder.positions"] = pos_embed
                
            # if cfg.spcv2_eval:
            #     num_patches = 64
            #     embed_dim = 768
            #     pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim), requires_grad=False)
            #     emb = get_2d_sincos_pos_embed_flexible(pos_embed.shape[-1],(8,8),cls_token=False)
            #     pos_embed.data.copy_(torch.from_numpy(emb[:num_patches,:]).float().unsqueeze(0))
            #     state['model']["modality_encoders.IMAGE.fixed_positional_encoder.positions"] = pos_embed
            #     state['model']['_ema']["modality_encoders.IMAGE.fixed_positional_encoder.positions"] = pos_embed
                

            model.load_state_dict(state["model"], strict=False) 

        if self.d2v_multi:
            model.remove_pretraining_modules(modality="image")
        else:
            model.remove_pretraining_modules()

        if self.linear_classifier:
            model.requires_grad_(False)

        self.fc_norm = None
        self.fc_norm_cat = None
        self.fc_norm_clap = None

        if self.cfg.prediction_mode == PredictionMode.CLAP_TYPE2:
            self.head = nn.Linear(512, cfg.num_classes)
            if self.cfg.use_fc_norm:
                self.fc_norm = nn.LayerNorm(512, eps=1e-6)
        elif self.cfg.prediction_mode == PredictionMode.CLAP_TYPE4:
            self.head = nn.Linear(768, cfg.num_classes)
            if self.cfg.use_fc_norm:
                self.fc_norm = nn.LayerNorm(768, eps=1e-6)
        elif self.cfg.prediction_mode == PredictionMode.CLAP_TYPE6:
            self.head = nn.Linear(527, cfg.num_classes)
            if self.cfg.use_fc_norm:
                self.fc_norm = nn.LayerNorm(527, eps=1e-6)
        elif self.cfg.prediction_mode in (
            PredictionMode.CONCAT,
            PredictionMode.CONCAT_CLS,
        ):
            # 768-d CAT features (mean-pooled patch tokens, or the CLS token
            # for CONCAT_CLS) + 512-d CLAP audio embedding
            self.head = nn.Linear(pretrained_args.model.embed_dim + 512, cfg.num_classes)
            if self.cfg.use_fc_norm:
                if self.cfg.concat_sep_norm:
                    # C2: normalize each branch on its own; the head still sees
                    # the same 1280-d concatenation.
                    self.fc_norm_cat = nn.LayerNorm(pretrained_args.model.embed_dim, eps=1e-6)
                    self.fc_norm_clap = nn.LayerNorm(512, eps=1e-6)
                else:
                    self.fc_norm = nn.LayerNorm(pretrained_args.model.embed_dim + 512, eps=1e-6)
        else:
            self.head = nn.Linear(pretrained_args.model.embed_dim, cfg.num_classes)
            if self.cfg.use_fc_norm:
                self.fc_norm = nn.LayerNorm(pretrained_args.model.embed_dim, eps=1e-6)
        
        if self.cfg.use_fc_norm:
            for _norm in (self.fc_norm, self.fc_norm_cat, self.fc_norm_clap):
                if _norm is not None:
                    nn.init.constant_(_norm.bias, 0)
                    nn.init.constant_(_norm.weight, 1.0)
        # if self.cfg.use_fc_norm:
        #     self.fc_norm = nn.LayerNorm(pretrained_args.model.embed_dim, eps=1e-6)
        #     nn.init.constant_(self.fc_norm.bias, 0)
        #     nn.init.constant_(self.fc_norm.weight, 1.0)

        # self.head = nn.Linear(pretrained_args.model.embed_dim, cfg.num_classes)

        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.constant_(self.head.bias, 0)

        self.mixup_fn = None
        self.specaug = cfg.specaug
        self.mask_ratio = cfg.mask_ratio

        # spectrogram mixup for fine-tuning
        if cfg.mixup > 0 or cfg.cutmix > 0:
            from ..utils.mixup import Mixup

            self.mixup_fn = Mixup(
                mixup_alpha=cfg.mixup,
                cutmix_alpha=cfg.cutmix,
                cutmix_minmax=None,
                prob=cfg.mixup_prob,
                switch_prob=cfg.mixup_switch_prob,
                mode=cfg.mixup_mode,
                label_smoothing=cfg.label_smoothing,
                num_classes=cfg.num_classes,
            )
            
        # specaug for fine-tuning, you could set mask_ratio = 0 to setup specific freqm and timem
        if self.specaug:
            self.freqm = cfg.freqm
            self.timem = cfg.timem
            
            if self.mask_ratio != 0.0:
                self.freqm = 128 * self.mask_ratio
                self.timem = self.target_length * self.mask_ratio
            
        # group optimizer initialization with layer decay
        if self.model.norm is not None:
            for pn, p in self.model.norm.named_parameters():
                if len(p.shape) == 1 or pn.endswith(".bias"):
                    p.optim_overrides = {"optimizer": {"weight_decay_scale": 0}}

        for _norm in (self.fc_norm, self.fc_norm_cat, self.fc_norm_clap):
            if _norm is None:
                continue
            for pn, p in _norm.named_parameters():
                if len(p.shape) == 1 or pn.endswith(".bias"):
                    p.optim_overrides = {"optimizer": {"weight_decay_scale": 0}}

        for pn, p in self.head.named_parameters():
            if len(p.shape) == 1 or pn.endswith(".bias"):
                p.optim_overrides = {"optimizer": {"weight_decay_scale": 0}}

        if self.d2v_multi:
            mod_encs = list(model.modality_encoders.values())
            assert len(mod_encs) == 1, len(mod_encs)
            blocks = list(mod_encs[0].context_encoder.blocks) + list(model.blocks)
        else:
            blocks = model.blocks

        num_layers = len(blocks) + 1
        layer_scales = list(
            cfg.layer_decay ** (num_layers - i) for i in range(num_layers + 1)
        )

        if self.d2v_multi:
            for n, p in self.model.named_parameters():
                optimizer_override_dict = {}

                if len(p.shape) == 1 or n.endswith(".bias"):
                    optimizer_override_dict["weight_decay_scale"] = 0

                p.optim_overrides = {"optimizer": optimizer_override_dict}

            if cfg.layer_decay > 0:
                for i, b in enumerate(blocks):
                    lid = i + 1
                    if layer_scales[lid] == 1.0:
                        continue

                    for n, p in b.named_parameters():
                        optim_override = getattr(p, "optim_overrides", {})
                        if "optimizer" not in optim_override:
                            optim_override["optimizer"] = {}

                        if cfg.no_decay_blocks:
                            optim_override["optimizer"]["lr_scale"] = layer_scales[lid]
                            p.optim_overrides = optim_override
                        else:
                            optim_override["optimizer"] = {
                                "lr_scale": layer_scales[lid]
                            }
                            p.optim_overrides = optim_override

        else:
            for n, p in self.model.named_parameters():
                optimizer_override_dict = {}
                layer_id = get_layer_id_for_vit(n, num_layers)

                if len(p.shape) == 1 or n.endswith(".bias"):
                    optimizer_override_dict["weight_decay_scale"] = 0

                if cfg.layer_decay > 0:
                    optimizer_override_dict["lr_scale"] = layer_scales[layer_id]
                p.optim_overrides = {"optimizer": optimizer_override_dict}

    @classmethod
    def build_model(cls, cfg: MaeImageClassificationConfig, task=FairseqTask):
        """Build a new model instance."""
        assert hasattr(task, "labels"), f"Task {task} must have an attribute 'labels'"

        return cls(cfg)

    def forward(
        self,
        imgs,
        label=None,
        clap_emb=None,
        mel=None,
    ):
        labels = label
        if clap_emb is not None and imgs is None: # linear mode
            x = clap_emb
        else:
            if self.training and self.mixup_fn is not None and labels is not None:
                imgs, labels = self.mixup_fn(imgs, labels)
                if (
                    clap_emb is not None
                    and self.cfg.prediction_mode
                    in (PredictionMode.CONCAT, PredictionMode.CONCAT_CLS)
                ):
                    # The AS/SPC SFT runs use mixup=0.8: mix the frozen CLAP
                    # embedding with the same lambda/pairing as the spectrogram
                    # so the concatenated readout sees consistent inputs.
                    clap_emb = self.mixup_fn.mix_aux(clap_emb)

            if self.training and self.specaug:
                imgs = self.spectrogram_augment(imgs)

            if self.linear_classifier:
                with torch.no_grad():
                    x = self.model_forward(imgs)
            else:
                x = self.model_forward(imgs)

            # different prediction mode
            if self.cfg.prediction_mode == PredictionMode.MEAN_POOLING:
                x = x.mean(dim=1)
            elif self.cfg.prediction_mode == PredictionMode.CLS_TOKEN:
                x = x[:, 0]
            elif self.cfg.prediction_mode in (
                PredictionMode.CONCAT,
                PredictionMode.CONCAT_CLS,
            ):
                # R1 Major 4: direct concatenation of CLAP and CAT representations.
                # CONCAT: model_forward removed extra tokens, so the mean pools
                # patch tokens only. CONCAT_CLS: model_forward keeps the CLS
                # token, which becomes the CAT side of the concatenation. The
                # CLAP side is the frozen precomputed embedding in net_input.
                assert clap_emb is not None, (
                    "CONCAT prediction mode requires CLAP embeddings: set "
                    "task.load_clap_emb=true and use a json manifest with clap_path"
                )
                # C1: modality dropout on the frozen CLAP branch (train only).
                if self.training and self.cfg.clap_dropout > 0.0:
                    _keep = (
                        torch.rand(clap_emb.size(0), 1, device=clap_emb.device)
                        >= self.cfg.clap_dropout
                    ).to(clap_emb.dtype)
                    clap_emb = clap_emb * _keep
                if self.cfg.prediction_mode == PredictionMode.CONCAT_CLS:
                    _cat_feat = x[:, 0]
                else:
                    _cat_feat = x.mean(dim=1)
                if self.fc_norm_cat is not None:
                    # C2: per-branch LayerNorm (fc_norm stays None in this mode)
                    x = torch.cat(
                        [self.fc_norm_cat(_cat_feat), self.fc_norm_clap(clap_emb)],
                        dim=-1,
                    )
                else:
                    x = torch.cat([_cat_feat, clap_emb], dim=-1)
            elif self.cfg.prediction_mode == PredictionMode.LIN_SOFTMAX:
                dtype = x.dtype
                x = F.logsigmoid(x.float())
                x = torch.logsumexp(x + x, dim=1) - torch.logsumexp(x + 1e-6, dim=1)
                x = x.clamp(max=0)
                x = x - torch.log(-(torch.expm1(x)))
                x = torch.nan_to_num(x, nan=0, posinf=0, neginf=0)
                x = x.to(dtype=dtype)
            elif self.cfg.prediction_mode == PredictionMode.CLAP_TYPE1 or self.cfg.prediction_mode == PredictionMode.CLAP_TYPE3 or self.cfg.prediction_mode == PredictionMode.CLAP_TYPE5:
                raise Exception(f"unknown prediction mode {self.cfg.prediction_mode.name}")
            elif self.cfg.prediction_mode == PredictionMode.CLAP_TYPE2 or self.cfg.prediction_mode == PredictionMode.CLAP_TYPE4 or self.cfg.prediction_mode == PredictionMode.CLAP_TYPE6:
                x = x[:,0]
                x = self.model.clap_proj(x)
            else:
                raise Exception(f"unknown prediction mode {self.cfg.prediction_mode.name}")

        # layer norm and project
        if self.fc_norm is not None:
            x = self.fc_norm(x)

        x = self.head(x)

        if labels is None:
            return x
        
        x = torch.nan_to_num(x)
        
        # logs for different downstream task    ESC-50 && SPC-2 -> single label    AS (AS2M,AS20K) -> multilabel
        if not self.audio_mae or (self.audio_mae and (self.esc50_eval or self.spcv2_eval )):
            if self.training and self.mixup_fn is not None and not self.spcv2_eval:
                loss = -labels * F.log_softmax(x.float(), dim=-1)
                
            elif self.mixup_fn is not None and self.spcv2_eval:
                loss = F.binary_cross_entropy_with_logits(
                    x, labels.float(), reduction="none"
                )
                
            else:
                loss = F.cross_entropy(
                    x.float(),
                    labels,
                    label_smoothing=self.cfg.label_smoothing if self.training else 0,
                    reduction="none",
                )

            result = {
                "losses": {"regression": loss},
                "sample_size": imgs.size(0),
            }

            if not self.training:
                with torch.no_grad():
                    pred = x.argmax(-1)
                    labels = labels.argmax(-1)
                    correct = (pred == labels).sum()
                    result["correct"] = correct
                    
        else:
            loss = F.binary_cross_entropy_with_logits(
                x, labels.float(), reduction="none"
            )

            result = {
                "losses": {
                    "main": loss,
                },
                "sample_size": labels.sum(),
            }

            if not self.training:
                result["_predictions"] = torch.sigmoid(x) 
                result["_targets"] = labels


        return result

    def model_forward(self, imgs, return_hidden_states=False):
        if self.d2v_multi:
            model_outputs = self.model.extract_features(
                imgs,
                mode="IMAGE",
                mask=False,
                remove_extra_tokens=(
                    self.cfg.prediction_mode
                    not in (PredictionMode.CLS_TOKEN, PredictionMode.CONCAT_CLS)
                ),
            )
            if self.cfg.linear_layer == 0:
                x = model_outputs["x"]
            else:
                x = model_outputs["layer_results"][self.cfg.linear_layer - 1]

            if return_hidden_states:
                hidden_states = {
                    "layer_results": model_outputs.get("layer_results", None),
                    "extractor_layer_results": model_outputs.get("extractor_layer_results", None),
                    "mask_extractor_layer_results": model_outputs.get("mask_extractor_layer_results", None),
                    "patch_embed_output": model_outputs.get("patch_embed_output", None),
                }
                return x, hidden_states
        else:
            x = self.model(imgs, predictions_only=True)
            if (
                "no_cls" not in self.model.cfg or not self.model.cfg.no_cls
            ) and self.cfg.prediction_mode not in (
                PredictionMode.CLS_TOKEN,
                PredictionMode.CONCAT_CLS,
            ):
                x = x[:, 1:]

            if return_hidden_states:
                hidden_states = {
                    "layer_results": None,
                    "extractor_layer_results": None,
                    "mask_extractor_layer_results": None,
                    "patch_embed_output": None,
                }
                return x, hidden_states

        return x

    # specaug
    def spectrogram_augment(self,spec):
        freq_masking = torchaudio.transforms.FrequencyMasking(self.freqm,iid_masks=True)
        time_masking = torchaudio.transforms.TimeMasking(self.timem,iid_masks=True)
        spec_ = spec.transpose(2,3)
        input_with_freq_mask = freq_masking(spec_)
        input_with_time_freq_mask = time_masking(input_with_freq_mask)
        input_with_time_freq_mask = torch.transpose(input_with_time_freq_mask, 2, 3)
        return input_with_time_freq_mask