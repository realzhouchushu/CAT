# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import logging
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import numpy as np

from dataclasses import dataclass, field
from typing import Optional, Callable
from functools import partial
from omegaconf import II
from enum import Enum, auto
from fairseq.modules import EMAModule, EMAModuleConfig
from fairseq.dataclass import FairseqDataclass
from fairseq.models import BaseFairseqModel, register_model

from .base import (
    MaskSeed,
    D2vModalityConfig,
    ModalitySpecificEncoder, 
    get_annealed_rate,
)

from .modules import (
    D2vDecoderConfig,
    AltBlock,
    Decoder1d,
)

from .images import (
    D2vImageConfig,
    ImageEncoder,
)

logger = logging.getLogger(__name__)

# we follow the work of data2vec 2.0 on image modality and Audio-MAE in EAT 
class Modality(Enum):
    AUDIO = auto()
    IMAGE = auto()
    TEXT = auto()

@dataclass
class D2vModalitiesConfig(FairseqDataclass):
    image: D2vImageConfig = D2vImageConfig()
    
@dataclass
class Data2VecMultiConfig(FairseqDataclass):

    loss_beta: float = field(
        default=0, metadata={"help": "beta for smooth l1 loss. 0 means use l2 loss"}
    )
    
    loss_scale: Optional[float] = field(
        default=None,
        metadata={
            "help": "scale the reconstruction loss by this constant. if None then scales by 1/sqrt(dim)"
        },
    )

    depth: int = 12
    add_conv: bool = False
    
    # standard vision Transformer
    start_drop_path_rate: float = 0
    end_drop_path_rate: float = 0
    num_heads: int = 12
    norm_eps: float = 1e-6
    norm_affine: bool = True
    encoder_dropout: float = 0.1
    post_mlp_drop: float = 0.1
    attention_dropout: float = 0.1
    activation_dropout: float = 0.0
    dropout_input: float = 0.0
    layerdrop: float = 0.0
    embed_dim: int = 768
    mlp_ratio: float = 4
    layer_norm_first: bool = False

    # clap cls projection type
    proj_type: Optional[int] = None

    # EAT averages all Transformer block output (12 layers in total) 
    average_top_k_layers: int = field(
        default=12, metadata={"help": "how many layers to average"}
    )

    end_of_block_targets: bool = False

    # clone batch for multi-mask strategy
    clone_batch: int = 16

    # normalization for teacher Transformer layer output
    layer_norm_target_layer: bool = False
    batch_norm_target_layer: bool = False
    instance_norm_target_layer: bool = False
    instance_norm_targets: bool = False
    layer_norm_targets: bool = False

    # EMA settings
    ema_decay: float = field(default=0.999, metadata={"help": "initial ema decay rate"})
    ema_same_dtype: bool = True
    log_norms: bool = True
    ema_end_decay: float = field(
        default=0.9999, metadata={"help": "final ema decay rate"}
    )

    ema_anneal_end_step: int = II("optimization.max_update")

    # In EAT, the Transformer encoder and the CNN encoder are both EMA updated
    ema_encoder_only: bool = field(
        default=True,
        metadata={
            "help": "whether to momentum update only the shared transformer encoder"
        },
    )

    max_update: int = II("optimization.max_update")

    modalities: D2vModalitiesConfig = D2vModalitiesConfig()

    shared_decoder: Optional[D2vDecoderConfig] = None

    min_target_var: float = field(
        default=0.1, metadata={"help": "stop training if target var falls below this"}
    )
    min_pred_var: float = field(
        default=0.01,
        metadata={"help": "stop training if prediction var falls below this"},
    )

    supported_modality: Optional[Modality] = None
    mae_init: bool = False

    seed: int = II("common.seed")

    skip_ema: bool = False

    add_bottleneck: bool = False
    bottleneck_dim: int = 128

    # d2v_loss is the frame-level loss while cls_loss is the utterance-level loss
    cls_loss: float = 0
    clap_loss: float = 0
    clap_loss_type: str = "mse"
    clap_loss_layer: int = 0
    clap_pooling: str = "cls"  # cls or mean over visible non-CLS tokens
    recon_loss: float = 0
    d2v_loss: float = 1

    dispersive_loss: float = 0
    dispersive_loss_layer: int = 0

    decoder_group: bool = False

    # the experiment of using dino loss instead of direct utterance loss (not included in our paper)
    utterance_level: bool = field(default=False, metadata={"help": "if true, we will add utterance-level loss to the total loss"})
    init_center_token_zero: bool = field(default=False, metadata={"help": "if true, we will initialize the centor token with zero vertors"})
    center_exp: float = field(default=0.9, metadata={"help": "this value control the exponent decay of center value's coefficient"})
    softmax_temperature_student: float = field(default=0.1, metadata={"help": "this value control the temperature of softmax function of student output in the dino loss"})
    softmax_temperature_teacher: float = field(default=0.05, metadata={"help": "this value control the temperature of softmax function in teacher output the dino loss"})

# TODO: (chushu) [2025.09.12]: change model name
@register_model("data2vec_multi", dataclass=Data2VecMultiConfig)
class Data2VecMultiModel(BaseFairseqModel):
    def make_modality_encoder(
        self,
        cfg: D2vModalityConfig,
        embed_dim: int,
        make_block: Callable[[float], nn.ModuleList],
        norm_layer: Callable[[int], nn.LayerNorm],
        layer_norm_first: bool,
        alibi_biases,
        task,
        add_conv,
    ) -> ModalitySpecificEncoder:
        if cfg.type.value == Modality.IMAGE.value:
            enc_cls = ImageEncoder
        else:
            raise Exception(f"unsupported modality {cfg.type}")

        return enc_cls(
            cfg,
            embed_dim,
            make_block,
            norm_layer,
            layer_norm_first,
            alibi_biases,
            task,
            add_conv
        )

    def __init__(self, cfg: Data2VecMultiConfig, modalities, skip_ema=False, task=None):
        super().__init__()
        self.cfg = cfg
        self.modalities = modalities
        self.task = task

        make_layer_norm = partial(
            nn.LayerNorm, eps=cfg.norm_eps, elementwise_affine=cfg.norm_affine
        )

        def make_block(drop_path, dim=None, heads=None):
            return AltBlock(
                cfg.embed_dim if dim is None else dim,
                cfg.num_heads if heads is None else heads,
                cfg.mlp_ratio,
                qkv_bias=True,
                drop=cfg.encoder_dropout,
                attn_drop=cfg.attention_dropout,
                mlp_drop=cfg.activation_dropout,
                post_mlp_drop=cfg.post_mlp_drop,
                drop_path=drop_path,
                norm_layer=make_layer_norm,
                layer_norm_first=cfg.layer_norm_first,
                ffn_targets=not cfg.end_of_block_targets,
            )

        self.alibi_biases = {}
        self.modality_encoders = nn.ModuleDict()
        
        # extract CNN encoder and CNN decoder from modified data2vec image modality (see image.py)
        for mod in self.modalities:
            mod_cfg = getattr(cfg.modalities, mod.name.lower())
            enc = self.make_modality_encoder(
                mod_cfg,
                cfg.embed_dim,
                make_block,
                make_layer_norm,
                cfg.layer_norm_first,
                self.alibi_biases,
                task,
                cfg.add_conv
            )
            self.modality_encoders[mod.name] = enc
        
        if cfg.add_bottleneck:
            self.bottleneck = nn.Linear(cfg.embed_dim, cfg.bottleneck_dim)
            self.unbottleneck = nn.Linear(cfg.bottleneck_dim, cfg.embed_dim)
            self.bottleneck.apply(self._init_weights)
            self.unbottleneck.apply(self._init_weights)

        self.ema = None

        self.average_top_k_layers = cfg.average_top_k_layers
        self.loss_beta = cfg.loss_beta
        self.loss_scale = cfg.loss_scale
        self.utterance_level = cfg.utterance_level

        self.dropout_input = nn.Dropout(cfg.dropout_input)

        dpr = np.linspace(cfg.start_drop_path_rate, cfg.end_drop_path_rate, cfg.depth)

        self.blocks = nn.ModuleList([make_block(dpr[i]) for i in range(cfg.depth)])

        self.norm = None
        if cfg.layer_norm_first:
            self.norm = make_layer_norm(cfg.embed_dim)

        if self.cfg.mae_init:
            self.apply(self._init_weights)
        else:
            from fairseq.modules.transformer_sentence_encoder import init_bert_params

            self.apply(init_bert_params)

        for mod_enc in self.modality_encoders.values():
            mod_enc.reset_parameters()

        # make teacher model
        if not skip_ema:
            self.ema = self.make_ema_teacher(cfg.ema_decay)
            self.shared_decoder = (
                Decoder1d(cfg.shared_decoder, cfg.embed_dim)
                if self.cfg.shared_decoder is not None
                else None
            )
            if self.shared_decoder is not None:
                self.shared_decoder.apply(self._init_weights)

            self.recon_proj = None
            if cfg.recon_loss > 0:
                self.recon_proj = nn.Linear(cfg.embed_dim, cfg.embed_dim//3)
                
            self.cls_proj = None
            if cfg.utterance_level:
                self.cls_proj = nn.Linear(cfg.embed_dim, cfg.embed_dim)
            
            # self.clap_proj = None
            if cfg.proj_type == 1: # clap
                self.clap_proj = nn.Linear(512, cfg.embed_dim)
                logger.info("making clap proj 512 to 768")
            elif cfg.proj_type == 2:
                self.clap_proj = nn.Linear(cfg.embed_dim, 512)
                logger.info("making clap proj 768 to 512")
            elif cfg.proj_type == 3: # ast mlp_head input
                self.clap_proj = nn.Linear(768, cfg.embed_dim)
                logger.info("making clap proj 768 to 768")
            elif cfg.proj_type == 4: 
                self.clap_proj = nn.Linear(cfg.embed_dim, 768)
                logger.info("making clap proj 768 to 768")
            elif cfg.proj_type == 5: # ast mlp_head output
                self.clap_proj = nn.Linear(527, cfg.embed_dim)
                logger.info("making clap proj 527 to 768")
            elif cfg.proj_type == 6:
                self.clap_proj = nn.Linear(cfg.embed_dim, 527)
                logger.info("making clap proj 768 to 527")
            else:
                logger.info("making clap proj disabled")

        for pn, p in self.named_parameters():
            if len(p.shape) == 1 or pn.endswith(".bias") or "alibi_scale" in pn:
                p.optim_overrides = {"optimizer": {"weight_decay_scale": 0}}
            if cfg.decoder_group and "decoder" in pn:
                p.param_group = "decoder"
        
        # dino loss experiment
        self.center = None
        if self.utterance_level:
            self.center_exp = cfg.center_exp
            self.soft_tem_s = cfg.softmax_temperature_student
            self.soft_tem_t = cfg.softmax_temperature_teacher
            self.center = nn.Parameter(
                    torch.zeros(1, 1, cfg.embed_dim, requires_grad=False)
                )
            if not cfg.init_center_token_zero:
                nn.init.normal_(self.center)
            elif self.center.size(1) > 1:
                nn.init.normal_(self.center[:, 1:])

        self.num_updates = 0
    
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        logging.info(f"total params: {total_params:,}")
        logging.info(f"trainable params: {trainable_params:,}")
        logging.info(f"non-trainable params: {total_params - trainable_params:,}")
        logging.info(f"trainable params ratio: {trainable_params/total_params*100:.2f}%")

    def _init_weights(self, m):

        try:
            from apex.normalization import FusedLayerNorm

            fn = FusedLayerNorm
        except:
            fn = nn.LayerNorm

        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm) or isinstance(m, fn):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)

    @torch.no_grad()
    def make_ema_teacher(self, ema_decay):
        ema_config = EMAModuleConfig(
            ema_decay=ema_decay,
            ema_fp32=True,
            log_norms=self.cfg.log_norms,
            add_missing_params=False,
        )

        model_copy = self.make_target_model()

        return EMAModule(
            model_copy,
            ema_config,
            copy_model=False,
        )

    # teacher model (with independent CNN encoder and Transformer encoder)
    def make_target_model(self):
        logger.info("making target model")

        model_copy = Data2VecMultiModel(
            self.cfg, self.modalities, skip_ema=True, task=self.task
        )

        if self.cfg.ema_encoder_only:
            model_copy = model_copy.blocks
            for p_s, p_t in zip(self.blocks.parameters(), model_copy.parameters()):
                p_t.data.copy_(p_s.data)
        else:
            # TODO: (chushu) [2025.09.12] image local_encoder overwrited
            for p_s, p_t in zip(self.parameters(), model_copy.parameters()):
                p_t.data.copy_(p_s.data)

            for mod_enc in model_copy.modality_encoders.values():
                mod_enc.decoder = None
                if not mod_enc.modality_cfg.ema_local_encoder:
                    mod_enc.local_encoder = None
                    mod_enc.project_features = None

        model_copy.requires_grad_(False)
        return model_copy

    # teacher model updated with EMA
    def set_num_updates(self, num_updates):
        super().set_num_updates(num_updates)

        if self.ema is not None and (
            (self.num_updates == 0 and num_updates > 1)
            or self.num_updates >= num_updates
        ):
            pass
        elif self.training and self.ema is not None:
            ema_weight_decay = None
            if self.cfg.ema_decay != self.cfg.ema_end_decay:
                if num_updates >= self.cfg.ema_anneal_end_step:
                    decay = self.cfg.ema_end_decay
                else:
                    decay = get_annealed_rate(
                        self.cfg.ema_decay,
                        self.cfg.ema_end_decay,
                        num_updates,
                        self.cfg.ema_anneal_end_step,
                    )
                self.ema.set_decay(decay, weight_decay=ema_weight_decay)
            if self.ema.get_decay() < 1:
                self.ema.step(self.blocks if self.cfg.ema_encoder_only else self)

        self.num_updates = num_updates

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        state = super().state_dict(destination, prefix, keep_vars)

        if self.ema is not None:
            state[prefix + "_ema"] = self.ema.fp32_params

        return state

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        k = prefix + "_ema"
        if self.ema is not None:
            assert k in state_dict
            self.ema.restore(state_dict[k], True)
            del state_dict[k]
        elif k in state_dict:
            del state_dict[k]

        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @classmethod
    def build_model(cls, cfg: Data2VecMultiConfig, task=None):
        """Build a new model instance."""
        if task is None or not hasattr(task, "supported_modalities"):
            modalities = (
                [cfg.supported_modality]
                if cfg.supported_modality is not None
                else [
                    Modality.AUDIO,
                    Modality.IMAGE,
                    Modality.TEXT,
                ]
            )
        else:
            modalities = task.supported_modalities
        return cls(cfg, modalities, task=task, skip_ema=cfg.skip_ema)

    def forward(
        self,
        source,
        target=None,
        id=None,
        mode=None,
        padding_mask=None,
        mask=True,
        features_only=False,
        force_remove_masked=False,
        remove_extra_tokens=True,
        precomputed_mask=None,
        clap_emb=None,
    ):
        if mode is None:
            assert self.cfg.supported_modality is not None
            mode = self.cfg.supported_modality

        if isinstance(mode, Modality):
            mode = mode.name

        feature_extractor = self.modality_encoders[mode]
        #TODO: (chushu) [2025.8.19] unknow change here, self.num_extra_tokens

        mask_seeds = None
        if id is not None:
            mask_seeds = MaskSeed(seed=self.cfg.seed, update=self.num_updates, ids=id)

        # extract (unmasked) features using CNN encoder
        extractor_out = feature_extractor(
            source,
            padding_mask,
            mask,
            remove_masked=not features_only or force_remove_masked,
            clone_batch=self.cfg.clone_batch if not features_only else 1,
            mask_seeds=mask_seeds,
            precomputed_mask=precomputed_mask,
        )

        # x in shape ( batch_size * clone batch, patch_frame(64) * patch_freqency(8) * unmask_ratio(0.2) + 1(cls_token), 768(feature dimension) )
        # EAT does not employ the ablibi mechanism in Transformer
        x = extractor_out["x"]
        encoder_mask = extractor_out["encoder_mask"]
        masked_padding_mask = extractor_out["padding_mask"]
        masked_alibi_bias = extractor_out.get("alibi_bias", None)
        alibi_scale = extractor_out.get("alibi_scale", None)

        if self.dropout_input is not None:
            x = self.dropout_input(x)
        
        if self.cfg.add_bottleneck:
            x = self.bottleneck(x)
            x = self.unbottleneck(x)

        # standard Transformer (for student encoder)
        layer_results = []
        for i, blk in enumerate(self.blocks):
            if (
                not self.training
                or self.cfg.layerdrop == 0
                or (np.random.random() > self.cfg.layerdrop)
            ):
                ab = masked_alibi_bias
                if ab is not None and alibi_scale is not None:
                    scale = (
                        alibi_scale[i]
                        if alibi_scale.size(0) > 1
                        else alibi_scale.squeeze(0)
                    )
                    ab = ab * scale.type_as(ab)

                x, lr = blk(
                    x,
                    padding_mask=masked_padding_mask,
                    alibi_bias=ab,
                )
                if features_only or self.cfg.clap_loss_layer != 0 or self.cfg.dispersive_loss_layer != 0:
                    layer_results.append(lr)

        if self.norm is not None:
            x = self.norm(x)

        # extract features for fine-tuning
        if features_only:
            if remove_extra_tokens:
                x = x[:, feature_extractor.modality_cfg.num_extra_tokens :]
                if masked_padding_mask is not None:
                    masked_padding_mask = masked_padding_mask[
                        :, feature_extractor.modality_cfg.num_extra_tokens :
                    ]

            return {
                "x": x,
                "padding_mask": masked_padding_mask,
                "layer_results": layer_results,
                "extractor_layer_results": extractor_out.get("extractor_layer_results", None),
                "mask_extractor_layer_results": extractor_out.get("mask_extractor_layer_results", None),
                "patch_embed_output": extractor_out.get("patch_embed_output", None),
                "mask": encoder_mask,
            }

        # decode features merged with masked tokens, dx in shape (batch_size * clone_batch, patch, 768)
        xs = []
        if self.shared_decoder is not None:
            dx = self.forward_decoder(
                x,
                feature_extractor,
                self.shared_decoder,
                encoder_mask,
            )
            xs.append(dx)
        if feature_extractor.decoder is not None:
            dx = self.forward_decoder(
                x,
                feature_extractor,
                feature_extractor.decoder,
                encoder_mask,
            )
            xs.append(dx)
            orig_x = x

        assert len(xs) > 0

        p = next(self.ema.model.parameters())
        device = x.device
        dtype = x.dtype
        ema_device = p.device
        ema_dtype = p.dtype

        if not self.cfg.ema_same_dtype:
            dtype = ema_dtype

        if ema_device != device or ema_dtype != dtype:
            logger.info(f"adjusting ema dtype to {dtype} and device to {device}")
            self.ema.model = self.ema.model.to(dtype=dtype, device=device)
            ema_dtype = dtype

            def to_device(d):
                for k, p in d.items():
                    if isinstance(d[k], dict):
                        to_device(d[k])
                    else:
                        d[k] = p.to(device=device)

            to_device(self.ema.fp32_params)
        tm = self.ema.model

        # encode audio spectrogram using teacher model
        with torch.no_grad():
            tm.eval()

            if self.cfg.ema_encoder_only:
                assert target is None
                ema_input = extractor_out["local_features"]
                ema_input = feature_extractor.contextualized_features(
                    ema_input.to(dtype=ema_dtype),
                    padding_mask,
                    mask=False,
                    remove_masked=False,
                )
                ema_blocks = tm
            else:
                ema_blocks = tm.blocks
                if feature_extractor.modality_cfg.ema_local_encoder:
                    inp = (
                        target.to(dtype=ema_dtype)
                        if target is not None
                        else source.to(dtype=ema_dtype)
                    )
                    ema_input = tm.modality_encoders[mode](
                        inp,
                        padding_mask,
                        mask=False,
                        remove_masked=False,
                    )
                else:
                    assert target is None
                    ema_input = extractor_out["local_features"]
                    ema_feature_enc = tm.modality_encoders[mode]
                    ema_input = ema_feature_enc.contextualized_features(
                        ema_input.to(dtype=ema_dtype),
                        padding_mask,
                        mask=False,
                        remove_masked=False,
                    )

            ema_padding_mask = ema_input["padding_mask"]
            ema_alibi_bias = ema_input.get("alibi_bias", None)
            ema_alibi_scale = ema_input.get("alibi_scale", None)
            ema_input = ema_input["x"]

            # extract target features using teacher CNN encoder
            # ema_input in shape (batch_size, patch + 1(cls_token), feature_dimension)
            y = []
            ema_x = []
            extra_tokens = feature_extractor.modality_cfg.num_extra_tokens
            for i, blk in enumerate(ema_blocks):  
                ab = ema_alibi_bias
                if ab is not None and alibi_scale is not None:
                    scale = (
                        ema_alibi_scale[i]
                        if ema_alibi_scale.size(0) > 1
                        else ema_alibi_scale.squeeze(0)
                    )
                    ab = ab * scale.type_as(ab)

                ema_input, lr = blk(
                    ema_input,
                    padding_mask=ema_padding_mask,
                    alibi_bias=ab,
                )
                y.append(lr[:, extra_tokens:])
                ema_x.append(ema_input[:, extra_tokens:])

        # EAT utilize total 12 Transformer block layer output average as target  
        y = self.make_targets(y, self.average_top_k_layers)
        orig_targets = y

        # multiply the target value according to the number of clone batch
        if self.cfg.clone_batch > 1:
            y = y.repeat_interleave(self.cfg.clone_batch, 0)

        # extract values in masked position to make prediction
        masked = encoder_mask.mask.unsqueeze(-1)
        masked_b = encoder_mask.mask.bool()
        y = y[masked_b]     

        if xs[0].size(1) == masked_b.size(1):
            xs = [x[masked_b] for x in xs]
        else:
            xs = [x.reshape(-1, x.size(-1)) for x in xs]
            

        sample_size = masked.sum().long()

        result = {
            "losses": {},
            "sample_size": sample_size,
        }

        sample_size = result["sample_size"]

        def disp_loss(z): # Dispersive Loss implementation (InfoNCE-L2 variant)
            z = z.reshape((z.shape[0],-1)) # flatten
            diff = torch.nn.functional.pdist(z.float()).pow(2)/z.shape[1] # pairwise distance
            def create_pdist_mask(z, clone_batch):
                B = z.shape[0]
                num_classes = B // clone_batch
                labels = torch.arange(num_classes).repeat_interleave(clone_batch)
                indices = torch.combinations(torch.arange(B), r=2)
                pair_labels_i = labels[indices[:, 0]]
                pair_labels_j = labels[indices[:, 1]]
                mask = (pair_labels_i != pair_labels_j).float()
                return mask.cuda()
            if self.cfg.clone_batch > 1:
                mask = create_pdist_mask(z, self.cfg.clone_batch)
                diff = diff * mask
            diff = torch.concat((diff, diff, torch.zeros(z.shape[0]).cuda()))  # match JAX implementation of full BxB matrix
            return torch.log(torch.exp(-diff).mean()) # calculate loss
        
        if self.cfg.dispersive_loss_layer == 0:
            disp_z = x[:, extra_tokens - 1]
        else:
            disp_z = layer_results[self.cfg.dispersive_loss_layer - 1][:, extra_tokens - 1] # (B, 1(temp), D)
        if self.cfg.dispersive_loss > 0:
            result["losses"]["dispersive"] = disp_loss(disp_z) * (
                self.cfg.dispersive_loss * sample_size
            )

        # clap loss codes
        clap_tokens = x if self.cfg.clap_loss_layer == 0 else layer_results[self.cfg.clap_loss_layer - 1]
        if self.cfg.clap_pooling == "cls":
            assert extra_tokens > 0
            clap_cls_pred = clap_tokens[:, extra_tokens - 1]
        elif self.cfg.clap_pooling == "mean":
            patch_tokens = clap_tokens[:, extra_tokens:]
            if masked_padding_mask is None:
                clap_cls_pred = patch_tokens.mean(dim=1)
            else:
                valid = ~masked_padding_mask[:, extra_tokens:]
                clap_cls_pred = (patch_tokens * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1).clamp_min(1).unsqueeze(-1)
        else:
            raise ValueError(f"Unknown clap_pooling: {self.cfg.clap_pooling}")
        # logger.info(f"cls_pred: {cls_pred.shape}, clap_cls_pred: {clap_cls_pred.shape}")
        if self.cfg.proj_type and self.cfg.clap_loss > 0:
            if self.cfg.proj_type % 2 == 1:
                clap_emb = self.clap_proj(clap_emb)
            else:
                clap_cls_pred = self.clap_proj(clap_cls_pred)
            # logger.info(f"clap_cls_pred: {clap_cls_pred.shape}, clap_emb: {clap_emb.shape}")
            clap_emb = clap_emb.repeat_interleave(self.cfg.clone_batch, 0)
            
            result["losses"]["clap"] = self.d2v_loss(clap_cls_pred, clap_emb, loss_type=self.cfg.clap_loss_type) * (
                self.cfg.clap_loss * sample_size
            )
        
        # EAT employ utterance-level loss by using mean pooling in patch dimension
        if self.cfg.cls_loss > 0 and not self.utterance_level:
            # cls loss codes
            assert extra_tokens > 0
            cls_target = orig_targets.mean(dim=1)
            if self.cfg.clone_batch > 1:
                cls_target = cls_target.repeat_interleave(self.cfg.clone_batch, 0)
            cls_pred = x[:, extra_tokens - 1]
            
            result["losses"]["cls"] = self.d2v_loss(cls_pred, cls_target) * (
                self.cfg.cls_loss * sample_size
            )

        # dino loss experiment
        if self.cfg.cls_loss > 0 and self.utterance_level:
            assert extra_tokens > 0
            cls_target = orig_targets.mean(dim=1)
            if self.cfg.clone_batch > 1:
                cls_target = cls_target.repeat_interleave(self.cfg.clone_batch, 0)  #(btz*clone,1,768)
            cls_pred = x[:, extra_tokens - 1]
            cls_target = cls_target - self.center
            
            cls_pred = cls_pred.squeeze(dim=1)
            cls_target = cls_target.squeeze(dim=1)
            
            result["losses"]["cls"] = self.dino_loss(cls_pred, cls_target) * (
                self.cfg.cls_loss * sample_size
            )
            
            self.center = self.center_exp * self.center + (1 - self.center_exp) * (cls_target.mean(dim=0))
            
        if self.cfg.recon_loss > 0:

            with torch.no_grad():
                target = feature_extractor.patchify(source)  #(btz,1,512,16*16)
                mean = target.mean(dim=-1, keepdim=True)
                var = target.var(dim=-1, keepdim=True)
                target = (target - mean) / (var + 1.0e-6) ** 0.5   #(btz,1,512,1)

                if self.cfg.clone_batch > 1:
                    target = target.repeat_interleave(self.cfg.clone_batch, 0)  #(btz*clone_btz,1,512,1)

                if masked_b is not None:
                    target = target[masked_b]

            recon = xs[0]
            if self.recon_proj is not None:
                recon = self.recon_proj(recon)

            result["losses"]["recon"] = (
                self.d2v_loss(recon, target.float()) * self.cfg.recon_loss
            )

        if self.cfg.d2v_loss > 0:
            for i, x in enumerate(xs):
                reg_loss = self.d2v_loss(x, y)
                n = f"{mode}_regression_{i}" if len(xs) > 1 else f"{mode}_regression"
                result["losses"][n] = reg_loss * self.cfg.d2v_loss

        # compute state for logs
        suffix = "" if len(self.modalities) == 1 else f"_{mode}"
        with torch.no_grad():
            if encoder_mask is not None:
                result["masked_pct"] = 1 - (
                    encoder_mask.ids_keep.size(1) / encoder_mask.ids_restore.size(1)
                )
            for i, x in enumerate(xs):
                n = f"pred_var{suffix}_{i}" if len(xs) > 1 else f"pred_var{suffix}"
                result[n] = self.compute_var(x.float())
            if self.ema is not None:
                for k, v in self.ema.logs.items():
                    result[k] = v

            y = y.float()
            result[f"target_var{suffix}"] = self.compute_var(y)

            if self.num_updates > 5000:
                if result[f"target_var{suffix}"] < self.cfg.min_target_var:
                    logger.error(
                        f"target var is {result[f'target_var{suffix}'].item()} < {self.cfg.min_target_var}, exiting ({mode})"
                    )
                    raise Exception(
                        f"target var is {result[f'target_var{suffix}'].item()} < {self.cfg.min_target_var}, exiting ({mode})"
                    )

                for k in result.keys():
                    if k.startswith("pred_var") and result[k] < self.cfg.min_pred_var:
                        logger.error(
                            f"{k} is {result[k].item()} < {self.cfg.min_pred_var}, exiting ({mode})"
                        )
                        raise Exception(
                            f"{k} is {result[k].item()} < {self.cfg.min_pred_var}, exiting ({mode})"
                        )

            result["ema_decay"] = self.ema.get_decay() * 1000

        return result

    def forward_decoder(
        self,
        x,
        feature_extractor,
        decoder,
        mask_info,
    ):
        x = feature_extractor.decoder_input(x, mask_info)
        x = decoder(*x)

        return x

    def d2v_loss(self, x, y, loss_type="mse"):
        x = x.view(-1, x.size(-1)).float()
        y = y.view(-1, x.size(-1)).float()

        if loss_type=="mse":
            if self.loss_beta == 0:
                loss = F.mse_loss(x, y, reduction="none")
            else:
                loss = F.smooth_l1_loss(x, y, reduction="none", beta=self.loss_beta)
        elif loss_type=="cosine":
            # loss = F.cosine_embedding_loss(x, y, reduction="none")
            loss = 1 - F.cosine_similarity(x, y, dim=-1, eps=1e-6)
        elif loss_type=="l1":
            loss = F.l1_loss(x, y, reduction="none")
        elif loss_type=="ce": # changed from bce to kl
            # loss = F.cross_entropy(x, y, reduction="none")
            # criterion = nn.BCELoss()
            # loss = criterion(torch.sigmoid(x), torch.sigmoid(y))

            # Use KL divergence between distributions induced by logits x (pred) and y (target)
            # Inputs: x as logits -> log_softmax; y as logits/real -> softmax
            log_p = F.log_softmax(y, dim=-1) # target
            q = F.softmax(x, dim=-1) # pred
            loss = F.kl_div(log_p, q, reduction="none")
            return loss
        else:
            raise NotImplementedError()

        if self.loss_scale is not None:
            scale = self.loss_scale
        else:
            scale = 1 / math.sqrt(x.size(-1))

        reg_loss = loss * scale

        return reg_loss
    
    def dino_loss(self,s,t):
        t = t.detach()
        s = F.softmax(s/self.soft_tem_s,dim=1)
        t = F.softmax((t-self.center)/self.soft_tem_t,dim=1)
        return - (t * torch.log(s)).sum(dim=1).mean()
    
    # average top-k layers output from teacher model
    def make_targets(self, y, num_layers):

        with torch.no_grad():
            target_layer_results = y[-num_layers:]

            permuted = False
            if self.cfg.instance_norm_target_layer or self.cfg.batch_norm_target_layer:
                target_layer_results = [
                    tl.transpose(1, 2) for tl in target_layer_results  # BTC -> BCT
                ]
                permuted = True
            if self.cfg.batch_norm_target_layer:
                target_layer_results = [
                    F.batch_norm(
                        tl.float(), running_mean=None, running_var=None, training=True
                    )
                    for tl in target_layer_results
                ]
            if self.cfg.instance_norm_target_layer:
                target_layer_results = [
                    F.instance_norm(tl.float()) for tl in target_layer_results
                ]
            if permuted:
                target_layer_results = [
                    tl.transpose(1, 2) for tl in target_layer_results  # BCT -> BTC
                ]
            if self.cfg.layer_norm_target_layer:
                target_layer_results = [
                    F.layer_norm(tl.float(), tl.shape[-1:])
                    for tl in target_layer_results
                ]

        y = target_layer_results[0].float()
        for tl in target_layer_results[1:]:
            y.add_(tl.float())
        y = y.div_(len(target_layer_results))

        if self.cfg.layer_norm_targets:
            y = F.layer_norm(y, y.shape[-1:])

        if self.cfg.instance_norm_targets:
            y = F.instance_norm(y.transpose(1, 2)).transpose(1, 2)

        return y

    @staticmethod
    def compute_var(y):
        y = y.view(-1, y.size(-1))
        if dist.is_initialized():
            zc = torch.tensor(y.size(0)).cuda()
            zs = y.sum(dim=0)
            zss = (y**2).sum(dim=0)

            dist.all_reduce(zc)
            dist.all_reduce(zs)
            dist.all_reduce(zss)

            var = zss / (zc - 1) - (zs**2) / (zc * (zc - 1))
            return torch.sqrt(var + 1e-6).mean()
        else:
            return torch.sqrt(y.var(dim=0) + 1e-6).mean()

    def extract_features(
        self, source, mode=None, padding_mask=None, mask=False, remove_extra_tokens=True
    ):
        res = self.forward(
            source,
            mode=mode,
            padding_mask=padding_mask,
            mask=mask,
            features_only=True,
            remove_extra_tokens=remove_extra_tokens,
        )
        return res

    def remove_pretraining_modules(self, modality=None, keep_decoder=False):
        self.ema = None
        self.cfg.clone_batch = 1
        self.recon_proj = None        

        if not keep_decoder:
            self.shared_decoder = None

        modality = modality.lower() if modality is not None else None
        for k in list(self.modality_encoders.keys()):
            if modality is not None and k.lower() != modality:
                del self.modality_encoders[k]
            else:
                self.modality_encoders[k].remove_pretraining_modules(
                    keep_decoder=keep_decoder
                )
                if not keep_decoder:
                    self.modality_encoders[k].decoder = None
