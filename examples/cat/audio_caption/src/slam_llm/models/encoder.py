import os
import types
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

from timm.models.layers import to_2tuple

# audio mae patch embed
class PatchEmbed_new(nn.Module):
    """ Flexible Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, stride=10):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        stride = to_2tuple(stride)
        
        self.img_size = img_size
        self.patch_size = patch_size
        

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride) # with overlapped patches
        #self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

        #self.patch_hw = (img_size[1] // patch_size[1], img_size[0] // patch_size[0])
        #self.num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        _, _, h, w = self.get_output_shape(img_size) # n, emb_dim, h, w
        self.patch_hw = (h, w)
        self.num_patches = h*w

    def get_output_shape(self, img_size):
        # todo: don't be lazy..
        return self.proj(torch.randn(1,1,img_size[0],img_size[1])).shape 

    def forward(self, x):
        B, C, H, W = x.shape
        # FIXME look at relaxing size constraints
        #assert H == self.img_size[0] and W == self.img_size[1], \
        #    f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x

class ASTEncoder:
    @classmethod
    def load(cls, model_config):
        from .ast.src.models import ASTModel
        ast_mdl = ASTModel(label_dim=527, fstride=10, tstride=10, input_fdim=128,
                                  input_tdim=1024, imagenet_pretrain=False,
                                  audioset_pretrain=False, model_size='base384')
        checkpoint = torch.load(model_config.encoder_path, map_location='cuda')
        ast_mdl = torch.nn.DataParallel(ast_mdl, device_ids=[0])
        ast_mdl.load_state_dict(checkpoint)
        ast_mdl = ast_mdl.module
        return ast_mdl

class AudioMAEEncoder:
    @classmethod
    def load(cls, model_config):
        from .AudioMAE import models_vit
        args_model = 'vit_base_patch16'
        args_use_custom_patch = False
        model = models_vit.__dict__[args_model](
            num_classes=527,
            drop_path_rate=0.1,
            global_pool=True,
            mask_2d=True,
            use_custom_patch=args_use_custom_patch,
            ## remove video part for A-MAE
            #load_video=args.load_video,
            # n_frm=args.n_frm,
            #split_pos=args.split_pos,
            #av_fusion=args.av_fusion,
        )
        img_size = (1024, 128)
        in_chans = 1
        emb_dim = 768
        if args_model == "vit_small_patch16":
            emb_dim = 384
        if args_use_custom_patch:
            model.patch_embed = PatchEmbed_new(img_size=img_size, patch_size=16, in_chans=1, embed_dim=emb_dim, stride=10)
            model.pos_embed = nn.Parameter(torch.zeros(1, 1212 + 1, emb_dim), requires_grad=False)  # fixed sin-cos embedding
        else:
            model.patch_embed = PatchEmbed_new(img_size=img_size, patch_size=(16,16), in_chans=1, embed_dim=emb_dim, stride=16) # no overlap. stride=img_size=16
            num_patches = model.patch_embed.num_patches
            #num_patches = 512 # assume audioset, 1024//16=64, 128//16=8, 512=64x8
            model.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, emb_dim), requires_grad=False)  # fixed sin-cos embedding
        
        checkpoint = torch.load(model_config.encoder_path, weights_only=False)
        checkpoint_model = checkpoint['model']
        state_dict = model.state_dict()

        for k in ['head.weight', 'head.bias']:
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]
        
        model.load_state_dict(checkpoint_model, strict=False)

        # from .BEATs.BEATs import BEATs, BEATsConfig
        # checkpoint = torch.load(model_config.encoder_path)
        # cfg = BEATsConfig(checkpoint['cfg'])
        # BEATs_model = BEATs(cfg)
        # BEATs_model.load_state_dict(checkpoint['model'])

        return model

class WhisperWrappedEncoder:
    
    @classmethod
    def load(cls, model_config):
        
        def extract_variable_length_features(self, x: torch.Tensor):
            """
            x : torch.Tensor, shape = (batch_size, n_mels, n_ctx)
                the mel spectrogram of the audio
            """
            x = F.gelu(self.conv1(x))
            x = F.gelu(self.conv2(x))
            x = x.permute(0, 2, 1)

            # assert x.shape[1:] == self.positional_embedding.shape, "incorrect audio shape"
            # x = (x + self.positional_embedding).to(x.dtype)
            x = (x + self.positional_embedding[: x.shape[1]]).to(x.dtype)

            for block in self.blocks:
                x = block(x)

            x = self.ln_post(x)
            return x

        if model_config.whisper_decode:
            import whisper
            whisper_model = whisper.load_model(name=model_config.encoder_path, device='cpu')
            whisper_model.encoder.extract_variable_length_features = types.MethodType(extract_variable_length_features, whisper_model.encoder)
            return whisper_model

        if model_config.encoder_path_hf is not None:
            from transformers import WhisperModel
            encoder = WhisperModel.from_pretrained(model_config.encoder_path_hf,torch_dtype=torch.bfloat16).encoder
        else:
            import whisper
            encoder = whisper.load_model(name=model_config.encoder_path, device='cpu').encoder
            encoder.extract_variable_length_features = types.MethodType(extract_variable_length_features, encoder)
        return encoder


class BEATsEncoder:

    @classmethod
    def load(cls, model_config):
        from .BEATs.BEATs import BEATs, BEATsConfig
        checkpoint = torch.load(model_config.encoder_path)
        cfg = BEATsConfig(checkpoint['cfg'])
        BEATs_model = BEATs(cfg)
        BEATs_model.load_state_dict(checkpoint['model'])

        return BEATs_model


@dataclass
class UserDirModule:
    user_dir: str
    
class EATEncoder(nn.Module):
    """nn.Module wrapper around the fairseq checkpoint model.

    Call sites (slam_model*.py) use ``encoder.model.extract_features(...)``,
    so the raw fairseq model must live under ``self.model``; submodule
    registration also keeps ``freeze_encoder`` / ``.eval()`` working.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    @classmethod
    def load(cls, model_config):
        import fairseq
        model_path = UserDirModule(model_config.encoder_fairseq_dir)
        fairseq.utils.import_user_module(model_path)
        models, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task([model_config.encoder_path])
        model = models[0]
        # Audio classification checkpoints wrap the pretrained feature encoder.
        model = getattr(model, "model", model)
        # The EMA teacher is a fairseq-pretraining artefact. Keeping it makes
        # nn.Module.load_state_dict(strict=False) crash inside the model's own
        # _load_from_state_dict, which asserts an "encoder.model._ema" key that
        # AAC checkpoints (LoRA + projector only) do not contain. The teacher
        # path (features_only=False) is never used here, so drop it.
        if getattr(model, "ema", None) is not None:
            model.ema = None
        return cls(model)

    def extract_features(self, source, padding_mask):
        return self.model.extract_features(source, padding_mask = padding_mask, mask=False, remove_extra_tokens = False)['x']

class CLAPEncoder: 

    @classmethod
    def load(cls, model_config): 
        from .CLAP.ase_model import ASE
        import ruamel.yaml as yaml
        with open(model_config.clap_config, 'r') as f: 
            clap_config = yaml.safe_load(f)
        clap_config['pd_text_support'] = model_config.get("pd_text_support", None)
        model = ASE(clap_config)
        checkpoint = torch.load(model_config.encoder_path)['model']
        model.load_state_dict(checkpoint)
        return model
    
class SpatialASTEncoder:
    @classmethod
    def load(cls, model_config):
        from functools import partial
        from .SpatialAST import SpatialAST 
        binaural_encoder = SpatialAST.BinauralEncoder(
            num_classes=355, drop_path_rate=0.1, num_cls_tokens=3,
            patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, 
            qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6)
        )

        checkpoint = torch.load(model_config.encoder_ckpt, map_location='cpu')
        binaural_encoder.load_state_dict(checkpoint['model'], strict=False) 
        return binaural_encoder

class WavLMEncoder(nn.Module):
    def __init__(self, config, model):
        super().__init__()
        self.config = config
        self.model = model

    @classmethod
    def load(cls, model_config):
        from .wavlm.WavLM import WavLM, WavLMConfig
        checkpoint = torch.load(model_config.encoder_path)
        cfg = WavLMConfig(checkpoint['cfg'])
        WavLM_model = WavLM(cfg)
        WavLM_model.load_state_dict(checkpoint['model'])
        assert model_config.normalize == cfg.normalize, "normalize flag in config and model checkpoint do not match"
 
        return cls(cfg, WavLM_model)

    def extract_features(self, source, padding_mask):
        return self.model.extract_features(source, padding_mask)[0]

class AVHubertEncoder:

    @classmethod
    def load(cls, model_config):
        import fairseq
        from .avhubert import hubert_pretraining, hubert, hubert_asr
        models, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task([model_config.encoder_path])
        model = models[0]
        return model

class HubertEncoder:

    @classmethod
    def load(cls, model_config):
        import fairseq
        models, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task([model_config.encoder_path])
        model = models[0]
        if model_config.encoder_type == "pretrain":
            pass
        elif model_config.encoder_type == "finetune":
            model.w2v_encoder.proj = None
            model.w2v_encoder.apply_mask = False
        else:
            assert model_config.encoder_type in ["pretrain", "finetune"], "input_type must be one of [pretrain, finetune]" 
        return model


class HfTextEncoder:

    @classmethod
    def load(cls, model_config):
        from transformers import AutoModel
        model = AutoModel.from_pretrained(model_config.encoder_path)
        return model

class MusicFMEncoder(nn.Module):
    def __init__(self, config, model):
        super().__init__()
        self.config = config
        self.model = model

    @classmethod
    def load(cls, model_config):
        from .musicfm.model.musicfm_25hz import MusicFM25Hz
        model = MusicFM25Hz(
            stat_path = model_config.encoder_stat_path,
            model_path = model_config.encoder_path,
            w2v2_config_path = model_config.get('encoder_config_path', "facebook/wav2vec2-conformer-rope-large-960h-ft")
        )
        return cls(model_config, model)

    def extract_features(self, source, padding_mask=None):
        _, hidden_states = self.model.get_predictions(source)
        out = hidden_states[self.config.encoder_layer_idx]
        return out

class Emotion2vecEncoder:

    @classmethod
    def load(cls, model_config):
        import fairseq
        model_path = UserDirModule(model_config.encoder_fairseq_dir)
        fairseq.utils.import_user_module(model_path)
        model, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task([model_config.encoder_path])
        model = model[0]

        return model

class LaionClapEncoder(nn.Module):
    """LAION CLAP audio encoder (HTSAT-base, non-fusion), frame-level features.

    Wraps laion_clap.CLAP_Module and returns the fine_grained_embedding
    [B, 1024, 1024] of the audio branch. Input is raw 16 kHz waveform of
    variable length; it is resampled to 48 kHz and repeat-padded/truncated to
    480000 samples (10 s), matching laion_clap's own preprocessing.
    """

    @classmethod
    def load(cls, model_config):
        import sys
        clap_dir = os.environ.get('AAC_LAION_CLAP_SRC')
        if clap_dir and clap_dir not in sys.path:
            sys.path.insert(0, clap_dir)
        import laion_clap
        model = laion_clap.CLAP_Module(enable_fusion=False, amodel='HTSAT-base', device='cpu')
        model.load_ckpt(model_config.encoder_path, verbose=False)
        return cls(model)

    def __init__(self, model):
        super().__init__()
        self.model = model

    def extract_features(self, audio, padding_mask=None):
        import torchaudio
        # The whole preprocessing must run under autocast(enabled=False): under
        # the training loop's fp16 autocast, resample() would return a HalfTensor
        # while the CLAP weights are float32.
        with torch.cuda.amp.autocast(enabled=False):
            # audio: [B, T] raw waveform at 16 kHz
            audio = audio.float()
            audio = torchaudio.functional.resample(audio, 16000, 48000)
            T = audio.shape[1]
            if T < 480000:
                audio = F.pad(audio, (0, 480000 - T))
            elif T > 480000:
                audio = audio[:, :480000]
            device = next(self.model.model.parameters()).device
            audio = audio.to(device)
            outs = self.model.model.audio_branch({'waveform': audio}, device=device)
        return outs['fine_grained_embedding']  # [B, 1024, 1024]

class M2DEncoder(nn.Module):
    """M2D-CLAP 2025 (nttcslab) audio encoder, frame-level features.

    Wraps examples.portable_m2d.PortableM2D. Input is raw 16 kHz waveform of
    variable length; it is padded/truncated to 160000 samples (10 s).
    Output [B, 62, 3840].
    """

    @classmethod
    def load(cls, model_config):
        import sys
        m2d_dir = os.environ.get("AAC_M2D_DIR")
        if not m2d_dir:
            raise ValueError("Set AAC_M2D_DIR to the M2D source checkout")
        for directory in (m2d_dir, os.path.join(m2d_dir, "examples")):
            if directory not in sys.path:
                sys.path.insert(0, directory)
        import portable_m2d
        model = portable_m2d.PortableM2D(model_config.encoder_path)
        return cls(model)

    def __init__(self, model):
        super().__init__()
        self.model = model

    def extract_features(self, audio, padding_mask=None):
        # audio: [B, T] raw waveform at 16 kHz
        with torch.cuda.amp.autocast(enabled=False):
            audio = audio.float()
            T = audio.shape[1]
            if T < 160000:
                audio = F.pad(audio, (0, 160000 - T))
            elif T > 160000:
                audio = audio[:, :160000]
            device = next(self.model.parameters()).device
            audio = audio.to(device)
            outs = self.model(audio)
        return outs  # [B, 62, 3840]
