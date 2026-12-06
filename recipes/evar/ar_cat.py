"""Wrapper code for:

CAT (Convolution-Audio-Transformer) - Fairseq framework

## Reference
- CAT: Convolution-Audio-Transformer
- Fairseq checkpoint loading via import_user_module
"""

from evar.ar_base import BaseAudioRepr
import torch
import torchaudio
import logging
import os
import sys
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class UserDirModule:
    user_dir: str


class ModelCache:
    """Cache fairseq model to avoid reloading on each instance."""
    _model = None
    _model_dir = None
    _checkpoint = None


def load_cat_model(model_dir, checkpoint_path):
    """Load CAT model from fairseq checkpoint.

    Args:
        model_dir: Directory containing models/tasks data (e.g. .../CAT/examples/cat)
        checkpoint_path: Path to .pt checkpoint file
    Returns:
        model: loaded model on cuda, in eval mode
    """
    if ModelCache._model is not None and model_dir == ModelCache._model_dir and checkpoint_path == ModelCache._checkpoint:
        return ModelCache._model

    import fairseq

    # Add CAT parent to sys.path so examples.* imports work
    cat_parent = os.path.dirname(model_dir)
    if cat_parent not in sys.path:
        sys.path.insert(0, cat_parent)

    fairseq.utils.import_user_module(UserDirModule(model_dir))

    models, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task([checkpoint_path])
    model = models[0]
    # run_eval() moves the module to the right device afterwards; keep this
    # device-agnostic so the wrapper can also be exercised on CPU.
    model.eval().to('cuda' if torch.cuda.is_available() else 'cpu')

    ModelCache._model = model
    ModelCache._model_dir = model_dir
    ModelCache._checkpoint = checkpoint_path

    logger.info(f'Loaded CAT model from {checkpoint_path}')
    return model


class AR_CAT(BaseAudioRepr):
    def __init__(self, cfg):
        super().__init__(cfg=cfg)

        model_dir = cfg.model_dir
        checkpoint = cfg.weight_file

        self.model = load_cat_model(model_dir, checkpoint)
        self.feature_d = getattr(cfg, 'feature_d', 768)

        self.target_length = 1024
        self.norm_mean = -4.268
        self.norm_std = 4.569

    def encode_frames(self, batch_audio):
        def get_one(waveform):
            waveform = waveform - waveform.mean()
            fbank = torchaudio.compliance.kaldi.fbank(waveform, htk_compat=True,
                sample_frequency=16000, use_energy=False,
                window_type='hanning', num_mel_bins=128,
                dither=0.0, frame_shift=10)
            return fbank

        device = batch_audio.device
        if len(batch_audio.shape) == 1:
            batch_audio = batch_audio.unsqueeze(0)
        mel = torch.stack([get_one(w.unsqueeze(0)) for w in batch_audio]).to(device)

        # Pad or truncate
        n_frames = mel.shape[1]
        if n_frames < self.target_length:
            mel = torch.nn.ZeroPad2d((0, 0, 0, self.target_length - n_frames))(mel)
        else:
            mel = mel[:, :self.target_length, :]

        # Normalize
        x = (mel - self.norm_mean) / (self.norm_std * 2)
        # SpecAugment / RandomResizeCrop during fine-tuning (no-op in eval).
        x = self.augment_if_training(x)

        features = []
        while x.shape[1] > 0:
            chunk = x[:, :self.target_length, :]
            if chunk.shape[1] < self.target_length:
                chunk = torch.nn.ZeroPad2d((0, 0, 0, self.target_length - chunk.shape[1]))(chunk)
            chunk = chunk.unsqueeze(1)  # (B, 1, T, F)

            # No explicit no_grad here. Linear probing already runs inside
            # torch.no_grad() (lineareval.to_embeddings / finetune.evaluate),
            # but full fine-tuning (finetune.py) must backprop into the encoder.
            result = self.model.extract_features(
                chunk,
                mode='IMAGE',
                mask=False,
                remove_extra_tokens=False,
            )
            feat = result['x']  # (B, T_cls+1, D), remove CLS token
            feat = feat[:, 1:, :]  # (B, T, D) remove CLS
            features.append(feat)
            x = x[:, self.target_length:, :]
        features = torch.cat(features, dim=1)  # (B, T', D)

        return features.transpose(1, 2)  # [B, T', D] -> [B, D, T']

    def forward(self, batch_audio):
        x = self.encode_frames(batch_audio)
        return x.mean(dim=-1)  # [B, D, T] -> [B, D]

    def extract_all_layer_features(self, batch_audio):
        """Extract features from all transformer layers in a single forward pass.

        Returns:
            dict: {layer_idx: (B, D)} for each of the 11 transformer layers.
        """
        def get_one(waveform):
            waveform = waveform - waveform.mean()
            fbank = torchaudio.compliance.kaldi.fbank(waveform, htk_compat=True,
                sample_frequency=16000, use_energy=False,
                window_type='hanning', num_mel_bins=128,
                dither=0.0, frame_shift=10)
            return fbank

        device = batch_audio.device
        if len(batch_audio.shape) == 1:
            batch_audio = batch_audio.unsqueeze(0)
        mel = torch.stack([get_one(w.unsqueeze(0)) for w in batch_audio]).to(device)

        n_frames = mel.shape[1]
        if n_frames < self.target_length:
            mel = torch.nn.ZeroPad2d((0, 0, 0, self.target_length - n_frames))(mel)
        else:
            mel = mel[:, :self.target_length, :]

        x = (mel - self.norm_mean) / (self.norm_std * 2)
        chunk = x.unsqueeze(1)  # (B, 1, T, F)

        with torch.no_grad():
            result = self.model.extract_features(
                chunk, mode='IMAGE', mask=False, remove_extra_tokens=False,
            )

        layer_results = result.get('layer_results', [])
        output = {}
        for i, feat in enumerate(layer_results):
            feat = feat[:, 1:, :]  # remove CLS: (B, 512, D)
            pooled = feat.mean(dim=1)  # (B, D)
            output[i] = pooled.detach().cpu()

        return output

    def normalize_spectrogram(self, spectrograms):
        mu, sigma = self.norm_mean, self.norm_std
        spectrograms = (spectrograms - mu) / (sigma * 2)
        return spectrograms
