import os.path as osp
import random
from torchaudio.transforms import Resample
import json, yaml
import copy

import numpy as np
from scipy import signal
import soundfile as sf

import torch
import torchaudio
from torch.utils.data import Dataset
from slam_llm.utils.compute_utils import calculate_output_length_1d
from slam_llm.models.BEATs.BEATs import BEATs
from slam_llm.models.EAT.EAT import EAT_preprocess


def load_audio_capped(audio_path, max_audio_sec=0.0):
    """torchaudio.load, but decode only the first max_audio_sec seconds of
    over-long files.

    The flat pretrain set points WavCaps rows at the surviving pretrain/*.wav
    copies, and those include whole source recordings (up to ~12 h). Decoding
    them whole costs GBs of RAM per sample and stalls the worker; models that
    feed raw waveforms or un-truncated fbank (laion_clap / m2d / beats) also
    blow up on them. Only files whose header says they exceed the cap take the
    partial-read path; everything else goes through torchaudio.load unchanged.
    """
    if max_audio_sec and max_audio_sec > 0:
        try:
            info = sf.info(audio_path)
            cap_frames = int(max_audio_sec * info.samplerate)
            if info.frames > cap_frames:
                data, sample_rate = sf.read(
                    audio_path, frames=cap_frames, dtype="float32", always_2d=True)
                return torch.from_numpy(data.T.copy()), sample_rate
        except Exception:
            pass
    return torchaudio.load(audio_path)


class AudioDatasetJsonl(torch.utils.data.Dataset):
    
    def __init__(self,
                 dataset_config,
                 tokenizer=None,
                 split='train',
                 ):
        super().__init__()
        self.dataset_config = dataset_config
        self.tokenizer = tokenizer
        # data_parallel_size = dist.get_world_size()
        data_parallel_size = 1
        
        # self.data_list = contents
        self.IGNORE_INDEX = -100  # The default setting in CrossEntropyLoss
        self.prompt_template = "USER: {}\n ASSISTANT:"
        self.answer_template = "{}"
        self.fix_length_audio = dataset_config.fix_length_audio
        self.inference_mode = dataset_config.get("inference_mode", False)
        self.input_type = dataset_config.get("input_type", None)
        self.split = split
        self.model_name = dataset_config.get("model_name", "beats")

        self.data_list = []
        if split == "train":
            with open(dataset_config.train_data_path, encoding='utf-8') as fin:
                for line in fin:
                    data_dict = json.loads(line.strip())
                    self.data_list.append(data_dict)
        else:
            with open(dataset_config.val_data_path, encoding='utf-8') as fin:
                for line in fin:
                    data_dict = json.loads(line.strip())
                    self.data_list.append(data_dict)

        # # debug
        # with open(dataset_config.train_data_path, encoding='utf-8') as fin:
        #         for line in fin:
        #             data_dict = json.loads(line.strip())
        #             self.data_list.append(data_dict)
        # if split == "train":
        #     self.data_list = self.data_list[:80]
        # else:
        #     self.data_list = self.data_list[80:100]

    def get_source_len(self, data_dict):
        return data_dict["source_len"]

    def get_target_len(self, data_dict):
    
        return data_dict["target_len"] if "target_len" in data_dict else 0
    
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, index):
        data_dict = self.data_list[index]
        audio_path = data_dict.get("source")
        target = data_dict.get("target", None)
        task = data_dict.get("prompt", "AAC")
        key = data_dict.get("key", None)
        
        # audio_raw, sample_rate = torchaudio.load(audio_path)
        max_audio_sec = float(self.dataset_config.get("max_audio_sec", 0) or 0)
        try:
            audio_raw, sample_rate = load_audio_capped(audio_path, max_audio_sec)
            if audio_raw.shape[1] == 0:
                raise ValueError("Empty audio file")
            resampler = Resample(orig_freq=sample_rate, new_freq=16000)
            audio_raw = resampler(audio_raw)

        except (FileNotFoundError, ValueError, RuntimeError):
            audio_raw = torch.zeros(1, 16000)
        audio_raw = torch.nan_to_num(audio_raw)
        if max_audio_sec > 0:
            max_samples = int(max_audio_sec * 16000)
            if audio_raw.shape[1] > max_samples:
                audio_raw = audio_raw[:, :max_samples]
        
        # assert sample_rate == 16e3, "Sample rate should be 16kHz, but got {} in file {}".format(sample_rate,audio_path)
        if self.model_name == "beats":
            audio_mel = BEATs.preprocess(audio_raw[0], fbank_mean=self.dataset_config.fbank_mean, fbank_std=self.dataset_config.fbank_std)
        elif self.model_name == "eat":
            audio_mel = EAT_preprocess(source=audio_raw[0],norm_mean=self.dataset_config.fbank_mean,norm_std=self.dataset_config.fbank_std,
                                       target_length=self.dataset_config.target_length,fixed_length=self.dataset_config.fixed_length,random_crop=self.dataset_config.random_crop)
        elif self.model_name == "audiomae":
            args_dataset = 'audioset'
            norm_stats = {'audioset':[-4.2677393, 4.5689974], 'k400':[-4.2677393, 4.5689974], 
                    'esc50':[-6.6268077, 5.358466], 'speechcommands':[-6.845978, 5.5654526]}
            target_length = {'audioset':1024, 'k400':1024, 'esc50':512, 'speechcommands':128}
            multilabel_dataset = {'audioset': True, 'esc50': False, 'k400': False, 'speechcommands': False}
            audio_conf_val = {'num_mel_bins': 128, 
                    'target_length': target_length['audioset'], 
                    'freqm': 0,
                    'timem': 0,
                    'mixup': 0,
                    'dataset': 'audioset',
                    'mode':'val',
                    'mean':norm_stats[args_dataset][0],
                    'std':norm_stats[args_dataset][1],
                    'noise':False,
                    'multilabel':multilabel_dataset[args_dataset],
            }  
            waveform = audio_raw - audio_raw.mean()
            fbank = torchaudio.compliance.kaldi.fbank(waveform, htk_compat=True, use_energy=False,window_type='hanning', num_mel_bins=audio_conf_val['num_mel_bins'], dither=0.0, frame_shift=10)
            target_length = audio_conf_val['target_length']
            n_frames = fbank.shape[0]
            p = target_length - n_frames

            audio_mel = fbank
            # cut and pad
            if p > 0:
                m = torch.nn.ZeroPad2d((0, 0, 0, p))
                audio_mel = m(fbank)
            elif p < 0:
                audio_mel = fbank[0:target_length, :]
        elif self.model_name == "ast":
            fbank = torchaudio.compliance.kaldi.fbank(
            audio_raw, htk_compat=True, sample_frequency=16000, use_energy=False,
            window_type='hanning', num_mel_bins=128, dither=0.0,
            frame_shift=10)
            n_frames = fbank.shape[0]
            p = 1024 - n_frames
            audio_mel=fbank
            if p > 0:
                m = torch.nn.ZeroPad2d((0, 0, 0, p))
                audio_mel = m(fbank)
            elif p < 0:
                audio_mel = fbank[0:1024, :]
        elif self.model_name == "laion_clap" or self.model_name == "m2d":
            audio_mel = None  # raw waveform input (preprocessed inside the encoder)
        else:
            pass
        
        # prompt = "Describe the audio you hear. Output the audio caption directly without redundant content. Ensure that the output is not duplicated. "
        # prompt = "Describe the audio you hear. "
        prompt = self.dataset_config.prompt + ' '
        

        prompt = self.prompt_template.format(prompt)
        answer = self.answer_template.format(target)

        prompt_ids = self.tokenizer.encode(prompt)

        prompt_length = len(prompt_ids)
        if self.model_name == "beats":
            audio_length = (audio_mel.shape[0] + 1) // 2  # ad-hoc for beats for 2x downsample from mel to feats
            
        elif self.model_name == "eat":
            audio_length = audio_mel.shape[0] // 2 + 1      # ad-hoc for eat for 2x downsample from mel to feats
        elif self.model_name == "audiomae":
            audio_length = audio_mel.shape[0] // 2 + 1 
        elif self.model_name == "ast":
            audio_length = audio_mel.shape[0] // 2 + 1
        elif self.model_name == "laion_clap":
            audio_length = 1024  # 1024 frame-level tokens per 10 s
        elif self.model_name == "m2d":
            audio_length = 62  # 62 frame-level tokens per 10 s

        audio_length = audio_length // self.dataset_config.encoder_projector_ds_rate # ad-hoc for 5x fc downsample
        # audio_length = calculate_output_length_1d(audio_length, 5, 5, 0) # ad-hoc for 5x cov1d downsample
        if self.fix_length_audio > 0:
            audio_length = self.fix_length_audio
        audio_pseudo = torch.full((audio_length,), -1) # placeholder

        if self.inference_mode:
            prompt_ids = torch.tensor(prompt_ids, dtype=torch.int64)
            example_ids = torch.cat((audio_pseudo, prompt_ids))  # [audio,prompt]
            example_mask = example_ids.ge(-1)  # [True,True]

            return {
                "input_ids": example_ids,
                "attention_mask": example_mask,
                "audio": audio_raw[0] if self.input_type == "raw" else None,
                "audio_mel": audio_mel if self.input_type == "mel" else None,
                "audio_length": audio_length,
                "key": key,
                "target": target,
            }

        example = prompt + answer  # FIX(MZY): avoid putting a bos token before answer.
        example_ids = self.tokenizer.encode(example)  # [prompt,answer]
        example_ids.append(self.tokenizer.eos_token_id)  # [prompt,answer,eos]
        example_ids = torch.tensor(
            example_ids, dtype=torch.int64
        )
        example_ids = torch.cat((audio_pseudo, example_ids))  # [audio,prompt,answer,eos]

        labels_ids = copy.deepcopy(example_ids)  # [audio,prompt,answer,eos]
        labels_ids[:audio_length + prompt_length] = -1  # [-1,-1,answer,eos];
        example_mask = example_ids.ge(-1)  # FIX(GZF): [True,True,True,True]

        label_mask = labels_ids.ge(0)  # [False,False,True,True]
        example_ids[~example_mask] = 0  # [audio,prompt,answer,eos]
        labels_ids[~label_mask] = self.IGNORE_INDEX  # [-100,-100,answer,eos]

        return {
            "input_ids": example_ids,
            "labels": labels_ids,
            "attention_mask": example_mask,
            'audio': audio_raw[0] if self.input_type == "raw" else None,
            'audio_mel': audio_mel,
            'audio_length': audio_length,
            "target": target,
        }

    def pad(self, sequence, max_length, padding_idx=0):
        if isinstance(sequence, (int, list, tuple)):
            if len(sequence) < max_length:
                sequence = sequence + [padding_idx] * (max_length - len(sequence))
            else:
                sequence = sequence[:max_length]
        elif isinstance(sequence, torch.Tensor):
            if len(sequence) < max_length:
                sequence = torch.cat(
                    (sequence, torch.full(([max_length - len(sequence)] + list(sequence.size())[1:]), padding_idx)))
            else:
                sequence = sequence[:max_length]
        else:
            raise Exception("Type mismatch during padding!")
        return sequence

    def collator(self, samples):
        assert samples is not None
        input_ids_max_length = max([s['input_ids'].shape[0] for s in samples])
        input_ids = torch.stack([self.pad(s['input_ids'], input_ids_max_length, self.tokenizer.pad_token_id)
                                 for s in samples])
        attention_mask = torch.stack([self.pad(s['attention_mask'], input_ids_max_length, False)
                                      for s in samples])
    
        if self.input_type == "raw":
            audio_max_length = max([s['audio'].shape[0] for s in samples])
            audio = torch.stack([self.pad(s['audio'], audio_max_length, 0)
                                      for s in samples])
            audio_mel = None
            audio_mel_mask = None
        else:
            audio = None
            audio_mel_max_length = max([s['audio_mel'].shape[0] for s in samples])
            audio_mel = torch.stack([self.pad(s['audio_mel'], audio_mel_max_length, 0)
                                      for s in samples])
            audio_mel_mask = torch.zeros(len(samples), audio_mel_max_length)
            for line, sample in enumerate(samples):
                audio_mel_mask[line, :sample['audio_mel'].shape[0]] = 1
        modality_mask = torch.zeros_like(attention_mask)
        for line, sample in enumerate(samples):
            modality_mask[line, :sample['audio_length']] = 1
    
        targets = [s['target'] for s in samples]
        if self.inference_mode:
            keys = [s['key'] for s in samples]

            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "audio": audio if self.input_type == "raw" else None,
                "audio_mel": audio_mel if self.input_type == "mel" else None,
                "modality_mask": modality_mask,
                "keys": keys,
                "targets": targets
            }

        labels = torch.stack([self.pad(s['labels'], input_ids_max_length, self.IGNORE_INDEX)
                              for s in samples])
        return {
            'input_ids': input_ids,
            'labels': labels,
            'attention_mask': attention_mask,
            'audio': audio,
            'audio_mel': audio_mel,
            'audio_mel_mask': audio_mel_mask,
            'modality_mask': modality_mask
        }



def get_audio_dataset(dataset_config, tokenizer, split):
    dataset = AudioDatasetJsonl(dataset_config, tokenizer, split)

    return dataset