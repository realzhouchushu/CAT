# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

from tqdm import tqdm
from itertools import chain
import signal

from torch.utils.data import Dataset

import random
import logging

# 初始化 logger（只需执行一次，可放在文件开头）
logger = logging.getLogger(__name__)
if not logger.hasHandlers():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        filemode='w'
    )

def handler(signum, frame):
    raise TimeoutError("Audio loading timed out")

class ConcatDataset(Dataset):
    def __init__(self, dataset, chunk_size=4096):
        self.dataset = dataset
        self.chunk_size = chunk_size

        self.samples = []

        buffer = {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
            }

        for sample in tqdm(self.dataset, desc="Preprocessing dataset", dynamic_ncols=True):
            buffer = {k: v + sample[k] for k,v in buffer.items()}

            while len(next(iter(buffer.values()))) > self.chunk_size:
                self.samples.append({k: v[:self.chunk_size] for k,v in buffer.items()})
                buffer = {k: v[self.chunk_size:] for k,v in buffer.items()}

    def __getitem__(self, idx):
        max_retries = 5  # 最多尝试几次，避免死循环
        for attempt in range(max_retries):
            try:
                signal.signal(signal.SIGALRM, handler)  # 注册超时处理
                signal.alarm(10)  # 设置10秒超时
                sample = self.samples[idx]
                # ✅ 可在这里加额外的加载逻辑，比如读取文件、特征等
                signal.alarm(0)  # 成功加载，关闭alarm
                return sample
            except Exception as e:
                logger.warning(f"[Dataset Error] idx={idx}, attempt={attempt+1}/{max_retries}, error={e}")
                # 随机换一个样本继续尝试
                idx = random.randint(0, len(self.samples) - 1)

        # 全部失败时
        logger.error(f"[Dataset Fatal] Failed to load sample after {max_retries} retries.")
        # 你可以选择抛出异常，或者返回一个默认空样本
        raise RuntimeError("Failed to fetch valid sample after retries.")

    def __len__(self):
        return len(self.samples)
