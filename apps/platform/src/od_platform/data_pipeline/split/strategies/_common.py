#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @FileName  :_common.py
# @Time      :2026/7/1 14:10:00
# @Author    :雨霓同学
# @Project   :ODPlatform
# @Function  :划分系统内部通用的数学与逻辑工具

from __future__ import annotations
import random
from typing import List, Sequence, Tuple, TypeVar

from od_platform.common.constants import RATE_EPSILON

T = TypeVar("T")

def validate_rates(train_rate: float | int, val_rate: float | int) -> float | int:
    """校验比例合法，并返回推算出的test_rate"""
    test_rate = 1.0 - train_rate - val_rate
    # 使用 RATE_EPSILON 处理浮点数精度问题，防止 0.8+0.1+0.1 变成 0.9999999999999999
    if not (0 <= train_rate <= 1 and 0 <= val_rate <= 1 and -RATE_EPSILON <= test_rate <= 1):
        raise ValueError(f"比例越界: train={train_rate}, val={val_rate}, test={test_rate}")
    return max(0.0, test_rate)

def three_way_counts(n: int, train_rate: float | int, val_rate: float | int) -> Tuple[int, int, int]:
    """根据总数 n 和比例，计算出 train, val, test 对应的整数数量"""
    n_train = int(round(n * train_rate))
    n_val = int(round(n * val_rate))
    
    # 边界保护，防止四舍五入后超过总数
    n_train = max(0, min(n_train, n))
    n_val = max(0, min(n_val, n - n_train))
    
    return n_train, n_val, n - n_train - n_val

def seeded_shuffled(seq: Sequence[T], rng: random.Random) -> List[T]:
    """使用指定的随机数生成器(rng)打乱序列，保证可复现性"""
    out = list(seq)
    rng.shuffle(out)
    return out