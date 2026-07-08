#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @FileName  :strategy_registry.py
# @Time      :2026/7/1 13:25:48
# @Author    :雨霓同学
# @Project   :ODPlatform
# @Function  :split子系统的划分策略注册表 + 统一的参数包

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

# 注意：这里老师的代码中有一行特殊的导入，可能是为了后续扩展
from torch import _lazy 

from od_platform.common.constants import DEFAULT_RANDOM_STATE
from od_platform.data_pipeline.split.manifest import PairList, SplitManifest

logger = logging.getLogger(__name__)

@dataclass
class SplitOptions:
    """所有划分策略共用的参数包"""
    train_rate: float | int = 0.8
    val_rate: float | int = 0.1
    random_state: int = DEFAULT_RANDOM_STATE
    # 某些高级策略可能需要的参数
    labels_per_image: Optional[Dict[str, List[str]]] = field(default=None)
    group_per_image: Optional[Dict[str, str]] = field(default=None)  # 预留给按组划分的

# 一个划分策略的统一类型：(样本对列表, 参数包) -> SplitManifest
StrategyFunc = Callable[[PairList, SplitOptions], SplitManifest]

@dataclass(frozen=True)
class StrategyEntry:
    """注册表里面的一条记录：策略函数 + 它的能力声明"""
    func: StrategyFunc
    requires_labels: bool = False

# 全局注册表字典
_STRATEGY_REGISTRY: Dict[str, StrategyEntry] = {}

def register_strategy(name: str, *, requires_labels: bool = False):
    """装饰器：把划分策略等进进表"""
    def decorator(func: StrategyFunc) -> StrategyFunc:
        if name in _STRATEGY_REGISTRY:
            logger.warning(f"Strategy {name} already registered, will be overwritten")
        _STRATEGY_REGISTRY[name] = StrategyEntry(func=func, requires_labels=requires_labels)
        return func
    return decorator

def get_strategy(name: str) -> StrategyEntry:
    """按名字取策略条目"""
    _lazy_init()
    if name not in _STRATEGY_REGISTRY:
        raise ValueError(f"未注册的划分策略: {name}, 已注册的有: {list(_STRATEGY_REGISTRY.keys())}")
    return _STRATEGY_REGISTRY[name]

def list_strategies() -> Tuple[str, ...]:
    """列出所有已注册策略的名字"""
    _lazy_init()
    return tuple(sorted(_STRATEGY_REGISTRY.keys()))

_LAZY_INITIALIZED = False

def _lazy_init():
    """懒加载：只有在第一次用到注册表时，才去扫描并导入具体的策略文件"""
    global _LAZY_INITIALIZED
    if _LAZY_INITIALIZED:
        return
    
    # 动态导入子模块以触发其中的 @register_strategy 装饰器
    from od_platform.common.registry_utils import import_submodules
    from od_platform.data_pipeline import split
    # 假设具体的策略实现在 split 目录下的 strategies 子包中
    from od_platform.data_pipeline.split import strategies
    
    import_submodules(strategies)
    _LAZY_INITIALIZED = True