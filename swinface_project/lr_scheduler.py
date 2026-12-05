"""学习率调度器（纯 PyTorch 实现，无 timm 依赖）

保留原 SwinFace 的 build_scheduler 接口，仅实现当前配置使用的
线性 Warmup + 余弦退火策略，便于在 Windows 单卡环境直接运行。
"""

import logging
import math


class CosineWarmupScheduler:
    """线性 Warmup + 余弦退火调度器

    参数:
        optimizer: 优化器，构造时记录每个参数组的初始学习率作为基准
        warmup_lr: Warmup 起点的学习率（以最大基准学习率为参照）
        min_lr: 退火终点的学习率（以最大基准学习率为参照）
        num_steps: 总训练步数
        warmup_steps: Warmup 步数
    """

    def __init__(self, optimizer, warmup_lr, min_lr, num_steps, warmup_steps):
        self.optimizer = optimizer
        self.base_lrs = [group.get("lr", 0.0) for group in optimizer.param_groups]
        max_base_lr = max(self.base_lrs) if self.base_lrs else 1.0
        self.warmup_steps = max(0, int(warmup_steps))
        self.num_steps = max(1, int(num_steps))
        # 转换为相对基准学习率的比例，保证不同参数组按各自基准缩放
        self.warmup_ratio = warmup_lr / max_base_lr if max_base_lr > 0 else 0.0
        self.min_ratio = min_lr / max_base_lr if max_base_lr > 0 else 0.0
        self.last_step = -1
        # 构造时立即把优化器置为 warmup 起点，避免第一步使用完整 base lr
        self.step_update(0)

    def _scale(self, step: int) -> float:
        """计算第 step 步相对基准学习率的缩放系数"""
        if self.warmup_steps > 0 and step < self.warmup_steps:
            progress = step / self.warmup_steps
            return self.warmup_ratio + (1.0 - self.warmup_ratio) * progress
        if self.num_steps <= self.warmup_steps:
            return 1.0
        decay_span = self.num_steps - self.warmup_steps
        progress = min(max(step - self.warmup_steps, 0), decay_span) / decay_span
        return self.min_ratio + (1.0 - self.min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    def get_update_values(self, step: int):
        """返回第 step 步所有参数组的学习率列表"""
        scale = self._scale(step)
        return [base_lr * scale for base_lr in self.base_lrs]

    def step_update(self, step: int) -> None:
        """把第 step 步的学习率写入优化器"""
        for group, lr in zip(self.optimizer.param_groups, self.get_update_values(step)):
            group["lr"] = lr
        self.last_step = step

    def state_dict(self) -> dict:
        """导出调度器状态，便于断点续训"""
        return {
            "base_lrs": list(self.base_lrs),
            "warmup_steps": self.warmup_steps,
            "num_steps": self.num_steps,
            "warmup_ratio": self.warmup_ratio,
            "min_ratio": self.min_ratio,
            "last_step": self.last_step,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """恢复调度器状态；旧格式（如 timm）状态无法识别时沿用当前配置"""
        required = {"base_lrs", "warmup_steps", "num_steps",
                    "warmup_ratio", "min_ratio"}
        if not required.issubset(state_dict):
            logging.warning("调度器状态格式不兼容（可能来自旧版 timm），沿用当前配置")
            return
        self.base_lrs = list(state_dict["base_lrs"])
        self.warmup_steps = state_dict["warmup_steps"]
        self.num_steps = state_dict["num_steps"]
        self.warmup_ratio = state_dict["warmup_ratio"]
        self.min_ratio = state_dict["min_ratio"]
        self.last_step = state_dict.get("last_step", -1)


def build_scheduler(optimizer, lr_name, warmup_lr, min_lr, num_steps, warmup_steps,
                    decay_steps=100, decay_rate=0.1):
    """构建学习率调度器（当前仅支持 cosine）"""
    if lr_name != "cosine":
        raise ValueError(f"当前仅支持 cosine 调度器，收到: {lr_name}")
    return CosineWarmupScheduler(optimizer, warmup_lr, min_lr, num_steps, warmup_steps)
