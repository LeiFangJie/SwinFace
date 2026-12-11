"""边缘端第一阶段：MS1M 纯识别预训练（全量图片、主干全放开）

与第二阶段四任务混合训练完全解耦：
    - 只训练识别支路：backbone + recognition_head + margin 分类头；
    - 模型以 "Recognition" 输出前向，neck 与三个辅助头不参与计算；
    - 在 MS1M 全量图片上训练 config.pretrain_passes 遍；
    - 产出 best_rec.pt，可直接被 edge/train.py 的 --init-weight 加载。

启动:
    python edge/pretrain_rec.py configs/edge_mobilenetv2_rec_pretrain.py
"""

import os
import sys

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

import argparse
import logging
import time

import torch

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from dataset import build_ms1m_index
from edge.classifier import MarginSoftmaxHead
from edge.dataloaders import get_edge_train_dataloader
from edge.evaluate import evaluate_recognition_pairs
from eval.verification import load_pair_arrays
from losses import CombinedMarginLoss
from lr_scheduler import build_scheduler
from model import build_model
from utils.utils_config import get_config
from utils.utils_distributed_sampler import setup_seed
from utils.utils_logging import init_logging


def build_recognition_optimizer(model, head, cfg):
    """构建只覆盖识别支路的 AdamW 优化器

    参数:
        model: EdgeMultiTaskFaceNet，仅取 backbone 与 recognition_head
        head: MarginSoftmaxHead（margin 分类头）
        cfg: 配置，使用 lr / backbone_lr_scale / weight_decay

    返回:
        torch.optim.AdamW
    """
    base_lr = cfg.lr
    return torch.optim.AdamW(
        params=[
            {
                "params": model.backbone.parameters(),
                "lr": base_lr * cfg.backbone_lr_scale,
            },
            {"params": model.recognition_head.parameters(), "lr": base_lr},
            {"params": head.parameters(), "lr": base_lr},
        ],
        lr=base_lr,
        weight_decay=cfg.weight_decay,
    )


def save_checkpoint(path, model, head, optimizer, scheduler, step, best_score):
    """保存与第二阶段兼容的 checkpoint

    字段与 edge/train.py 保持一致，其中 state_dict_model 是完整模型 state_dict。
    neck/辅助头在第一阶段未训练，保存的是初始值，第二阶段会重新训练。
    """
    torch.save(
        {
            "global_step": step,
            "state_dict_model": model.state_dict(),
            "state_dict_softmax_fc": head.state_dict(),
            "state_optimizer": optimizer.state_dict(),
            "state_lr_scheduler": scheduler.state_dict(),
            "best_score": best_score,
        },
        path,
    )


def load_checkpoint(path, model, head, optimizer, scheduler):
    """加载 checkpoint，返回 (global_step, best_score)"""
    checkpoint = torch.load(path, map_location="cpu")
    required = (
        "state_dict_model",
        "state_dict_softmax_fc",
        "state_optimizer",
        "state_lr_scheduler",
    )
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise KeyError(f"checkpoint 格式不兼容（缺少 {missing}）: {path}")
    model.load_state_dict(checkpoint["state_dict_model"])
    head.load_state_dict(checkpoint["state_dict_softmax_fc"])
    optimizer.load_state_dict(checkpoint["state_optimizer"])
    scheduler.load_state_dict(checkpoint["state_lr_scheduler"])
    return int(checkpoint.get("global_step", 0)), float(checkpoint.get("best_score", -1.0))


def find_latest_checkpoint(output_dir):
    """查找输出目录下步数最大的 checkpoint_step_*.pt"""
    candidates = []
    for name in os.listdir(output_dir):
        if name.startswith("checkpoint_step_") and name.endswith(".pt"):
            try:
                step = int(name[len("checkpoint_step_") : -len(".pt")])
            except ValueError:
                continue
            candidates.append((step, os.path.join(output_dir, name)))
    if not candidates:
        return None
    return max(candidates)[1]


def build_val_data(cfg):
    """预加载 MS1M 验证对图片

    身份划分参数与第二阶段保持一致（seed / val_num_ids / test_num_ids），
    确保验证对与 83,742 类分类头完全对齐。
    """
    ms1m_index = build_ms1m_index(
        cfg.rec,
        seed=cfg.seed,
        cache_path=os.path.join(cfg.cache_dir, "ms1m_cache.pkl"),
        val_num_ids=cfg.val_num_ids,
        num_val_pairs=cfg.num_val_pairs,
        test_num_ids=getattr(cfg, "test_num_ids", 1000),
        test_num_pairs=getattr(cfg, "test_num_pairs", 6000),
    )
    pairs = [
        (os.path.join(cfg.rec, path_a), os.path.join(cfg.rec, path_b), same)
        for path_a, path_b, same in ms1m_index["pairs"]
    ]
    return load_pair_arrays(
        pairs,
        image_size=cfg.img_size,
        input_grayscale=getattr(cfg, "input_grayscale", False),
    )


def _cycle(data_loader):
    """无限循环迭代 DataLoader"""
    while True:
        for batch in data_loader:
            yield batch


def train_step(cfg, model, head, optimizer, scheduler, scaler, batch, step, device):
    """执行一个识别训练 step，返回损失值"""
    images, labels = batch
    images = images.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)

    scheduler.step_update(step)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=cfg.fp16):
        embedding = model(images)
        loss = head(embedding, labels)

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    trainable_parameters = (
        list(model.backbone.parameters())
        + list(model.recognition_head.parameters())
        + list(head.parameters())
    )
    torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=5.0)
    scaler.step(optimizer)
    scaler.update()
    return float(loss.detach())


def run_evaluation(
    cfg, model, head, optimizer, scheduler, pair_images, pair_issame, step, best_score, device
):
    """运行识别验证，必要时保存 best_rec.pt"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    metrics = evaluate_recognition_pairs(
        model, pair_images, pair_issame, batch_size=cfg.val_batch_size, device=device
    )
    score = metrics["tar_far_1e-3_global"]
    logging.info(
        "验证(val) @step %d | tar@1e-3 %.4f (cv10 %.4f, acc %.4f, xnorm %.2f)",
        step,
        score,
        metrics["tar_far_1e-3"],
        metrics["acc"],
        metrics["xnorm"],
    )
    if score > best_score:
        previous = best_score
        best_score = score
        save_checkpoint(
            os.path.join(cfg.output, "best_rec.pt"),
            model,
            head,
            optimizer,
            scheduler,
            step,
            best_score,
        )
        logging.info("  ↑ 新最佳识别模型 tar@1e-3 %.4f → %.4f", previous, best_score)
    else:
        logging.info("  当前最佳 tar@1e-3 %.4f，本次未提升", best_score)
    return best_score


def train_loop(
    cfg,
    model,
    head,
    optimizer,
    scheduler,
    scaler,
    train_loader,
    pair_images,
    pair_issame,
    start_step,
    best_score,
    device,
):
    """第一阶段主训练循环"""
    data_iter = _cycle(train_loader)
    log_every = getattr(cfg, "log_every_steps", 200)
    eval_every = getattr(cfg, "eval_every_steps", 2000)
    save_every = getattr(cfg, "save_every_steps", 20000)
    last_completed = start_step - 1
    loss_sum = 0.0
    loss_count = 0
    last_log_time = time.time()

    loop = range(start_step, cfg.total_step)
    progress = None
    if tqdm is not None:
        progress = tqdm(
            loop,
            total=cfg.total_step,
            initial=start_step,
            desc="pretrain",
            dynamic_ncols=True,
            mininterval=1.0,
        )
        loop = progress

    try:
        for step in loop:
            batch = next(data_iter)
            loss = train_step(
                cfg, model, head, optimizer, scheduler, scaler, batch, step, device
            )
            last_completed = step
            loss_sum += loss
            loss_count += 1

            if progress is not None:
                progress.set_postfix(
                    loss=f"{loss:.3f}",
                    lr=f"{scheduler.get_update_values(step)[0]:.1e}",
                    refresh=False,
                )

            if step % log_every == 0 or step == cfg.total_step - 1:
                now = time.time()
                elapsed = max(now - last_log_time, 1e-6)
                speed = loss_count / elapsed
                average_loss = loss_sum / max(loss_count, 1)
                eta_hours = (cfg.total_step - step - 1) / max(speed, 1e-6) / 3600
                logging.info(
                    "step %d/%d (%.1f%%) | loss %.4f | lr %.2e | amp_scale %.0f | "
                    "%.2f 步/秒 | ETA %.2fh",
                    step,
                    cfg.total_step,
                    100.0 * (step + 1) / cfg.total_step,
                    average_loss,
                    scheduler.get_update_values(step)[0],
                    scaler.get_scale(),
                    speed,
                    eta_hours,
                )
                loss_sum = 0.0
                loss_count = 0
                last_log_time = now

            if step > 0 and step % save_every == 0:
                save_checkpoint(
                    os.path.join(cfg.output, f"checkpoint_step_{step}.pt"),
                    model,
                    head,
                    optimizer,
                    scheduler,
                    step,
                    best_score,
                )

            is_eval_step = (
                (step == start_step)
                or ((step + 1) % eval_every == 0)
                or (step == cfg.total_step - 1)
            )
            if is_eval_step:
                best_score = run_evaluation(
                    cfg,
                    model,
                    head,
                    optimizer,
                    scheduler,
                    pair_images,
                    pair_issame,
                    step,
                    best_score,
                    device,
                )
    except KeyboardInterrupt:
        logging.info("收到中断信号，保存当前状态后退出")
    finally:
        if progress is not None:
            progress.close()
        if last_completed >= 0:
            save_checkpoint(
                os.path.join(cfg.output, f"checkpoint_step_{last_completed}.pt"),
                model,
                head,
                optimizer,
                scheduler,
                last_completed,
                best_score,
            )
            logging.info("已保存 checkpoint_step_%d.pt", last_completed)


def main(args):
    cfg = get_config(args.config)
    # 允许命令行覆盖输出目录，便于冒烟测试与多轮实验隔离
    if args.output:
        cfg.output = args.output
    os.makedirs(cfg.output, exist_ok=True)
    init_logging(0, cfg.output)
    setup_seed(seed=cfg.seed, cuda_deterministic=False)
    device = torch.device(args.device)

    logging.info("第一阶段：MS1M 纯识别预训练（全量图片、主干全放开）")
    train_loader = get_edge_train_dataloader("recognition", cfg)
    steps_per_pass = len(train_loader)
    if steps_per_pass <= 0:
        raise ValueError("识别 DataLoader 为空，无法计算训练计划")

    total_step = steps_per_pass * int(cfg.pretrain_passes)
    if args.max_steps is not None:
        total_step = min(total_step, args.max_steps)
    cfg.total_step = max(1, total_step)
    # warmup 不超过总步数的 10%，保证冒烟测试也能走完预热
    cfg.warmup_step = min(
        int(getattr(cfg, "warmup_step", 2000)), max(1, cfg.total_step // 10)
    )
    logging.info(
        "识别训练集: %d 张 | 每遍 %d 步 | 目标 %d 遍 | 总步数 %d | warmup %d 步",
        len(train_loader.dataset),
        steps_per_pass,
        int(cfg.pretrain_passes),
        cfg.total_step,
        cfg.warmup_step,
    )

    model = build_model(cfg).to(device)
    model.set_output_type("Recognition")
    head = MarginSoftmaxHead(
        CombinedMarginLoss(
            cfg.margin_s,
            cfg.margin_list[0],
            cfg.margin_list[1],
            cfg.margin_list[2],
            0,
        ),
        embedding_size=cfg.embedding_size,
        num_classes=train_loader.dataset.num_classes,
    ).to(device)
    optimizer = build_recognition_optimizer(model, head, cfg)
    scheduler = build_scheduler(
        optimizer,
        "cosine",
        warmup_lr=cfg.warmup_lr,
        min_lr=cfg.min_lr,
        num_steps=cfg.total_step,
        warmup_steps=cfg.warmup_step,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=cfg.fp16 and device.type == "cuda"
    )

    logging.info("预加载识别验证图...")
    pair_images, pair_issame = build_val_data(cfg)
    logging.info(
        "验证对: %d 对（%d 张图）", len(pair_issame), pair_images.shape[0]
    )

    start_step = 0
    best_score = -1.0
    if args.resume:
        checkpoint_path = find_latest_checkpoint(cfg.output)
        if checkpoint_path is None:
            raise FileNotFoundError(
                f"未在 {cfg.output} 找到可续训的 checkpoint"
            )
        start_step, best_score = load_checkpoint(
            checkpoint_path, model, head, optimizer, scheduler
        )
        # checkpoint 里的调度器总步数可能与本次配置不同（例如调整了遍数），
        # 统一按当前配置重新计算余弦跨度，避免学习率直接掉到最小值
        if scheduler.num_steps != cfg.total_step:
            logging.warning(
                "调度器总步数 %d 与当前配置 %d 不一致，按当前配置重新计算",
                scheduler.num_steps,
                cfg.total_step,
            )
            scheduler.num_steps = cfg.total_step
        start_step += 1
        logging.info("从 %s 恢复，起始 step: %d", checkpoint_path, start_step)

    model.train()
    train_loop(
        cfg,
        model,
        head,
        optimizer,
        scheduler,
        scaler,
        train_loader,
        pair_images,
        pair_issame,
        start_step,
        best_score,
        device,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="边缘端第一阶段 MS1M 纯识别预训练")
    parser.add_argument("config", type=str, help="py 配置文件")
    parser.add_argument("--max-steps", type=int, default=None, help="覆盖总步数（冒烟测试用）")
    parser.add_argument("--output", type=str, default=None, help="覆盖输出目录（冒烟测试隔离）")
    parser.add_argument("--resume", action="store_true", help="从最新 checkpoint 续训")
    parser.add_argument("--device", type=str, default="cuda", help="训练设备")
    main(parser.parse_args())
