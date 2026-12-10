"""边缘端 4 任务联合训练入口（Windows 单卡，独立 edge 模块）

训练集:
    识别    : MS1MV2（按身份抽样控制训练时长）
    年龄/性别: UTK-Face（>= 18 岁，男35/女45 分界二分类年龄段 + 性别）
    表情    : RAF-DB（仅使用 RAF，不用 AffectNet）

每个 step 从三路 DataLoader 各取一个 batch 拼接后单次前向，按切片计算四类损失。
"""

import os
import sys

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

import argparse
import logging
import time
from types import SimpleNamespace

import torch

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from analysis.losses import FocalLoss
from dataset import build_ms1m_index
from edge.dataloaders import get_edge_train_dataloader, get_edge_val_dataloader
from edge.evaluate import (
    check_kpi_targets,
    evaluate_raf,
    evaluate_recognition_pairs,
    evaluate_utk_face,
)
from edge.classifier import MarginSoftmaxHead
from edge.visualize import visualize_test_predictions
from eval.verification import load_pair_arrays
from losses import CombinedMarginLoss
from lr_scheduler import build_scheduler
from model import build_model
from utils.utils_config import get_config
from utils.utils_distributed_sampler import setup_seed
from utils.utils_logging import init_logging


class CycleLoader:
    """无限循环的数据加载器：迭代器耗尽后自动重建"""

    def __init__(self, data_loader):
        if len(data_loader) == 0:
            raise ValueError("DataLoader 为空，无法循环采样")
        self.data_loader = data_loader

    def __iter__(self):
        while True:
            for batch in self.data_loader:
                yield batch


def clip_gradients(model, head, max_norm=5.0):
    """对模型与分类头参数联合裁剪梯度"""
    parameters = list(model.parameters()) + list(head.parameters())
    torch.nn.utils.clip_grad_norm_(parameters, max_norm)


def build_optimizer(model, head, cfg):
    """构建 AdamW 优化器：主干使用较低学习率，其余模块使用基准学习率"""
    backbone_lr = cfg.lr * cfg.backbone_lr_scale
    return torch.optim.AdamW(
        params=[
            {"params": model.backbone.parameters(), "lr": backbone_lr},
            {"params": model.neck.parameters(), "lr": cfg.lr},
            {"params": model.recognition_head.parameters(), "lr": cfg.lr},
            {"params": model.age_head.parameters(), "lr": cfg.lr},
            {"params": model.gender_head.parameters(), "lr": cfg.lr},
            {"params": model.expression_head.parameters(), "lr": cfg.lr},
            {"params": head.parameters(), "lr": cfg.lr},
        ],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )


def find_latest_checkpoint(output_dir):
    """查找 output 目录下步数最大的 checkpoint"""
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


def resolve_eval_checkpoint(output_dir, weight_path=None):
    """确定 --eval-only 使用的权重文件"""
    if weight_path:
        if not os.path.exists(weight_path):
            raise FileNotFoundError(f"指定的权重文件不存在: {weight_path}")
        return weight_path
    best_path = os.path.join(output_dir, "best_model.pt")
    if os.path.exists(best_path):
        return best_path
    latest = find_latest_checkpoint(output_dir)
    if latest is not None:
        return latest
    raise FileNotFoundError(
        f"未找到可评估的权重（best_model.pt 或 checkpoint_step_*.pt），目录: {output_dir}"
    )


def load_model_weights(path, model):
    checkpoint = torch.load(path, map_location="cpu")
    state_dict = checkpoint.get("state_dict_model", checkpoint)
    model.load_state_dict(state_dict)
    return path


def load_init_weights(path, model, head):
    """加载初始化权重（模型 + 识别分类头）"""
    checkpoint = torch.load(path, map_location="cpu")
    model_state = checkpoint.get("state_dict_model", checkpoint)
    model.load_state_dict(model_state)
    head_state = checkpoint.get("state_dict_softmax_fc")
    if head_state is None:
        logging.warning("初始化权重缺少 state_dict_softmax_fc，识别分类头保持随机初始化")
        return
    head.load_state_dict(head_state)


def evaluate_all(model, cfg, pair_images, pair_issame, age_loader, expr_loader, device):
    """运行四任务验证并计算对齐验收表格的综合评分"""
    start = time.time()
    recognition = evaluate_recognition_pairs(
        model, pair_images, pair_issame, batch_size=cfg.val_batch_size, device=device
    )
    after_rec = time.time()
    utk = evaluate_utk_face(
        model,
        age_loader,
        device=device,
        age_older_threshold=getattr(cfg, "eval_age_older_threshold", 0.50),
    )
    after_age = time.time()
    raf = evaluate_raf(model, expr_loader, device=device)
    after_expr = time.time()
    logging.info(
        "验证耗时: 识别 %.1fs, 年龄/性别 %.1fs, 表情 %.1fs",
        after_rec - start,
        after_age - after_rec,
        after_expr - after_age,
    )

    w_rec, w_gender, w_age, w_expr = cfg.score_weights
    rec_metric = recognition["tar_far_1e-3_global"]
    score = (
        w_rec * rec_metric
        + w_gender * utk["gender_acc"]
        + w_age * utk["age_buf_acc"]
        + w_expr * raf["expression_acc1"]
    )
    metrics = {
        "rec_acc": recognition["acc"],
        "rec_tar_far_1e-3": recognition["tar_far_1e-3"],
        "rec_tar_far_1e-3_global": recognition["tar_far_1e-3_global"],
        "rec_xnorm": recognition["xnorm"],
        "gender_acc": utk["gender_acc"],
        "age_acc": utk["age_acc"],
        "age_buf_acc": utk["age_buf_acc"],
        "expr_acc1": raf["expression_acc1"],
        "expr_acc5": raf["expression_acc5"],
        "expr_loss": raf["expression_loss"],
        "score": score,
    }
    metrics["kpi"] = check_kpi_targets(metrics)
    return metrics


def format_metrics(metrics):
    """把验证指标格式化为单行，对齐需求表格 KPI"""
    kpi = metrics.get("kpi", {})
    flags = (
        f"[rec>{'OK' if kpi.get('rec_pass') else 'NO'} "
        f"sex>{'OK' if kpi.get('gender_pass') else 'NO'} "
        f"age>{'OK' if kpi.get('age_pass') else 'NO'}]"
    )
    return (
        f"rec_tar@1e-3 {metrics['rec_tar_far_1e-3_global']:.4f} "
        f"(cv10 {metrics['rec_tar_far_1e-3']:.4f}, acc {metrics['rec_acc']:.4f}) | "
        f"gender_acc {metrics['gender_acc']:.4f} | "
        f"age_buf_acc {metrics['age_buf_acc']:.4f} (strict {metrics['age_acc']:.4f}) | "
        f"raf_acc1 {metrics['expr_acc1']:.4f} | "
        f"expr_acc5 {metrics['expr_acc5']:.4f} | "
        f"score {metrics['score']:.4f} {flags}"
    )


def save_checkpoint(path, model, head, optimizer, scheduler, step, best_score):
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


def build_data(cfg, include_train=True, eval_split="val"):
    """构建边缘端数据加载器与预加载验证/测试图"""
    data = SimpleNamespace()
    if include_train:
        data.rec_loader = CycleLoader(get_edge_train_dataloader("recognition", cfg))
        data.age_loader = CycleLoader(get_edge_train_dataloader("age_gender", cfg))
        data.expr_loader = CycleLoader(get_edge_train_dataloader("expression", cfg))
    data.age_val_loader = get_edge_val_dataloader("age_gender", cfg, split=eval_split)
    data.expr_val_loader = get_edge_val_dataloader("expression", cfg, split=eval_split)

    ms1m_index = build_ms1m_index(
        cfg.rec,
        seed=cfg.seed,
        cache_path=os.path.join(cfg.cache_dir, "ms1m_cache.pkl"),
        val_num_ids=cfg.val_num_ids,
        num_val_pairs=cfg.num_val_pairs,
        test_num_ids=getattr(cfg, "test_num_ids", 1000),
        test_num_pairs=getattr(cfg, "test_num_pairs", 6000),
    )
    pair_source = ms1m_index["test_pairs"] if eval_split == "test" else ms1m_index["pairs"]
    pairs = [
        (os.path.join(cfg.rec, a), os.path.join(cfg.rec, b), same)
        for a, b, same in pair_source
    ]
    assert set(ms1m_index["val_ids"]).isdisjoint(set(ms1m_index["train_class_dirs"]))
    assert set(ms1m_index["test_ids"]).isdisjoint(set(ms1m_index["train_class_dirs"]))
    assert set(ms1m_index["test_ids"]).isdisjoint(set(ms1m_index["val_ids"]))

    data.pair_images, data.pair_issame = load_pair_arrays(
        pairs,
        image_size=cfg.img_size,
        input_grayscale=getattr(cfg, "input_grayscale", False),
    )
    data.num_train_classes = len(ms1m_index["train_class_dirs"])
    logging.info(
        "评估图已预加载: %d 张，约 %.0f MB",
        data.pair_images.shape[0],
        data.pair_images.nbytes / 1024 / 1024,
    )
    logging.info(
        "MS1M 训练身份: %d，验证身份: %d，测试身份: %d",
        data.num_train_classes,
        len(ms1m_index["val_ids"]),
        len(ms1m_index["test_ids"]),
    )
    logging.info("本次评估使用 %s 对: %d", eval_split, len(pairs))
    if include_train:
        split_name = "最终测试" if eval_split == "test" else "验证"
        logging.info(
            "年龄/性别(UTK) 训练: %d，%s: %d",
            len(data.age_loader.data_loader.dataset),
            split_name,
            len(data.age_val_loader.dataset),
        )
        logging.info(
            "表情(RAF-DB) 训练: %d，%s: %d",
            len(data.expr_loader.data_loader.dataset),
            split_name,
            len(data.expr_val_loader.dataset),
        )
    return data


def build_training_plan(cfg, data):
    """读取配置的总步数，并打印各任务的等效遍数"""
    steps_per_pass = {
        "rec": len(data.rec_loader.data_loader),
        "age": len(data.age_loader.data_loader),
        "expr": len(data.expr_loader.data_loader),
    }
    if steps_per_pass["rec"] <= 0:
        raise ValueError("识别 DataLoader 为空，无法计算训练计划")
    total_step = int(cfg.total_step)
    if total_step <= 0:
        raise ValueError(f"total_step 必须大于 0，收到: {total_step}")
    cfg.planned_total_step = total_step
    cfg.warmup_step = max(0, int(getattr(cfg, "warmup_step", 0)))

    logging.info("训练计划（共 %d 步）:", total_step)
    logging.info(
        "  识别    : %d 张/步，每遍 %d 步 → 约 %.1f 遍",
        cfg.recognition_bz,
        steps_per_pass["rec"],
        total_step / max(1, steps_per_pass["rec"]),
    )
    logging.info(
        "  年龄/性别: %d 张/步，每遍 %d 步 → 约 %.1f 遍",
        cfg.age_gender_bz,
        steps_per_pass["age"],
        total_step / max(1, steps_per_pass["age"]),
    )
    logging.info(
        "  表情    : %d 张/步，每遍 %d 步 → 约 %.1f 遍",
        cfg.expression_bz,
        steps_per_pass["expr"],
        total_step / max(1, steps_per_pass["expr"]),
    )
    logging.info("  预热    : %d 步", cfg.warmup_step)
    return steps_per_pass


def build_training_components(cfg, num_classes, device):
    """构建模型、分类头、损失函数、优化器与调度器"""
    model = build_model(cfg).to(device)
    head = MarginSoftmaxHead(
        CombinedMarginLoss(
            cfg.margin_s,
            cfg.margin_list[0],
            cfg.margin_list[1],
            cfg.margin_list[2],
            0,
        ),
        embedding_size=cfg.embedding_size,
        num_classes=num_classes,
    ).to(device)
    criteria = {
        "age": torch.nn.CrossEntropyLoss(
            label_smoothing=getattr(cfg, "age_label_smoothing", 0.05)
        ),
        "gender": torch.nn.CrossEntropyLoss(
            label_smoothing=cfg.gender_label_smoothing
        ),
        "expression": (
            FocalLoss(
                gamma=getattr(cfg, "expression_focal_gamma", 1.5),
                label_smoothing=cfg.expression_label_smoothing,
            )
            if getattr(cfg, "expression_use_focal", False)
            else torch.nn.CrossEntropyLoss(
                label_smoothing=cfg.expression_label_smoothing
            )
        ),
    }
    optimizer = build_optimizer(model, head, cfg)
    scheduler = build_scheduler(
        optimizer,
        "cosine",
        warmup_lr=cfg.warmup_lr,
        min_lr=cfg.min_lr,
        num_steps=cfg.total_step,
        warmup_steps=cfg.warmup_step,
    )
    return model, head, criteria, optimizer, scheduler


def _unpack_batch(batch):
    """兼容 4 元组 UTK 批次（含 raw_age）与 3 元组测试批次"""
    if len(batch) == 8:
        (
            rec_images,
            rec_labels,
            utk_images,
            utk_age_groups,
            utk_genders,
            _utk_raw_ages,
            raf_images,
            raf_labels,
        ) = batch
    elif len(batch) == 7:
        (
            rec_images,
            rec_labels,
            utk_images,
            utk_age_groups,
            utk_genders,
            raf_images,
            raf_labels,
        ) = batch
    else:
        raise ValueError(f"未预期的拼接 batch 长度: {len(batch)}")
    return (
        rec_images,
        rec_labels,
        utk_images,
        utk_age_groups,
        utk_genders,
        raf_images,
        raf_labels,
    )


def train_step(cfg, model, head, criteria, optimizer, scheduler, scaler, batch, step, device):
    """执行一个训练 step，返回各项损失数值"""
    (
        rec_images,
        rec_labels,
        utk_images,
        utk_age_groups,
        utk_genders,
        raf_images,
        raf_labels,
    ) = _unpack_batch(batch)

    rec_images = rec_images.to(device, non_blocking=True)
    utk_images = utk_images.to(device, non_blocking=True)
    raf_images = raf_images.to(device, non_blocking=True)
    rec_labels = rec_labels.to(device, non_blocking=True)
    utk_age_groups = utk_age_groups.to(device, non_blocking=True).long()
    utk_genders = utk_genders.to(device, non_blocking=True).long()
    raf_labels = raf_labels.to(device, non_blocking=True).long()

    images = torch.cat([rec_images, utk_images, raf_images], dim=0)
    n_rec = rec_images.size(0)
    n_utk = utk_images.size(0)

    scheduler.step_update(step)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=cfg.fp16):
        embedding, age_pred, gender_pred, expression_pred = model(images)
        losses = {
            "rec": head(embedding[:n_rec], rec_labels),
            "age": criteria["age"](age_pred[n_rec : n_rec + n_utk], utk_age_groups),
            "gender": criteria["gender"](gender_pred[n_rec : n_rec + n_utk], utk_genders),
            "expression": criteria["expression"](expression_pred[n_rec + n_utk :], raf_labels),
        }
        losses["loss"] = (
            cfg.recognition_loss_weight * losses["rec"]
            + cfg.age_loss_weight * losses["age"]
            + cfg.gender_loss_weight * losses["gender"]
            + cfg.expression_loss_weight * losses["expression"]
        )

    scaler.scale(losses["loss"]).backward()
    scaler.unscale_(optimizer)
    clip_gradients(model, head, max_norm=5.0)
    scaler.step(optimizer)
    scaler.update()
    return {key: float(value.detach()) for key, value in losses.items()}


def run_evaluation(cfg, model, head, optimizer, scheduler, data, step, best_score, device):
    """执行一次完整验证，必要时保存最佳模型"""
    optimizer.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.eval()
    metrics = evaluate_all(
        model,
        cfg,
        data.pair_images,
        data.pair_issame,
        data.age_val_loader,
        data.expr_val_loader,
        device,
    )
    model.train()
    logging.info("验证(val) @step %d | %s", step, format_metrics(metrics))
    if metrics["score"] > best_score:
        previous = best_score
        best_score = metrics["score"]
        save_checkpoint(
            os.path.join(cfg.output, "best_model.pt"),
            model,
            head,
            optimizer,
            scheduler,
            step,
            best_score,
        )
        if previous < 0:
            logging.info("  ↑ 新最佳模型 score=%.4f", best_score)
        else:
            logging.info("  ↑ 新最佳模型 score %.4f → %.4f", previous, best_score)
    else:
        logging.info("  当前最佳 score %.4f，本次未提升", best_score)
    return best_score


def train_loop(
    cfg,
    model,
    head,
    criteria,
    optimizer,
    scheduler,
    scaler,
    data,
    start_step,
    best_score,
    device,
    steps_per_pass,
):
    """主训练循环"""
    rec_iter = iter(data.rec_loader)
    age_iter = iter(data.age_loader)
    expr_iter = iter(data.expr_loader)
    last_completed = start_step - 1
    log_every = getattr(cfg, "log_every_steps", 200)
    eval_every = getattr(cfg, "eval_every_steps", 2500)
    save_every = getattr(cfg, "save_every_steps", 2500)
    steps_rec = max(1, steps_per_pass["rec"])
    steps_age = max(1, steps_per_pass["age"])
    steps_expr = max(1, steps_per_pass["expr"])
    planned_total = getattr(cfg, "planned_total_step", cfg.total_step)
    target_rec = planned_total / steps_rec
    target_age = planned_total / steps_age
    target_expr = planned_total / steps_expr

    def current_passes(step):
        return (
            (step + 1) / steps_rec,
            (step + 1) / steps_age,
            (step + 1) / steps_expr,
        )

    loss_keys = ("loss", "rec", "age", "gender", "expression")
    window_loss = {key: 0.0 for key in loss_keys}
    window_count = 0
    last_log_time = time.time()

    loop = range(start_step, cfg.total_step)
    progress = None
    if tqdm is not None:
        progress = tqdm(
            loop,
            total=cfg.total_step,
            initial=start_step,
            desc="train",
            dynamic_ncols=True,
            mininterval=1.0,
        )
        loop = progress

    try:
        for step in loop:
            batch = (*next(rec_iter), *next(age_iter), *next(expr_iter))
            losses = train_step(
                cfg, model, head, criteria, optimizer, scheduler, scaler, batch, step, device
            )
            last_completed = step
            for key in loss_keys:
                window_loss[key] += losses[key]
            window_count += 1
            pass_rec, pass_age, pass_expr = current_passes(step)
            if progress is not None:
                progress.set_postfix(
                    loss=f"{losses['loss']:.3f}",
                    rec=f"{losses['rec']:.2f}",
                    lr=f"{scheduler.get_update_values(step)[-1]:.1e}",
                    refresh=False,
                )

            if step % log_every == 0 or step == cfg.total_step - 1:
                now = time.time()
                elapsed = max(now - last_log_time, 1e-6)
                speed = window_count / elapsed
                eta_hours = (cfg.total_step - step - 1) / max(speed, 1e-6) / 3600
                average = {key: window_loss[key] / window_count for key in loss_keys}
                learning_rates = scheduler.get_update_values(step)
                logging.info(
                    "step %d/%d (%.1f%%) | 遍数 rec %.2f/%.1f age %.1f/%.1f expr %.1f/%.1f | "
                    "loss %.4f [rec %.4f age %.4f gender %.4f expr %.4f] | "
                    "lr backbone %.2e head %.2e | %.2f 步/秒 | ETA %.2fh",
                    step,
                    cfg.total_step,
                    100.0 * (step + 1) / cfg.total_step,
                    pass_rec,
                    target_rec,
                    pass_age,
                    target_age,
                    pass_expr,
                    target_expr,
                    average["loss"],
                    average["rec"],
                    average["age"],
                    average["gender"],
                    average["expression"],
                    learning_rates[0],
                    learning_rates[-1],
                    speed,
                    eta_hours,
                )
                window_loss = {key: 0.0 for key in loss_keys}
                window_count = 0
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
                    cfg, model, head, optimizer, scheduler, data, step, best_score, device
                )
    except KeyboardInterrupt:
        logging.info("收到中断信号，保存当前状态后退出")
    finally:
        if progress is not None:
            progress.close()
        logging.info("训练循环结束，准备保存最终 checkpoint")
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
            logging.info("训练结束，已保存 checkpoint_step_%d.pt", last_completed)


def run_eval_only(args, cfg, device):
    """只加载权重并做最终评估（test 划分）"""
    data = build_data(cfg, include_train=False, eval_split="test")
    model = build_model(cfg).to(device)
    weight_path = resolve_eval_checkpoint(cfg.output, args.weight)
    load_model_weights(weight_path, model)
    logging.info("使用权重评估: %s", weight_path)
    model.set_output_type("Tuple")
    model.eval()
    metrics = evaluate_all(
        model,
        cfg,
        data.pair_images,
        data.pair_issame,
        data.age_val_loader,
        data.expr_val_loader,
        device,
    )
    logging.info("最终测试集结果 @ %s | %s", weight_path, format_metrics(metrics))
    visualize_test_predictions(model, cfg, data, device)


def main(args):
    cfg = get_config(args.config)
    os.makedirs(cfg.output, exist_ok=True)
    init_logging(0, cfg.output)
    setup_seed(seed=cfg.seed, cuda_deterministic=False)
    device = torch.device(args.device)

    if args.eval_only:
        run_eval_only(args, cfg, device)
        return

    if args.resume and args.init_weight:
        raise ValueError("--resume 与 --init-weight 不能同时使用")

    data = build_data(cfg)
    steps_per_pass = build_training_plan(cfg, data)
    if args.max_steps is not None:
        cfg.total_step = min(cfg.total_step, args.max_steps)

    model, head, criteria, optimizer, scheduler = build_training_components(
        cfg, data.num_train_classes, device
    )
    if args.init_weight:
        load_init_weights(args.init_weight, model, head)
        logging.info("已加载初始化权重（模型 + 识别分类头）: %s", args.init_weight)

    start_step = 0
    best_score = -1.0
    if args.resume:
        checkpoint_path = find_latest_checkpoint(cfg.output)
        if checkpoint_path is None:
            raise FileNotFoundError(f"未在 {cfg.output} 找到可续训的 checkpoint")
        start_step, best_score = load_checkpoint(
            checkpoint_path, model, head, optimizer, scheduler
        )
        start_step += 1
        logging.info("从 %s 恢复，起始 step: %d", checkpoint_path, start_step)

    model.set_output_type("Tuple")
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.fp16)
    train_loop(
        cfg,
        model,
        head,
        criteria,
        optimizer,
        scheduler,
        scaler,
        data,
        start_step,
        best_score,
        device,
        steps_per_pass,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="边缘端 4 任务联合训练")
    parser.add_argument("config", type=str, help="py 配置文件")
    parser.add_argument("--max-steps", type=int, default=None, help="覆盖总步数（冒烟测试用）")
    parser.add_argument("--resume", action="store_true", help="从最新 checkpoint 续训")
    parser.add_argument("--eval-only", action="store_true", help="只运行评估后退出")
    parser.add_argument("--weight", type=str, default=None, help="--eval-only 时指定权重文件")
    parser.add_argument("--init-weight", type=str, default=None, help="加载初始化权重")
    parser.add_argument("--device", type=str, default="cuda", help="训练设备")
    main(parser.parse_args())
