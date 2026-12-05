"""边缘端 4 任务联合训练入口（Windows 单卡）

训练集：MS1MV2（人脸识别）+ UTK-Face_aligned_112（年龄/性别）+ RAF-DB（表情）
每个 step 从三路 DataLoader 各取一个 batch 拼接后单次前向，按切片计算四类损失。
"""

import argparse
import logging
import os
from types import SimpleNamespace

import torch

from analysis import get_edge_train_dataloader, get_edge_val_dataloader
from analysis.losses import AgeLoss
from analysis.verification import evaluate_utk_face, evaluate_raf
from dataset import build_ms1m_index
from edge_classifier import MarginSoftmaxHead
from eval.verification import load_pair_arrays, test_pairs_from_array
from losses import CombinedMarginLoss
from lr_scheduler import build_scheduler
from model import build_model
from utils.utils_config import get_config
from utils.utils_distributed_sampler import setup_seed
from utils.utils_logging import init_logging


class CycleLoader:
    """无限循环的数据加载器：迭代器耗尽后自动重建（不缓存 batch，避免内存膨胀）"""

    def __init__(self, data_loader):
        if len(data_loader) == 0:
            raise ValueError("DataLoader 为空，无法循环采样")
        self.data_loader = data_loader

    def __iter__(self):
        while True:
            for batch in self.data_loader:
                yield batch


def clip_gradients(model, head, max_norm=5.0):
    """对模型与分类头参数联合裁剪梯度（分类头是独立模块，必须显式包含）"""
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
        lr=cfg.lr, weight_decay=cfg.weight_decay)


def find_latest_checkpoint(output_dir):
    """查找 output 目录下步数最大的 checkpoint"""
    candidates = []
    for name in os.listdir(output_dir):
        if name.startswith("checkpoint_step_") and name.endswith(".pt"):
            try:
                step = int(name[len("checkpoint_step_"):-len(".pt")])
            except ValueError:
                continue
            candidates.append((step, os.path.join(output_dir, name)))
    if not candidates:
        return None
    return max(candidates)[1]


def resolve_eval_checkpoint(output_dir, weight_path=None):
    """确定 --eval-only 使用的权重文件，避免静默评估随机权重"""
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
        f"未找到可评估的权重（best_model.pt 或 checkpoint_step_*.pt），目录: {output_dir}")


def load_model_weights(path, model):
    """只加载模型权重（评估场景无需优化器状态）"""
    checkpoint = torch.load(path, map_location="cpu")
    state_dict = checkpoint.get("state_dict_model", checkpoint)
    model.load_state_dict(state_dict)
    return path


def evaluate_all(model, cfg, pair_images, pair_issame, utk_loader, raf_loader, device):
    """运行四任务验证并计算综合评分"""
    recognition = test_pairs_from_array(model, pair_images, pair_issame,
                                        batch_size=cfg.val_batch_size, device=device)
    utk = evaluate_utk_face(model, utk_loader, device=device)
    raf = evaluate_raf(model, raf_loader, device=device)
    w_rec, w_gender, w_expr, w_age = cfg.score_weights
    score = (w_rec * recognition["acc"]
             + w_gender * utk["gender_acc"]
             + w_expr * raf["expression_acc1"]
             + w_age * max(0.0, 1.0 - utk["age_mae"] / cfg.age_mae_scale))
    return {
        "rec_acc": recognition["acc"],
        "rec_tar_far_1e-3": recognition["tar_far_1e-3"],
        "rec_xnorm": recognition["xnorm"],
        "age_mae": utk["age_mae"],
        "gender_acc": utk["gender_acc"],
        "expr_acc1": raf["expression_acc1"],
        "expr_acc5": raf["expression_acc5"],
        "expr_loss": raf["expression_loss"],
        "score": score,
    }


def save_checkpoint(path, model, head, optimizer, scheduler, step, best_score):
    """保存完整可续训 checkpoint"""
    torch.save({
        "epoch": step,
        "global_step": step,
        "state_dict_model": model.state_dict(),
        "state_dict_softmax_fc": head.state_dict(),
        "state_optimizer": optimizer.state_dict(),
        "state_lr_scheduler": scheduler.state_dict(),
        "best_score": best_score,
    }, path)


def load_checkpoint(path, model, head, optimizer, scheduler):
    """加载 checkpoint，返回 (global_step, best_score)"""
    checkpoint = torch.load(path, map_location="cpu")
    required = ("state_dict_model", "state_dict_softmax_fc",
                "state_optimizer", "state_lr_scheduler")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise KeyError(f"checkpoint 格式不兼容（缺少 {missing}）: {path}")
    model.load_state_dict(checkpoint["state_dict_model"])
    head.load_state_dict(checkpoint["state_dict_softmax_fc"])
    optimizer.load_state_dict(checkpoint["state_optimizer"])
    scheduler.load_state_dict(checkpoint["state_lr_scheduler"])
    return int(checkpoint.get("global_step", 0)), float(checkpoint.get("best_score", -1.0))


def build_data(cfg, include_train=True):
    """构建数据加载器与预加载的验证图"""
    data = SimpleNamespace()
    if include_train:
        data.rec_loader = CycleLoader(get_edge_train_dataloader("recognition", cfg))
        data.utk_loader = CycleLoader(get_edge_train_dataloader("utk_face", cfg))
        data.raf_loader = CycleLoader(get_edge_train_dataloader("expression", cfg))
    data.utk_val_loader = get_edge_val_dataloader("utk_face", cfg)
    data.raf_val_loader = get_edge_val_dataloader("expression", cfg)

    ms1m_index = build_ms1m_index(
        cfg.rec, seed=cfg.seed,
        cache_path=os.path.join(cfg.cache_dir, "ms1m_cache.pkl"),
        val_num_ids=cfg.val_num_ids, num_val_pairs=cfg.num_val_pairs)
    pairs = [(os.path.join(cfg.rec, a), os.path.join(cfg.rec, b), same)
             for a, b, same in ms1m_index["pairs"]]
    assert set(ms1m_index["val_ids"]).isdisjoint(set(ms1m_index["train_class_dirs"]))
    # 一次性把验证图读入内存，避免每次评估重复读盘造成的耗时波动
    data.pair_images, data.pair_issame = load_pair_arrays(pairs, image_size=cfg.img_size)
    data.num_train_classes = len(ms1m_index["train_class_dirs"])
    logging.info("验证图已预加载: %d 张，约 %.0f MB", data.pair_images.shape[0],
                 data.pair_images.nbytes / 1024 / 1024)
    logging.info("MS1M 训练身份: %d，验证身份: %d，验证对: %d",
                 data.num_train_classes, len(ms1m_index["val_ids"]), len(pairs))
    if include_train:
        logging.info("UTK 训练: %d，验证: %d", len(data.utk_loader.data_loader.dataset),
                     len(data.utk_val_loader.dataset))
        logging.info("RAF 训练: %d，验证: %d", len(data.raf_loader.data_loader.dataset),
                     len(data.raf_val_loader.dataset))
    return data


def build_training_components(cfg, num_classes, device):
    """构建模型、分类头、损失函数、优化器与调度器"""
    model = build_model(cfg).to(device)
    head = MarginSoftmaxHead(
        CombinedMarginLoss(cfg.margin_s, cfg.margin_list[0], cfg.margin_list[1],
                           cfg.margin_list[2], 0),
        embedding_size=cfg.embedding_size,
        num_classes=num_classes).to(device)
    criteria = {
        "age": AgeLoss(total_iter=cfg.total_step, sigma=cfg.age_sigma),
        "gender": torch.nn.CrossEntropyLoss(label_smoothing=cfg.gender_label_smoothing),
        "expression": torch.nn.CrossEntropyLoss(
            label_smoothing=cfg.expression_label_smoothing),
    }
    optimizer = build_optimizer(model, head, cfg)
    scheduler = build_scheduler(optimizer, "cosine", warmup_lr=cfg.warmup_lr,
                                min_lr=cfg.min_lr, num_steps=cfg.total_step,
                                warmup_steps=cfg.warmup_step)
    return model, head, criteria, optimizer, scheduler


def train_step(cfg, model, head, criteria, optimizer, scheduler, scaler, batch, step, device):
    """执行一个训练 step，返回各项损失数值"""
    rec_images, rec_labels, utk_images, utk_ages, utk_genders, raf_images, raf_labels = batch
    rec_images = rec_images.to(device, non_blocking=True)
    utk_images = utk_images.to(device, non_blocking=True)
    raf_images = raf_images.to(device, non_blocking=True)
    rec_labels = rec_labels.to(device, non_blocking=True)
    utk_ages = utk_ages.to(device, non_blocking=True)
    utk_genders = utk_genders.to(device, non_blocking=True)
    raf_labels = raf_labels.to(device, non_blocking=True)

    images = torch.cat([rec_images, utk_images, raf_images], dim=0)
    n_rec = rec_images.size(0)
    n_utk = utk_images.size(0)

    # 在参数更新前设定当前步学习率，保证 warmup 第一步即生效
    scheduler.step_update(step)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=cfg.fp16):
        embedding, age_pred, gender_pred, expression_pred = model(images)
        losses = {
            "rec": head(embedding[:n_rec], rec_labels),
            "age": criteria["age"](age_pred[n_rec:n_rec + n_utk], utk_ages, step),
            "gender": criteria["gender"](gender_pred[n_rec:n_rec + n_utk], utk_genders),
            "expression": criteria["expression"](expression_pred[n_rec + n_utk:], raf_labels),
        }
        losses["loss"] = (cfg.recognition_loss_weight * losses["rec"]
                          + cfg.age_loss_weight * losses["age"]
                          + cfg.gender_loss_weight * losses["gender"]
                          + cfg.expression_loss_weight * losses["expression"])

    scaler.scale(losses["loss"]).backward()
    scaler.unscale_(optimizer)
    clip_gradients(model, head, max_norm=5.0)
    scaler.step(optimizer)
    scaler.update()
    return {key: float(value.detach()) for key, value in losses.items()}


def run_evaluation(cfg, model, head, optimizer, scheduler, data, step,
                   best_score, device):
    """执行一次完整验证，必要时保存最佳模型"""
    model.eval()
    metrics = evaluate_all(model, cfg, data.pair_images, data.pair_issame,
                           data.utk_val_loader, data.raf_val_loader, device)
    model.train()
    logging.info("验证 @step %d: %s", step, metrics)
    if metrics["score"] > best_score:
        best_score = metrics["score"]
        save_checkpoint(os.path.join(cfg.output, "best_model.pt"),
                        model, head, optimizer, scheduler, step, best_score)
        logging.info("保存最佳模型（score=%.4f）", best_score)
    return best_score


def train_loop(cfg, model, head, criteria, optimizer, scheduler, scaler,
               data, start_step, best_score, device):
    """主训练循环：循环采样、记录、验证与保存"""
    rec_iter, utk_iter, raf_iter = iter(data.rec_loader), iter(data.utk_loader), iter(data.raf_loader)
    last_completed = start_step - 1
    eval_verbose = getattr(cfg, "eval_verbose", cfg.verbose)
    try:
        for step in range(start_step, cfg.total_step):
            batch = (*next(rec_iter), *next(utk_iter), *next(raf_iter))
            losses = train_step(cfg, model, head, criteria, optimizer, scheduler,
                                scaler, batch, step, device)
            last_completed = step

            if step % cfg.verbose == 0 or step == cfg.total_step - 1:
                logging.info(
                    "step %d/%d loss %.4f rec %.4f age %.4f gender %.4f expr %.4f lr %.2e",
                    step, cfg.total_step, losses["loss"], losses["rec"], losses["age"],
                    losses["gender"], losses["expression"],
                    scheduler.get_update_values(step)[0])

            if step > 0 and step % cfg.save_verbose == 0:
                save_checkpoint(os.path.join(cfg.output, f"checkpoint_step_{step}.pt"),
                                model, head, optimizer, scheduler, step, best_score)

            is_eval_step = (step == start_step) or ((step + 1) % eval_verbose == 0) \
                or (step == cfg.total_step - 1)
            if is_eval_step:
                best_score = run_evaluation(cfg, model, head, optimizer, scheduler,
                                            data, step, best_score, device)
    except KeyboardInterrupt:
        logging.info("收到中断信号，保存当前状态后退出")
    finally:
        if last_completed >= 0:
            save_checkpoint(os.path.join(cfg.output, f"checkpoint_step_{last_completed}.pt"),
                            model, head, optimizer, scheduler, last_completed, best_score)
            logging.info("训练结束，已保存 checkpoint_step_%d.pt", last_completed)


def run_eval_only(args, cfg, device):
    """只加载权重并评估，避免静默使用随机权重"""
    data = build_data(cfg, include_train=False)
    model = build_model(cfg).to(device)
    weight_path = resolve_eval_checkpoint(cfg.output, args.weight)
    load_model_weights(weight_path, model)
    logging.info("使用权重评估: %s", weight_path)
    model.set_output_type("Tuple")
    model.eval()
    metrics = evaluate_all(model, cfg, data.pair_images, data.pair_issame,
                           data.utk_val_loader, data.raf_val_loader, device)
    logging.info("评估结果: %s", metrics)


def main(args):
    cfg = get_config(args.config)
    if args.max_steps is not None:
        cfg.total_step = min(cfg.total_step, args.max_steps)
    os.makedirs(cfg.output, exist_ok=True)
    init_logging(0, cfg.output)
    setup_seed(seed=cfg.seed, cuda_deterministic=False)
    device = torch.device(args.device)

    if args.eval_only:
        run_eval_only(args, cfg, device)
        return

    data = build_data(cfg)
    model, head, criteria, optimizer, scheduler = build_training_components(
        cfg, data.num_train_classes, device)

    start_step = 0
    best_score = -1.0
    if args.resume:
        checkpoint_path = find_latest_checkpoint(cfg.output)
        if checkpoint_path is None:
            raise FileNotFoundError(f"未在 {cfg.output} 找到可续训的 checkpoint")
        start_step, best_score = load_checkpoint(
            checkpoint_path, model, head, optimizer, scheduler)
        start_step += 1
        logging.info("从 %s 恢复，起始 step: %d", checkpoint_path, start_step)

    model.set_output_type("Tuple")
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.fp16)
    train_loop(cfg, model, head, criteria, optimizer, scheduler, scaler,
               data, start_step, best_score, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MobileNetV2 边缘端 4 任务训练")
    parser.add_argument("config", type=str, help="py 配置文件")
    parser.add_argument("--max-steps", type=int, default=None, help="覆盖总步数（冒烟测试用）")
    parser.add_argument("--resume", action="store_true", help="从最新 checkpoint 续训")
    parser.add_argument("--eval-only", action="store_true", help="只运行评估后退出")
    parser.add_argument("--weight", type=str, default=None, help="--eval-only 时指定权重文件")
    parser.add_argument("--device", type=str, default="cuda")
    main(parser.parse_args())
