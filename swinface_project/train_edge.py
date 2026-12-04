"""边缘端 4 任务联合训练入口（Windows 单卡）

训练集：MS1MV2（人脸识别）+ UTK-Face_aligned_112（年龄/性别）+ RAF-DB（表情）
每个 step 从三路 DataLoader 各取一个 batch 拼接后单次前向，按切片计算四类损失。
"""

import argparse
import logging
import os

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
    if "state_dict_model" not in checkpoint:
        raise KeyError(f"checkpoint 格式不兼容（缺少 state_dict_model）: {path}")
    model.load_state_dict(checkpoint["state_dict_model"])
    head.load_state_dict(checkpoint["state_dict_softmax_fc"])
    optimizer.load_state_dict(checkpoint["state_optimizer"])
    scheduler.load_state_dict(checkpoint["state_lr_scheduler"])
    return int(checkpoint.get("global_step", 0)), float(checkpoint.get("best_score", -1.0))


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


def main(args):
    cfg = get_config(args.config)
    if args.max_steps is not None:
        cfg.total_step = min(cfg.total_step, args.max_steps)
    os.makedirs(cfg.output, exist_ok=True)
    init_logging(0, cfg.output)
    setup_seed(seed=cfg.seed, cuda_deterministic=False)

    device = torch.device(args.device)

    # 数据
    rec_loader = CycleLoader(get_edge_train_dataloader("recognition", cfg))
    utk_loader = CycleLoader(get_edge_train_dataloader("utk_face", cfg))
    raf_loader = CycleLoader(get_edge_train_dataloader("expression", cfg))
    utk_val_loader = get_edge_val_dataloader("utk_face", cfg)
    raf_val_loader = get_edge_val_dataloader("expression", cfg)

    ms1m_index = build_ms1m_index(
        cfg.rec, seed=cfg.seed,
        cache_path=os.path.join(cfg.cache_dir, "ms1m_cache.pkl"),
        val_num_ids=cfg.val_num_ids, num_val_pairs=cfg.num_val_pairs)
    pairs = [(os.path.join(cfg.rec, a), os.path.join(cfg.rec, b), same)
             for a, b, same in ms1m_index["pairs"]]
    assert set(ms1m_index["val_ids"]).isdisjoint(set(ms1m_index["train_class_dirs"]))
    # 一次性把验证图读入内存，避免每次评估重复读盘造成的耗时波动
    pair_images, pair_issame = load_pair_arrays(pairs, image_size=cfg.img_size)
    logging.info("验证图已预加载: %d 张，约 %.0f MB", pair_images.shape[0],
                 pair_images.nbytes / 1024 / 1024)

    logging.info("MS1M 训练身份: %d，验证身份: %d，验证对: %d",
                 len(ms1m_index["train_class_dirs"]), len(ms1m_index["val_ids"]), len(pairs))
    logging.info("UTK 训练: %d，验证: %d", len(utk_loader.data_loader.dataset),
                 len(utk_val_loader.dataset))
    logging.info("RAF 训练: %d，验证: %d", len(raf_loader.data_loader.dataset),
                 len(raf_val_loader.dataset))

    # 模型、损失与优化
    model = build_model(cfg).to(device)
    head = MarginSoftmaxHead(
        CombinedMarginLoss(cfg.margin_s, cfg.margin_list[0], cfg.margin_list[1],
                           cfg.margin_list[2], 0),
        embedding_size=cfg.embedding_size,
        num_classes=len(ms1m_index["train_class_dirs"])).to(device)
    age_criterion = AgeLoss(total_iter=cfg.total_step, sigma=cfg.age_sigma)
    gender_criterion = torch.nn.CrossEntropyLoss(
        label_smoothing=cfg.gender_label_smoothing)
    expression_criterion = torch.nn.CrossEntropyLoss(
        label_smoothing=cfg.expression_label_smoothing)

    optimizer = build_optimizer(model, head, cfg)
    scheduler = build_scheduler(optimizer, "cosine", warmup_lr=cfg.warmup_lr,
                                min_lr=cfg.min_lr, num_steps=cfg.total_step,
                                warmup_steps=cfg.warmup_step)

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

    if args.eval_only:
        model.eval()
        metrics = evaluate_all(model, cfg, pair_images, pair_issame,
                               utk_val_loader, raf_val_loader, device)
        logging.info("评估结果: %s", metrics)
        return

    rec_iter, utk_iter, raf_iter = iter(rec_loader), iter(utk_loader), iter(raf_loader)
    last_step = start_step
    try:
        for step in range(start_step, cfg.total_step):
            last_step = step
            rec_images, rec_labels = next(rec_iter)
            utk_images, utk_ages, utk_genders = next(utk_iter)
            raf_images, raf_labels = next(raf_iter)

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

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=cfg.fp16):
                embedding, age_pred, gender_pred, expression_pred = model(images)
                rec_loss = head(embedding[:n_rec], rec_labels)
                age_loss = age_criterion(age_pred[n_rec:n_rec + n_utk], utk_ages, step)
                gender_loss = gender_criterion(gender_pred[n_rec:n_rec + n_utk], utk_genders)
                expression_loss = expression_criterion(expression_pred[n_rec + n_utk:], raf_labels)
                loss = (cfg.recognition_loss_weight * rec_loss
                        + cfg.age_loss_weight * age_loss
                        + cfg.gender_loss_weight * gender_loss
                        + cfg.expression_loss_weight * expression_loss)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_gradients(model, head, max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step_update(step)

            if step % cfg.verbose == 0 or step == cfg.total_step - 1:
                logging.info(
                    "step %d/%d loss %.4f rec %.4f age %.4f gender %.4f expr %.4f lr %.2e",
                    step, cfg.total_step, loss.item(), rec_loss.item(), age_loss.item(),
                    gender_loss.item(), expression_loss.item(),
                    scheduler.get_update_values(step)[0])

            if step > 0 and step % cfg.save_verbose == 0:
                save_checkpoint(
                    os.path.join(cfg.output, f"checkpoint_step_{step}.pt"),
                    model, head, optimizer, scheduler, step, best_score)

            is_eval_step = (step == start_step) or \
                ((step + 1) % getattr(cfg, "eval_verbose", cfg.verbose) == 0) \
                or (step == cfg.total_step - 1)
            if is_eval_step:
                model.eval()
                metrics = evaluate_all(model, cfg, pair_images, pair_issame,
                                       utk_val_loader, raf_val_loader, device)
                model.train()
                logging.info("验证 @step %d: %s", step, metrics)
                if metrics["score"] > best_score:
                    best_score = metrics["score"]
                    save_checkpoint(os.path.join(cfg.output, "best_model.pt"),
                                    model, head, optimizer, scheduler, step, best_score)
                    logging.info("保存最佳模型（score=%.4f）", best_score)
    except KeyboardInterrupt:
        logging.info("收到中断信号，保存当前状态后退出")
    finally:
        save_checkpoint(os.path.join(cfg.output, f"checkpoint_step_{last_step}.pt"),
                        model, head, optimizer, scheduler, last_step, best_score)
        logging.info("训练结束，已保存 checkpoint_step_%d.pt", last_step)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MobileNetV2 边缘端 4 任务训练")
    parser.add_argument("config", type=str, help="py 配置文件")
    parser.add_argument("--max-steps", type=int, default=None, help="覆盖总步数（冒烟测试用）")
    parser.add_argument("--resume", action="store_true", help="从最新 checkpoint 续训")
    parser.add_argument("--eval-only", action="store_true", help="只运行评估后退出")
    parser.add_argument("--device", type=str, default="cuda")
    main(parser.parse_args())
