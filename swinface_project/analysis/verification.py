import logging
import math
import time

import torch
import torch.distributed as dist
from torch import distributed
from torch.utils.tensorboard import SummaryWriter

from utils.utils_distributed_sampler import get_dist_info
from utils.utils_logging import AverageMeter
from .task_name import ANALYSIS_TASKS


def compute_topk_accuracy(output, target, topk=(1, 5)):
    """计算 top-k 准确率（百分比），返回张量列表

    参数:
        output: 模型输出 logits，形状 (N, C)
        target: 真实标签，形状 (N,)
        topk: 需要计算的 k 值，超过类别数时自动截断
    """
    max_k = min(max(topk), output.size(1))
    _, pred = output.topk(max_k, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    results = []
    for k in topk:
        k_clamped = min(k, output.size(1))
        correct_k = correct[:k_clamped].reshape(-1).float().sum(0, keepdim=True)
        results.append(correct_k.mul_(100.0 / target.size(0)))
    return results


def reduce_tensor(tensor):
    """跨进程求平均；单进程时直接返回原张量"""
    rank, world_size = get_dist_info()
    if world_size == 1:
        return tensor
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= world_size
    return rt


class LimitedAvgMeter(object):

    def __init__(self, max_num=10, best_mode="max"):
        self.avg = 0.0
        self.num_list = []
        self.max_num = max_num
        self.best_mode = best_mode
        self.best = 0.0 if best_mode == "max" else 100.0

    def append(self, x):
        self.num_list.append(x)
        len_list = len(self.num_list)
        if len_list > 0:
            if len_list < self.max_num:
                self.avg = sum(self.num_list) / len_list
            else:
                self.avg = sum(self.num_list[(len_list - self.max_num):len_list]) / self.max_num

        if self.best_mode == "max":
            if self.avg > self.best:
                self.best = self.avg
        elif self.best_mode == "min":
            if self.avg < self.best:
                self.best = self.avg

class CelebAVerification(object):

    def __init__(self, data_loader, summary_writer=None):
        self.rank: int = get_dist_info()[0]
        self.highest_acc_list = [0.0 for j in range(40)]
        self.highest_mean_acc = 0.0
        self.acc_list_corresponding_to_highest_mean_acc = []

        self.data_loader = data_loader
        self.summary_writer = summary_writer

        self.limited_meter = LimitedAvgMeter(best_mode="max")

    def ver_test(self, model, global_step):

        logging.info("Val on CelebA:")

        criteria = [torch.nn.CrossEntropyLoss() for j in range(40)]
        loss_meters = [AverageMeter() for j in range(40)]
        acc_meters = [AverageMeter() for j in range(40)]

        batch_time = AverageMeter()

        end = time.time()
        for idx, (images, targets) in enumerate(self.data_loader):
            img = images.cuda(non_blocking=True)

            # compute output
            analysis_outputs = model(img)

            for j in range(40):
                analysis_target = targets[j].cuda(non_blocking=True)
                analysis_loss = criteria[j](analysis_outputs[j], analysis_target)
                analysis_acc, = compute_topk_accuracy(analysis_outputs[j], analysis_target, topk=(1,))

                analysis_loss = reduce_tensor(analysis_loss)
                analysis_acc = reduce_tensor(analysis_acc)

                loss_meters[j].update(analysis_loss.item(), analysis_target.size(0))
                acc_meters[j].update(analysis_acc.item(), analysis_target.size(0))


            batch_time.update(time.time() - end)
            end = time.time()

            if idx % 10 == 0:
                memory_used = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                logging.info(
                    f'Test: [{idx}/{len(self.data_loader)}]\t'
                    f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                    f'Mem {memory_used:.0f}MB')


        for j in range(40):
            if acc_meters[j].avg > self.highest_acc_list[j]:
                self.highest_acc_list[j] = acc_meters[j].avg

        acc_list = [acc_meters[j].avg for j in range(40)]
        mean_acc = sum(acc_list) / len(acc_list)
        if mean_acc > self.highest_mean_acc:
            self.highest_mean_acc = mean_acc
            self.acc_list_corresponding_to_highest_mean_acc = acc_list.copy()

        self.limited_meter.append(mean_acc)


        if self.rank == 0:
            self.summary_writer: SummaryWriter

            for j in range(40):
                self.summary_writer.add_scalar(ANALYSIS_TASKS[j+1] + ' Val Loss', loss_meters[j].avg, global_step)

                logging.info('[%d]' % (global_step) + ANALYSIS_TASKS[j + 1] + ' Loss: %1.5f' % (loss_meters[j].avg))
                logging.info('[%d]' % (global_step) + ANALYSIS_TASKS[j + 1] + ' Accuracy: %1.5f' % (acc_meters[j].avg))
                logging.info('[%d]' % (global_step) + ANALYSIS_TASKS[j + 1] + ' Highest Accuracy: %1.5f' % (self.highest_acc_list[j]))

            logging.info('[%d]Mean Accuracy: %1.5f' % (global_step, mean_acc))
            logging.info('[%d]Max Mean Accuracy: %1.5f' % (global_step, self.highest_mean_acc))
            logging.info('[%d]10 Times Mean Accuracy: %1.5f' % (global_step, self.limited_meter.avg))
            logging.info('[%d]10 Times Max Mean Accuracy: %1.5f' % (global_step, self.limited_meter.best))


            temp = '[%d]Accs: ' % (global_step)
            for j in range(40):
                temp += "%1.5f " % self.acc_list_corresponding_to_highest_mean_acc[j]

            logging.info(temp)

    def __call__(self, num_update, model):
        #if self.rank == 0 and num_update > 0:
        model.eval()
        self.ver_test(model, num_update)
        model.train()


class FGNetVerification(object):

    def __init__(self, data_loader, summary_writer=None):
        self.rank: int = get_dist_info()[0]
        self.best_mae: float = 100.0

        self.data_loader = data_loader
        self.summary_writer = summary_writer
        self.limited_meter = LimitedAvgMeter(best_mode="min")

    def ver_test(self, model, global_step):

        logging.info("Val on FGNet:")

        error_meter = AverageMeter()
        batch_time = AverageMeter()

        end = time.time()
        for idx, (images, target) in enumerate(self.data_loader):
            img = images.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)

            age_output = model(img)

            error = torch.sum(torch.abs(age_output - target)) / target.size(0)

            error_meter.update(error.item(), target.size(0))

            batch_time.update(time.time() - end)
            end = time.time()

            if idx % 10 == 0:
                memory_used = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                logging.info(
                    f'Test: [{idx}/{len(self.data_loader)}]\t'
                    f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                    f'Error@1 {error_meter.val:.3f} ({error_meter.avg:.3f})\t'
                    f'Mem {memory_used:.0f}MB')

        if error_meter.avg < self.best_mae:
            self.best_mae = error_meter.avg

        self.limited_meter.append(error_meter.avg)

        if self.rank == 0:
            self.summary_writer: SummaryWriter
            self.summary_writer.add_scalar(tag="age", scalar_value=error_meter.avg, global_step=global_step)
    
            logging.info('[%d]Mean Age Error: %1.5f' % (global_step, error_meter.avg))
            logging.info('[%d]MAE-Best: %1.5f' % (global_step, self.best_mae))
            logging.info('[%d]10 Times Mean Age Error: %1.5f' % (global_step, self.limited_meter.avg))
            logging.info('[%d]10 Times MAE-Best: %1.5f' % (global_step, self.limited_meter.best))


    def __call__(self, num_update, model):
        #if self.rank == 0 and num_update > 0:
        model.eval()
        self.ver_test(model, num_update)
        model.train()
        
        
class LAPVerification(object):

    def __init__(self, data_loader, summary_writer=None):
        self.rank: int = get_dist_info()[0]
        self.best_mae: float = 100.0
        self.best_E_error: float = 100.0

        self.data_loader = data_loader
        self.summary_writer = summary_writer
        self.limited_meter = LimitedAvgMeter(best_mode="min")

    def ver_test(self, model, global_step):

        logging.info("Val on LAP:")

        mae_meter = AverageMeter()
        E_error_meter = AverageMeter()
        batch_time = AverageMeter()

        end = time.time()
        for idx, (images, target) in enumerate(self.data_loader):
            img = images.cuda(non_blocking=True)
            mean = target[0].cuda(non_blocking=True)
            std = target[1].cuda(non_blocking=True)

            # compute output

            age_output = model(img)

            mae = torch.sum(torch.abs(age_output - mean)) / mean.size(0)
            E_error = 1 - torch.sum(torch.exp(-(age_output-mean)**2/(2*(std**2))))/mean.size(0)


            mae_meter.update(mae.item(), mean.size(0))
            E_error_meter.update(E_error.item(), mean.size(0))

            batch_time.update(time.time() - end)
            end = time.time()

            '''
            if idx % 10 == 0:
                memory_used = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                logging.info(
                    f'Test: [{idx}/{len(self.data_loader)}]\t'
                    f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                    f'MAE@1 {mae_meter.val:.3f} ({mae_meter.avg:.3f})\t'
                    f'E error@1 {E_error_meter.val:.3f} ({E_error_meter.avg:.3f})\t'
                    f'Mem {memory_used:.0f}MB')
            '''

        if mae_meter.avg < self.best_mae:
            self.best_mae = mae_meter.avg
        if E_error_meter.avg < self.best_E_error:
            self.best_E_error = E_error_meter.avg

        self.limited_meter.append(E_error_meter.avg)

        if self.rank == 0:
            self.summary_writer: SummaryWriter
            self.summary_writer.add_scalar(tag="mae", scalar_value=mae_meter.avg, global_step=global_step)
            self.summary_writer.add_scalar(tag="E error", scalar_value=E_error_meter.avg, global_step=global_step)

            logging.info('[%d]Mean Age Error: %1.5f' % (global_step, mae_meter.avg))
            logging.info('[%d]MAE-Best: %1.5f' % (global_step, self.best_mae))
            logging.info('[%d]E Error: %1.5f' % (global_step, E_error_meter.avg))
            logging.info('[%d]E Error-Best: %1.5f' % (global_step, self.best_E_error))
            logging.info('[%d]10 Times E Error: %1.5f' % (global_step, self.limited_meter.avg))
            logging.info('[%d]10 Times E Error-Best: %1.5f' % (global_step, self.limited_meter.best))


    def __call__(self, num_update, model):
        #if self.rank == 0 and num_update > 0:
        model.eval()
        self.ver_test(model, num_update)
        model.train()



class RAFVerification(object):

    def __init__(self, data_loader, summary_writer=None):
        self.rank: int = get_dist_info()[0]
        self.highest_acc1: float = 0.0
        self.highest_acc5: float = 0.0

        self.data_loader = data_loader
        self.summary_writer = summary_writer
        self.limited_meter = LimitedAvgMeter(best_mode="max")

    def ver_test(self, model, global_step):

        logging.info("Val on RAF:")

        criterion = torch.nn.CrossEntropyLoss()

        loss_meter = AverageMeter()
        acc1_meter = AverageMeter()
        acc5_meter = AverageMeter()
        batch_time = AverageMeter()

        end = time.time()
        for idx, (images, target) in enumerate(self.data_loader):
            img = images.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)

            # compute output

            expression_output = model(img)

            loss = criterion(expression_output, target)
            acc1, acc5 = compute_topk_accuracy(expression_output, target, topk=(1, 5))

            loss = reduce_tensor(loss)
            acc1 = reduce_tensor(acc1)
            acc5 = reduce_tensor(acc5)

            loss_meter.update(loss.item(), target.size(0))
            acc1_meter.update(acc1.item(), target.size(0))
            acc5_meter.update(acc5.item(), target.size(0))

            batch_time.update(time.time() - end)
            end = time.time()

            if idx % 10 == 0:
                memory_used = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                logging.info(
                    f'Test: [{idx}/{len(self.data_loader)}]\t'
                    f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                    f'Loss {loss_meter.val:.4f} ({loss_meter.avg:.4f})\t'
                    f'Acc@1 {acc1_meter.val:.3f} ({acc1_meter.avg:.3f})\t'
                    f'Acc@5 {acc5_meter.val:.3f} ({acc5_meter.avg:.3f})\t'
                    f'Mem {memory_used:.0f}MB')

        if acc1_meter.avg > self.highest_acc1:
            self.highest_acc1 = acc1_meter.avg
        if acc5_meter.avg > self.highest_acc5:
            self.highest_acc5 = acc5_meter.avg

        self.limited_meter.append(acc1_meter.avg)
        
        if self.rank == 0:
            self.summary_writer: SummaryWriter
            self.summary_writer.add_scalar(tag="expression loss", scalar_value=loss_meter.avg, global_step=global_step)
            self.summary_writer.add_scalar(tag="expression acc1", scalar_value=acc1_meter.avg, global_step=global_step)
            self.summary_writer.add_scalar(tag="expression acc5", scalar_value=acc5_meter.avg, global_step=global_step)
    
            logging.info('[%d]Expression Loss: %1.5f' % (global_step, loss_meter.avg))
            logging.info('[%d]Expression Acc@1: %1.5f' % (global_step, acc1_meter.avg))
            logging.info('[%d]Expression Acc@1-Highest: %1.5f' % (global_step, self.highest_acc1))
            logging.info('[%d]Expression Acc@5: %1.5f' % (global_step, acc5_meter.avg))
            logging.info('[%d]Expression Acc@5-Highest: %1.5f' % (global_step, self.highest_acc5))
            logging.info('[%d]10 Times Expression Acc@1: %1.5f' % (global_step, self.limited_meter.avg))
            logging.info('[%d]10 Times Expression Acc@1-Highest: %1.5f' % (global_step, self.limited_meter.best))

    def __call__(self, num_update, model):
        #if self.rank == 0 and num_update > 0:
        model.eval()
        self.ver_test(model, num_update)
        model.train()




def _output_to_dict(output):
    """把模型的 tuple/dict 输出统一为字典，便于按任务取用"""
    if isinstance(output, dict):
        return output
    if isinstance(output, (tuple, list)) and len(output) == 4:
        return {"Recognition": output[0], "Age": output[1],
                "Gender": output[2], "Expression": output[3]}
    raise TypeError(f"无法解析模型输出类型: {type(output)}")


@torch.no_grad()
def evaluate_utk_face(model, data_loader, device="cuda"):
    """UTK-Face 验证：返回年龄 MAE（岁）与性别准确率"""
    was_training = model.training
    model.eval()
    age_abs_sum = 0.0
    gender_correct = 0
    total = 0
    for images, ages, genders in data_loader:
        images = images.to(device)
        ages = ages.to(device).float()
        genders = genders.to(device)
        outputs = _output_to_dict(model(images))
        age_pred = outputs["Age"].float()
        age_abs_sum += (age_pred - ages).abs().sum().item()
        gender_correct += (outputs["Gender"].argmax(dim=1) == genders).sum().item()
        total += images.size(0)
    if was_training:
        model.train()
    total = max(total, 1)
    return {"age_mae": age_abs_sum / total, "gender_acc": gender_correct / total}


@torch.no_grad()
def evaluate_raf(model, data_loader, device="cuda", dataset_sizes=None):
    """表情验证：返回 loss、top-1/top-5 准确率

    参数:
        data_loader: shuffle=False 的验证 DataLoader
        dataset_sizes: 可选，按顺序给出各子数据集样本数（如 [RAF, AffectNet]）。
            提供时按子数据集等权计算 `expression_acc1`/`expression_acc5`，
            避免大子数据集（AffectNet）或高占比子数据集影响 headline 指标。
            不提供时保持原来的样本加权口径。
    """
    was_training = model.training
    model.eval()
    loss_sum = 0.0
    acc1_sum = 0.0
    acc5_sum = 0.0
    total = 0

    sizes = list(dataset_sizes) if dataset_sizes else None
    boundaries = []
    per_correct1 = per_correct5 = per_total = None
    if sizes:
        cursor = 0
        for size in sizes:
            boundaries.append((cursor, cursor + size))
            cursor += size
        per_correct1 = [0.0] * len(sizes)
        per_correct5 = [0.0] * len(sizes)
        per_total = [0] * len(sizes)

    offset = 0
    for images, targets in data_loader:
        images = images.to(device)
        targets = targets.to(device)
        outputs = _output_to_dict(model(images))
        logits = outputs["Expression"]
        loss = torch.nn.functional.cross_entropy(logits, targets)
        batch = images.size(0)

        correct1 = (logits.argmax(dim=1) == targets)
        correct5 = (logits.topk(5, dim=1).indices ==
                    targets.unsqueeze(1)).any(dim=1)

        loss_sum += loss.item() * batch
        acc1_sum += correct1.sum().item()
        acc5_sum += correct5.sum().item()

        if sizes:
            batch_start, batch_end = offset, offset + batch
            for index, (ds_start, ds_end) in enumerate(boundaries):
                low = max(batch_start, ds_start)
                high = min(batch_end, ds_end)
                if low >= high:
                    continue
                local_low, local_high = low - batch_start, high - batch_start
                per_correct1[index] += correct1[local_low:local_high].sum().item()
                per_correct5[index] += correct5[local_low:local_high].sum().item()
                per_total[index] += high - low
        total += batch
        offset += batch

    if was_training:
        model.train()
    total = max(total, 1)
    result = {
        "expression_loss": loss_sum / total,
        "expression_acc1": acc1_sum / total,
        "expression_acc5": acc5_sum / total,
    }
    if sizes:
        acc1_per = [per_correct1[i] / max(per_total[i], 1)
                    for i in range(len(sizes))]
        acc5_per = [per_correct5[i] / max(per_total[i], 1)
                    for i in range(len(sizes))]
        result.update({
            "expression_acc1_per_dataset": acc1_per,
            "expression_acc5_per_dataset": acc5_per,
            "expression_dataset_sizes": sizes,
            "expression_acc1_weighted": acc1_sum / total,
            "expression_acc5_weighted": acc5_sum / total,
            # 子数据集等权：与 RAF/AffectNet 50:50 训练口径一致
            "expression_acc1": sum(acc1_per) / len(acc1_per),
            "expression_acc5": sum(acc5_per) / len(acc5_per),
        })
    return result
