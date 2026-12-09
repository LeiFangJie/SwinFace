"""学习率调度器测试：验证余弦 Warmup 的两端取值、单调性与状态序列化"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from lr_scheduler import build_scheduler


def main():
    """运行全部断言，任一失败即抛异常"""
    p1 = torch.nn.Parameter(torch.zeros(2))
    p2 = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([{"params": [p1], "lr": 1e-3},
                           {"params": [p2], "lr": 5e-4}], lr=0.0)
    sch = build_scheduler(opt, "cosine", warmup_lr=5e-7, min_lr=5e-6,
                          num_steps=1000, warmup_steps=100)

    lr0, lr1 = sch.get_update_values(0)
    assert abs(lr0 - 5e-7) < 1e-9, lr0            # step 0 处于 warmup 起点
    assert abs(lr1 - 2.5e-7) < 1e-9, lr1          # 参数组按各自 base 比例缩放
    w = sch.get_update_values(100)
    assert abs(w[0] - 1e-3) < 1e-9, w             # warmup 结束回到 base
    end = sch.get_update_values(1000)
    assert abs(end[0] - 5e-6) < 1e-9, end         # 结束到 min_lr
    mid = sch.get_update_values(550)[0]
    assert 5e-6 < mid < 1e-3 and mid < w[0], mid

    sd = sch.state_dict()
    sch2 = build_scheduler(torch.optim.SGD([{"params": [p1], "lr": 1e-3}], lr=0.0),
                           "cosine", warmup_lr=5e-7, min_lr=5e-6,
                           num_steps=1000, warmup_steps=100)
    sch2.load_state_dict(sd)
    assert abs(sch2.get_update_values(300)[0] - sch.get_update_values(300)[0]) < 1e-12

    sch.step_update(50)
    assert abs(opt.param_groups[0]["lr"] - sch.get_update_values(50)[0]) < 1e-12

    try:
        build_scheduler(opt, "step", warmup_lr=5e-7, min_lr=5e-6,
                        num_steps=1000, warmup_steps=100)
    except ValueError:
        pass
    else:
        raise AssertionError("非 cosine 调度器应抛出 ValueError")

    print("PASS")


if __name__ == "__main__":
    main()
