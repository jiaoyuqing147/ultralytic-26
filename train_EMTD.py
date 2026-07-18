import warnings
warnings.filterwarnings('ignore')

import random
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import model_info

# ✅ 设置随机种子与确定性选项
def set_seed(seed=42):
    print(f"🔒 Setting seed = {seed} for full reproducibility")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    torch.set_num_threads(8)  # 控制 CPU 线程数

# ✅ 设置多线程加载数据时每个 worker 的随机种子（可选）
def seed_worker(worker_id):
    worker_seed = 42 + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)

# ✅ 主函数入口
if __name__ == '__main__':
    set_seed(42)

    # ✅ 选择 YOLO26 模型结构（自定义 yaml）
    # 方式1：直接加载结构文件
    model = YOLO(r'ultralytics/cfg/models/26/yolo26.yaml')

    # 如果你想直接加载 nano 版本预训练权重，可以改成：
    # model = YOLO('yolo26n.pt')

    # ✅ 输出模型结构和 GFLOPs
    model_info(model.model, verbose=True, imgsz=640)

    # ✅ 启动训练
    model.train(
        data='ultralytics/cfg/datasets/EMTD_66.yaml',  # 改成你的数据集 yaml
        task='detect',
        imgsz=640,
        epochs=100,
        batch=24,
        workers=6,
        device='cuda',      # 'cpu' 或 'cuda'
        cache='ram',        # 数据缓存到内存
        optimizer='SGD',
        resume=False,
        amp=True,
        project='runsYOGA/26',
        name='exp',

        # ✅ 数据增强与训练稳定性
        single_cls=False,
        close_mosaic=9999,
        mosaic=0.0,
        mixup=0.0,

        # ✅ 学习率与优化器设置（按需打开）
        # lr0=0.000625,      # 可按 batch 大小调整
        # weight_decay=0.0002,
        # momentum=0.9,
        # warmup_epochs=2,
        # cos_lr=True,

        # ✅ 复现关键参数
        seed=42,
        deterministic=True,
        # worker_init_fn=seed_worker,   # 某些版本可能不支持直接传这个
        # persistent_workers=False,
        # shuffle=True,
    )