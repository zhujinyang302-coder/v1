# 面向城市场景的多模态目标检测

单模型 YOLO26x 训练与推理代码。输入为 5 通道：`B, G, R, infrared_gray, inverse_depth_u8`。训练侧实现 V19 配方（EQLv2、P3 small-position supervision、深度通道 cap、150 epoch）；推理侧实现固定的 scale-aware TTA 协议，输出 Top-100 提交文件。

## 仓库内容

- `train.py`：数据审计、预处理缓存校验、训练入口。默认不带参数只做审计；`--run` 才启动完整训练。
- `main.py`：推理入口，生成 `txt/*.txt`、`inference_manifest.json` 和提交 zip。
- `make_split_view.py`：从已验证缓存构建 90/10 训练/验证硬链接视图，输出 `prepared_view_a/full_data.yaml`。
- `inference_manifest.json`：一次历史推理结果的记录（checksum、协议、统计信息），不是输入配置。

## 环境要求

- Python 3.x
- PyTorch（CUDA 版）、OpenCV、NumPy、tqdm、PyYAML
- `ultralytics==8.4.134`（脚本会强制校验版本）
- CUDA GPU：训练要求至少 20 GiB 显存；推理也要求 CUDA
- 同目录模块 `mmstem.py` 与 `smallpos.py` 由 `train.py`/`main.py` 导入，但当前快照未包含，需自行补齐
- 若存在 `_vendor/` 目录，脚本会自动将其加入 `sys.path`

安装依赖示例（PyTorch 按实际 CUDA 版本安装）：

```bash
pip install ultralytics==8.4.134 opencv-python numpy tqdm pyyaml
```

脚本不会自动安装包或下载权重。

## 数据与权重

代码里的默认路径来自原机器，可通过环境变量或命令行覆盖：

| 用途 | 环境变量 | 默认相对结构 |
| --- | --- | --- |
| 训练数据 | `V21_DATA_ROOT` | `input/train/{visible,infrared,depth,labels}`，各 2000 个文件 |
| 测试数据 | `V21_TEST_ROOT` | `input/test/AIC2026_PHASE_2_1000/{visible,infrared,depth}`，各 1000 个文件 |
| 初始权重 | `V21_WEIGHTS` | `weights/yolo26x_objv1_150.pt` |

训练`--run` 使用完整 150 epoch 配方；推理要求权重文件名必须是 `last.pt` 且大小大于 100 MB。

## 训练

```bash
# 只审计输入、标签、环境与损失函数
python train.py --check-only

# 只读校验复用的 V15 预处理缓存
python train.py --prepare-only

# 数据加载器与五通道模型结构门禁，不训练
python train.py --final-check

# 构建 90/10 训练/验证视图
python make_split_view.py

# 1 epoch / 1% 数据 GPU 冒烟测试
python train.py --smoke-run

# 完整 150 epoch 训练
python train.py --run
```

常用覆盖项：`--weights`、`--project`、`--name`、`--data`、`--epochs`、`--val`、`--fusion {concat1x1,se}`、`--fusion-init {identity_rgb,average,random}`、`--smallpos-gain {0.0,0.05}`。带验证视图时可先运行 `make_split_view.py`，再使用 `--data prepared_view_a/full_data.yaml --val`。

## 推理

```bash
# 完整提交
python main.py --weights /path/to/last.pt --test-root /path/to/test --output /path/to/out

# 只检查权重与测试集配对
python main.py --weights /path/to/last.pt --test-root /path/to/test --check-only

# 前 20 张冒烟测试，不生成 zip
python main.py --weights /path/to/last.pt --test-root /path/to/test --limit 20
```

正式协议被代码固定，修改下列参数会直接报错：

- `imgsz=1280`，`conf=0.65`，`iou=0.65`
- TTA 配对与尺度配对 IoU 均为 `0.55`
- 高分辨率门限 `1600x900`，`tile_width=1200`
- 保留全局原图 + hflip；高分辨率图额外做左右两个整高切片
- 最终类别 NMS `0.65`，每图 Top-100
- `--disable-tiles` 仅允许与 `--limit` 一起用于诊断，不能用于正式提交

输出目录默认位于 `runs/infer/<时间戳>/`，包含 `txt/*.txt`、`inference_manifest.json`，以及完整运行时的 `submission_v19_smallpos_p3_g005_tiles_c0.65.zip`。

## 类别

共 12 类：`person`、`boat`、`animal`、`seat`、`sign`、`bicycle`、`car`、`ball`、`light`、`garbagecan`、`uav`、`tricycle`。

## 说明

该方法为单模型推理，不使用 ensemble；`inference_manifest.json` 中记录 `model_ensemble: false`。脚本不会在运行时安装依赖或下载权重，请提前准备数据、权重、`mmstem.py` 与 `smallpos.py`。
