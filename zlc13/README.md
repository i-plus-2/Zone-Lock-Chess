# 封域棋 13×13 训练包

在仓库根目录（与 `zlc13/` 同级）运行以下命令。训练程序会自行生成棋谱，无需下载数据或启动网页服务。

## 先用 CPU 跑通

建议使用 Python 3.13 的独立环境。已有 PyTorch 和 NumPy 可跳过安装。

```bash
python -m pip install -r zlc13/requirements.txt
python -m zlc13.train --smoke --device cpu
```

这会下 2 盘自博弈，每手最多模拟 2 次，训练 1 轮。看到 `r1` 和 `mean_loss`，且生成 `experiments/swing/smoke/r1/net.pt` 即为成功。

## 正式训练

建议使用 NVIDIA GPU 和支持 CUDA 的 PyTorch。原训练环境为 Windows、Python 3.13.11、PyTorch 2.10.0+cu128、NumPy 2.4.4。可用以下命令检查 GPU 是否可用。

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

先跑一轮正式训练。若未检测到 CUDA，程序会使用 CPU，速度较慢。

```bash
python -m zlc13.train --until 1
```

从第 29 轮起需要 C++ 残局求解器。确保命令行能找到支持 C++17 的 `g++`（Windows 可用 MinGW-w64），再编译一次并继续训练到第 84 轮。

```bash
python -m zlc13.native
python -m zlc13.train --until 84
```

正式训练结果保存在 `experiments/swing/train/`。中断后重复训练命令即可跳过已完成的轮次。另开一次训练可指定 `--output experiments/swing/run2`。

## 模型和参数

- `zlc13/train.py` 中的 `STAGES` 列出各阶段的随机种子、模拟次数、学习率和残局求解阈值。每轮新生成 100 盘，84 轮共 8,400 盘。每手最多模拟 64、96、128 次，分别对应第 1–28、29–60、61–84 轮。使用 AdamW，批量大小 64，每轮样本训练 3 遍。
- `zlc13/model.py` 定义网络。主干包含 6 个 64 通道残差块，图网络执行 5 轮消息传递。策略头输出 169 个落点的分数。第 21 轮切换到 Swing，第 53 轮起直接训练价值头预测此后的净封点数分布。标签计算见 `zlc13/samples.py`。
- `zlc13/training.csv` 是原训练记录，含第 20 轮后的一次预热。预热复用此前 5 轮的棋谱。
- `zlc13/avg8.pt` 是网页发布模型对应的 PyTorch 平均权重。正式训练从随机初始化开始，完成后将第 77–84 轮的平均权重写入 `experiments/swing/train/avg8.pt`。GPU 运算和自博弈采样可能导致重训结果与发布权重不同。
