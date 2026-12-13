# AZ-001：初始化、预实验与训练

完成pilot后，使用独立的[棋力评估入口](../evaluation/README.md)对比最终模型、初始模型和随机策略；评估不更新模型，也不改变本目录训练源码的checkpoint摘要。

本目录在现有网页/MCTS 代码之外增加训练入口。默认命令只跑 smoke；完整 pilot 必须显式使用 `--mode train`。运行结果存到 `experiments/alphazero/runs/`，每次新建目录，不覆盖旧结果。课程资料保存在本地 `lesson/`。

## 规则来源与核验

训练直接运行 `vendor/chess-engine.mjs`，不是重新编写 Python 规则。它逐字节复制自本地 `codex/fairness-experiment` 分支 `b4bc15a1e31ca13c30b53dad43c45c8abc78638d` 的 `game/chess-engine.js`；来源和 SHA256 见 `vendor/provenance.json`。当前主目录的 `mcts/chess-engine.js` 没有 K 阈值，因此不能直接用作 AZ-001 的终局计分。

- 黑方先手，每次实际落子后行动方切换；只能在空格落子，不能与敌子上下左右相邻，行边界不能环绕。双方相邻的空格为废点。
- K=2 研究引擎在**任一方**无合法落点时立即终局；另一方全部合法格自动补齐，不产生额外策略样本。
- 补齐后 D=黑子数−白子数：D>2 黑胜、D=2 平局、D<2 白胜。K 只用于终局计分。
- **没有 pass**，策略头只有 N² 个动作。终局保留引擎的行动方字段，价值回传按该字段对应视角处理。
- `research/exact-20261201/reference.py` 使用“当前行动方无落点”的延迟终止表述，与研究分支的即时终止表述并非逐步相同；本实现以已有 K 阈值 JS 引擎为准，未混用二者。

## 网络和搜索

6 个输入平面依次是己方棋子、敌方棋子、己方空格禁手、敌方空格禁手、合法落点、行动方是否黑棋。废点可由棋子和邻接信息恢复，没有需要额外编码的历史或 pass 次数。

共享 5 个残差块 × 64 通道，BatchNorm/ReLU；策略头 N² logits，价值头 tanh 标量。不同棋盘尺寸分别初始化，固定 N∈{7,9,11}、K=2、WDL。当前视角获胜 +1、平局 0、失败 −1；不加入子数差奖励。损失为策略交叉熵＋价值 MSE，AdamW 使用解耦 weight decay=1e-4（不再重复加入 L2 损失）。

PUCT 的节点 W/Q 使用该节点行动方视角，父节点选择时取 −Q(child)，逐层回传反号。根节点仅在合法动作上加 Dirichlet 噪声；网络推理和训练均应用合法动作 mask。根噪声不覆盖永久先验。落子后复用子树，每步额外执行配置中的模拟次数；训练策略使用累计子节点访问分布。

经验池保存未经增强的 uint8 平面、float32 策略、布尔 mask 和 WDL；采样时对三者同步执行随机 D4 变换，不将经验池膨胀 8 倍。batch128 在数据量不足时有放回抽样，保证 smoke 可以更新。

本机先测 `parallel_games=8`，再测16、32；32局批量的 GPU 吞吐最好，因此将默认改为 **32**，用户指定的其他 pilot 参数保持不变。一个 Python 调度进程＋一个长期运行的 Node 规则进程，每次把多个独立对局的搜索叶子合并推理。当前没有多个规则 worker，也没有推理缓存。CPU 核数需求只代表此实现，不能解释为未来多进程版本的上限。默认使用 `torch_threads=1`。旧的四线程 CPU 对照配置随对应的基准运行归档。

## 配置与实验资料

| 位置 | 用途 |
|---|---|
| `alphazero/configs/az001.json` | 默认 20 轮训练配置。 |
| `analysis/local/`、`experiments/alphazero/audits/local/` | 分别保存本地实验脚本和报告、审计数据，由 Git 忽略。 |
| `experiments/alphazero/{runs,branches,milestones}/` | 保存原始训练与评估、实验分支和模型归档，包含相应运行配置，由 Git 忽略。 |

## 安装

需要 Python（本机验证使用 3.12）、Node.js，以及匹配 GPU 的 PyTorch。不要安装到其他项目环境。以下命令在仓库根目录执行：

```powershell
python -m venv .venv-az
.\.venv-az\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv-az\Scripts\python.exe -m pip install -r alphazero/requirements.txt
```

Linux 使用 `python3 -m venv .venv-az`，后续将 Python 路径替换为 `.venv-az/bin/python`。PyTorch 安装来源为 https://pytorch.org/get-started/previous-versions/ 。本机实测后的精确版本见 `requirements-local-lock.txt` 和报告；GPU 支持必须以实际前向/反向操作确认，不能只看 `nvidia-smi` 顶部的 CUDA 版本。

## 验证与性能测量

```powershell
.\.venv-az\Scripts\python.exe -m unittest discover -s alphazero/tests -v
.\.venv-az\Scripts\python.exe -m alphazero.train --mode smoke --device cuda
.\.venv-az\Scripts\python.exe -m alphazero.benchmark --suite all
# 单独比较较大的批量：
.\.venv-az\Scripts\python.exe -m alphazero.benchmark --suite selfplay --device cuda --parallel 32
.\.venv-az\Scripts\python.exe -m alphazero.benchmark --suite selfplay --device cpu --parallel 32
# GPU 梯度更新微基准每种棋盘测100次更新（另有10次预热）：
.\.venv-az\Scripts\python.exe -m alphazero.benchmark --suite micro --device cuda
```

smoke 保持 5×64 网络和 batch128，将规模降为 2 局、每步 8 次模拟、2 次梯度更新。保存完整 checkpoint，读取后核对所有参数，并验证恢复后的下一次梯度更新与原状态逐项相同。该额外更新只用于验证，不写回 checkpoint。

benchmark 保持 64 次模拟，比较 CPU 单局、CPU 8 局批量（分别1和4线程）、GPU 单局、GPU 8 局批量、GPU 16 局批量，并重复一次 GPU 8 局批量。网络在自我对弈测量过程中不更新，所有情景从相同种子重新初始化。微基准测试 N=7/9/11、推理 batch=1/8/32/128 和训练 batch128；微基准的重复开局样本仅用于测算容量与耗时，不代表学习质量。

约每秒记录一次进程树内存、整机 CPU、设备级 GPU 利用率、显存、功率、温度；另记录本训练进程树 CPU 时间和 PyTorch 显存峰值。设备级指标包含其他程序，短阶段采样可能漏峰，GPU 轮询本身也有少量开销。PyTorch reserved memory 包括缓存，不能直接当作模型需求。对弈耗时分为规则＋进程通信、编码＋网络推理及其他搜索调度。第一次加载和预热不用于正式吞吐外推。

## 初始化和后续 pilot（本次不运行完整训练）

```powershell
.\.venv-az\Scripts\python.exe -m alphazero.train --mode init --config alphazero/configs/az001.json
# 完成预实验、决定开始 pilot 后再执行：
.\.venv-az\Scripts\python.exe -m alphazero.train --mode train --config alphazero/configs/az001.json
# 从可信的本地 checkpoint 续训，输出到一个新目录：
.\.venv-az\Scripts\python.exe -m alphazero.train --mode train --config alphazero/configs/az001.json --resume PATH_TO_CHECKPOINT
```

配置保留指定的 20 轮、100 局/轮、64 次模拟/步、100 更新/轮、batch128、AdamW lr=0.001、buffer50000、c_puct=1.5、根噪声0.25、alpha0.3。附加温度为前12步 temperature=1，之后按最大访问数落子（并列随机）；全部可在 JSON 中配置。

checkpoint 包含模型、优化器、经验池、完成轮次、配置、Python/NumPy/PyTorch/CUDA RNG、规则和代码摘要。每轮边界保存一次，崩溃后恢复到最后完成轮次；不声称支持中途某一步恢复。保存采用临时文件再原子替换；恢复到新目录，保留原结果。仅允许更改设备、线程数和总轮数后恢复；代码或规则变更需显式迁移。跨设备/库版本不保证逐位一致。checkpoint 使用 Python 序列化，只读取自己生成、可信来源的文件。

实验不包含棋力评估、学习收敛证明或奇数棋盘公平性结论。进入正式研究前仍需对随机/贪心/旧 MCTS 等进行执黑执白配对评估。
