# AZ-001 棋力评估

## 第20轮对战已有 K=2 MCTS

已接入研究分支的原有MCTS。建议先做 **AZ64 对 MCTS64** 的同模拟次数对照，随后按结果把MCTS增至256或1024次。默认双方每步新建树；MCTS以补齐后的K=2胜平负为目标，完整模拟到终局。

```powershell
# 先验证入口：4局主对照 + 2局空棋盘核对，共6局
.\.venv-az\Scripts\python.exe -m evaluation.az001 --run experiments/alphazero/runs/20261202-120944-train --opponents mcts --iteration 20 --pairs 2 --simulations 64 --mcts-simulations 64 --parallel 4

# 完整第一组：100个开局对，200局主评估 + 2局空棋盘核对
.\.venv-az\Scripts\python.exe -m evaluation.az001 --run experiments/alphazero/runs/20261202-120944-train --opponents mcts --iteration 20 --pairs 100 --simulations 64 --mcts-simulations 64

# 更强对手：AZ仍为64次，MCTS提高至256次
.\.venv-az\Scripts\python.exe -m evaluation.az001 --run experiments/alphazero/runs/20261202-120944-train --opponents mcts --iteration 20 --pairs 100 --simulations 64 --mcts-simulations 256
```

| 参数 | 默认/建议 | 含义 |
|---|---|---|
| `--opponents mcts` | 必须显式指定 | 只评估MCTS；不指定仍沿用随机＋初始模型 |
| `--iteration 20` | 20 | 选择checkpoint；也可改为5、10、15 |
| `--pairs 100` | 100 | 100个两手随机开局，交换双方颜色，共200局 |
| `--simulations 64` | 64 | AlphaZero每步额外模拟次数（每步新树） |
| `--mcts-simulations 64` | 64 | 传统MCTS每步模拟预算；可单独改为256、1024 |
| `--mcts-objective outcome` | outcome | 以K=2胜平负为目标；stone-difference为另一项目标对照，勿混记为同实验 |
| `--mcts-rollout-depth full` | full | 模拟到终局；也支持正整数截断深度，但不建议本轮用8步截断 |
| `--mcts-exploration 2` | 2 | 传统MCTS的UCT探索系数，不是AZ的c_puct |
| `--mcts-rollout-temperature 1.3` | 1.3 | 传统MCTS模拟阶段的启发式抽样温度 |
| `--mcts-rollout-candidates 12` | 12 | 传统MCTS模拟时最多评估的候选落点数 |
| `--mcts-visit-threshold 0.8` | 0.8 | 沿用原MCTS的访问次数候选筛选比例 |
| `--parallel 32` | 32 | 同时推进的棋局数；并非32个CPU进程 |
| `--seed 20261203` | 固定种子 | 保持它不变可在不同轮次/预算下复用同一组开局；换种子则产生新样本 |
| `--device auto` | auto | AZ自动使用GPU（不可用则CPU）；传统MCTS一直在CPU执行 |

**同模拟次数不等于同计算量，也不等于同时间预算。** AZ是神经网络引导的PUCT，传统MCTS是UCT加完整启发式随机模拟。报告分别记录决策数、实际模拟数、分组搜索总用时及摊销用时。AZ批量推理，因此摊销用时不是单局独占硬件时的落子延迟。本入口当前只支持固定模拟次数比较。

传统MCTS沿用原实现的一个特例：只剩一个合法动作时直接落子，实际模拟0次，棋谱中单独标记并在回放时核验。`full`被解析为N²=49，确保足够走到终局；若出现截断模拟，程序会报错。双方均不开启根噪声，也不跨步复用搜索树。MCTS模拟内部仍有固定种子的随机采样，这是其算法的一部分。

MCTS源码来自 `b4bc15a1e31ca13c30b53dad43c45c8abc78638d:game/ai-engine.js`，原样保存到 `evaluation/vendor/ai-engine.js`。本地规则模块仅重新导出AZ使用的同一个规则引擎，避免两套K=2规则发生漂移。来源、完整参数、随机种子和源码摘要随每次评估保存。

运行完成后打开新建结果目录中的 `report.md` 和 `summary.json`。MCTS棋谱是 `games-mcts.jsonl`，包含逐步的实际预算、终局/截断模拟数、MCTS种子及耗时。既有模型和旧评估结果均不覆盖。

## 随机策略与初始模型对照

评估程序位于独立的 `evaluation/` 目录，直接复用已有规则和PUCT。它不修改训练核心，因此不会因新增评估文件而破坏旧checkpoint严格的训练代码摘要校验。只读取可信的本地checkpoint，不建立优化器、不更新参数。

在项目根目录运行本次400局主评估（另加4局空棋盘核对）：

```powershell
.\.venv-az\Scripts\python.exe -m evaluation.az001 --run experiments/alphazero/runs/20261202-120944-train
```

默认候选为第20轮，与同一次训练保存的 `initial.pt` 及均匀随机合法落子对手比较。每个对手100个开局对，共200局；候选执黑/白各100局。两个对手共用同一组种子开局。选项：

```powershell
# 小规模入口验证：每个对手2个开局对，另加4局空盘，共12局
.\.venv-az\Scripts\python.exe -m evaluation.az001 --run experiments/alphazero/runs/20261202-120944-train --pairs 2 --simulations 8 --parallel 4
# 以后评估第10轮；保持其他协议不变
.\.venv-az\Scripts\python.exe -m evaluation.az001 --run experiments/alphazero/runs/20261202-120944-train --iteration 10
# 纯CPU运行
.\.venv-az\Scripts\python.exe -m evaluation.az001 --run experiments/alphazero/runs/20261202-120944-train --device cpu
```

固定协议：N=7、K=2，每个模型每步64次PUCT模拟；关闭根噪声，最大访问数落子（并列取最小行优先编号），每步新建树，禁止混用两个网络的搜索树。随机策略仅在合法落点中均匀采样，不使用搜索。

这里“每个模型”的访问数落子规则指AlphaZero网络；传统MCTS保留原 `robustBestChild` 的决策规则（访问数筛选后比较均值）。

模型对模型在空盘上可能重复完全相同的棋谱。因此主评估开局预先随机合法落两手，再让两个模型交换颜色对战。开局按顺序均匀合法抽样、有放回，100个抽样可能偶然重复，报告实际唯一开局数。这个协议检验给定开局分布下的棋力，不能视作空盘策略的完整证明。4局空盘核对单独列出，不合并到主统计。

得分率为 `(胜+0.5×平)/局数`。置信区间按开局对重采样，避免把一对里的两局当成独立样本。报告近似bootstrap区间及较保守的Hoeffding区间；全胜时bootstrap可能退化为[100%,100%]，不能理解为确定必胜。对照之间未做多重比较校正。

每次创建独立的 `experiments/alphazero/runs/<时间>-evaluation/`，不覆盖旧结果：

- `config.json`：模型来源、文件摘要、种子和协议。
- `openings.json`：所有配对开局。
- `games-random.jsonl`、`games-initial.jsonl`：每局完成即写入的完整棋谱、行动者、搜索预算和结果。
- `empty-board.json`：4局空盘核对。
- `resources-*.jsonl`：资源采样。
- `partial-results.json`：已完成对手的统计。续评以已保存的逐局棋谱为准。
- `summary.json`、`report.md`：只有全部对局完成、逐局重放验证通过、模型和checkpoint摘要保持不变后才写出。

## 神经网络搜索预算与断点续评

- `--simulations` 设置候选模型的每步搜索预算。`--opponent-simulations` 可单独指定初始模型或 checkpoint 对手的预算，缺省时两方相同。传统 MCTS 预算由 `--mcts-simulations` 控制。
- 默认以最小行动编号打破访问数并列。`--candidate-tie-break prior` 可让候选模型先比较策略先验，再比较行动编号。
- 评估中断后，可用原参数重新运行并追加 `--output <原输出目录> --resume-output`。续评会回放核验已有棋谱，只补齐缺少的对局，并重新执行空棋盘核对。
- 每次续评的源码摘要和资源记录保存在独立的 `resume-*/` 目录。若棋谱最后一条写入不完整，残片也保存在这次续评目录。最终统计覆盖全部对局，续评的资源记录覆盖当次运行。

测试：`.\.venv-az\Scripts\python.exe -m unittest discover -s evaluation/tests -v`。
