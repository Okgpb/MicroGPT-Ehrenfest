# Phase 4 · Task 6 — Center-start percentage sweep

本实验基于 [共享代码 5e62c09a](https://github.com/Okgpb/MicroGPT-Ehrenfest/tree/5e62c09a66e5bf1741947619dbe21fcc525f3454)。请使用 [shared-phase2ab 分支](https://github.com/Okgpb/MicroGPT-Ehrenfest/tree/shared-phase2ab)，其中包含 Task 6 及支持自定义固定起点的 `phase3/mixtures.py`。

## 复现与恢复

在含本目录的共享仓库根目录执行。依赖见根目录 requirements.txt。实际环境为 Python 3.11.9、NumPy 2.2.6、Matplotlib 3.9.3、PyTorch 2.10.0+cu128、RTX 5070 Ti Laptop。安装时选择与本机兼容的 CUDA 版 PyTorch。

```powershell
python -m unittest tests.test_shared_integration -v
python -m unittest discover -s phase3/tests -v
python -m unittest discover -s phase2a/tests -v
python -m unittest discover -s phase2b/tests -v
python -m unittest discover -s phase4/task6/tests -v
python -m phase4.task6.run_task6 --mode smoke --device cuda
python -m phase4.task6.run_task6 --mode pilot --device cuda
python -m phase4.task6.run_task6 --mode formal --device cuda
```

同一模式下重用原命令断点续跑。进程锁防止并发写入。训练每 50 次更新保留恢复点，训练、条件分析和每个 rollout 起点以原子写入的 JSON 为完成标志。已写完成标志的任务跳过计算，结束时重新核验档案。更换设备类型会拒绝恢复。每个模型结束后汇总起点批次，模型内进度看 rollouts/start*/metrics.json。默认自动审计并输出报告。分阶段执行可用 `--stage training`、`conditional`、`rollout`，最后用默认 `all` 补全并按需加密。仅审计或重建报告可用

```powershell
python -m phase4.task6.run_task6 --mode formal --stage audit
python -m phase4.task6.run_task6 --mode formal --stage report
python -m phase4.task6.check_outputs --mode formal
```

比较数据依次查找共享仓库与其父目录中的 `phase3/results/formal`。也可在报告命令前指定 `$env:PHASE3_FORMAL = (Resolve-Path ../phase3/results/formal).Path`。读取本地原始实验目录，无写入或 Phase 3 重训。比较时检查历史审计、协议、配对种子、混合成员哈希、公共历史和检查点摘要。找不到时标记不可用。100% 的三个模型全部独立训练，因检查点配置含实验名、run_id 等，不能直接视为一致。comparison_source.json 记录数据、初始和最终权重及生成轨迹的事后比对。

## 设计与实现

- `protocol.py` 继承 Phase 3 Run。仅替换固定起点、实验身份和任务清单。Phase 3A 的正式预算和题设一致。数据生成器原先将固定分量写死为 N，现可读取 fixed_start，旧调用默认仍为 N。共享核心与架构未改。三个划分都使用相同混合设计，验证与测试按最近整数取整。成员掩码确定分量归属，Uniform 也可能取到 25。
- `run_task6.py` 调用 Phase 3 训练、条件探针、采样及归档。正式网格 13 × 3，L=C=1000，训练 1000、验证 128、测试 256。共用每起点 32 条长度 100 的历史探针。Adam 初始学习率 0.01 线性衰减，β=(0.85,0.99)，ε=1e-8。Float64，温度 1，使用完整词表的前缀查表推理。每一批含 1000 条轨迹，两个时长共享前缀。pilot 使用 0/50/100%、种子 11、24 次更新、每起点 64 条轨迹。smoke 用 N=6、中心 3、L=12。
- `phase3.parity_analysis` 选择 T=1000 最早满足联合判据的比例。平均绝对奇偶差不高于 0% 基线的五分之一，三个种子各自的绝对差、等状态权重公共历史 TV、错误下一步奇偶质量都须严格下降。基础网格完成后按首次达标区间、带符号差最大变化、绝对差最大下降、错误质量与条件 TV 最大变化区间的并集加密一轮。区间宽度超过 1 个百分点时步长 1，否则步长 0.5。加密清单冻结，T=100 另报。
- `analysis.py` 复用 Phase 3 collect、aggregated 和矩阵诊断。signed_gap 为奇数减偶数，opposite_minus_same 为相反奇偶减相同奇偶。奇偶相对固定分量定义。位置奇偶与状态奇偶之间的互信息以 bit 计。公共历史 TV 是先按历史算 TV、再逐状态平衡，矩阵展示的是平均分布。未见输入按训练 input_count=0 定义，先在每个种子内对这些状态等权，再跨有数据的种子汇总。空值表示无可评估状态或单种子无样本标准差。
- `figures.py` 调用原始 2×4 matrix_panel，保存逐模型图与公共比例的均值比较图。两个时长的四组图中，短时长加后缀。对比曲线仅用共有实测点。边界正确率为给唯一正确下一状态的预测概率。
- `reporting.py` 生成双语 Markdown 和内嵌全部图像的 HTML。每个模式位于 results/ 下独立目录，包含 experiment6 下各模型的 dataset.npz、final.pt、conditional_probabilities.npz、rollouts 轨迹与诊断。矩阵行是当前状态，列是下一状态。
- `verify.py` 用 Phase 3 独立校验函数复算数据、权重元数据、矩阵、轨迹指标和参考解，另查固定分量与加密设计。`check_outputs.py` 检查表格、统计量和 HTML 图片。结果分别存入 integrity_audit.json 和 output_audit.json。

共享核心 3 项、Phase 3 10 项、Phase 2A 18 项、Phase 2B 2 项原始回归测试通过。仅运行测试，没有执行旧实验网格。原始历史档案和本地 results 不随源码传输。
