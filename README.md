# TimeXer EPF复现与三种子等权预测集成

仓库仅包含原复现实验和最终选定的三种子等权预测集成：

- 原复现：五市场×四模型×三个种子的60次主实验，NP/BE原18次消融；4次smoke单独标记。
- 集成：seed2021/2022/2023的TimeXer预测逐位置取1/3平均，复用15个成员，五市场各一组评价，新增训练0次。

保留代码、有效配置、真实指标、epoch日志和图表。**不包含实验报告或报告生成脚本。**

| 路径 | 内容 |
| --- | --- |
| `scripts/` | 数据审计、配置、训练、队列、验收、汇总和绘图 |
| `ensemble_extension/` | 所选等权预测集成代码、比较表与成员记录 |
| `published/runs/` | 78正式+4smoke的历史配置、指标、有效模型属性及日志 |
| `published/results/` | 原复现统计、原消融与论文参考对照 |
| `published/figures/` | 原复现及所选集成的36组PNG/SVG图 |
| `published/data_audit/` | 五市场历史划分、审计与训练scaler |
| `tools/` | 官方版本获取及离线数值/发布范围检查 |
| `provenance/` | 源码/输入/核心代码hash、环境及输出调整记录 |
| `artifacts/` | 独立预测附件的清单 |

结果文件：[原正式指标](published/results/raw_metrics.csv)、[原三种子统计](published/results/summary_metrics.csv)、[集成比较](ensemble_extension/results/comparison.csv)。

## 离线检查

推荐Python3.9。保存结果检查只需要NumPy：

```powershell
python -m pip install -r requirements-analysis.txt
python tools/verify_publication.py
```

无预测附件时只检查文件、配置、验证最优epoch与表格一致性。取得Release附件`prediction-evidence-v1.zip`并解压后，可实际重算82次保存预测及5组集成：

```powershell
python tools/verify_publication.py --predictions ../prediction-evidence-v1
```

此操作验证无损数组、MSE/MAE、验证选择对照、时间索引及误差恒等式，不加载模型或重新训练。

## 重新运行

官方模型来自固定提交[`76011909357972bd55a27adba2e1be994d81b327`](https://github.com/thuml/TimeXer/tree/76011909357972bd55a27adba2e1be994d81b327)。本仓库获取工具下载对应源码和官方自带EPF CSV，并应用两处无关依赖的延迟导入补丁。

先使用Python3.9创建独立环境，安装历史CUDA版torch与必要依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python tools/prepare_source.py
python scripts/check_environment.py
python scripts/audit_data.py --datasets NP PJM BE FR DE
python scripts/protocol_checks.py
python scripts/build_configs.py --suite all --seeds 2021 2022 2023
python scripts/run_queue.py --suite smoke --resume
python scripts/run_queue.py --suite main --resume
python scripts/run_queue.py --suite ablation --resume
python scripts/verify_outputs.py --expected-main 60 --expected-ablation 18
python ensemble_extension/evaluate_equal_mean.py
```

训练必须检测到实际CUDA GPU；历史使用RTX3060 Laptop 6GiB、FP32。`--resume`按完整epoch断点恢复，只跳过配置与全部产物验收一致的成功任务。跨机器、版本与驱动不保证逐位重复。

新运行生成的`source/`、`configs/`、`runs/`、`results/`和状态文件均被Git忽略，历史已发布结果保存在独立`published/`。队列只生成CSV/图表，集成入口只保存数组/指标/状态，均不生成实验报告。

`common.py`、`data.py`、`model_adapter.py`、`train.py`等12份原脚本保持字节一致。队列和集成入口只删除报告构建步骤，成员校验与数值计算保留。前后SHA见`provenance/code_files.json`。

历史SUCCESS/产物SHA引用完整旧工程中的checkpoint；发布包不含权重，不能把历史状态当作新训练已完成。保存预测附件有82份预测、7份去重真实值及7份时间索引，适合放在Release中。修改发布内容后执行`python tools/verify_publication.py --write-manifest`更新当前发布清单。

[官方来源与许可范围](THIRD_PARTY_NOTICES.md)
