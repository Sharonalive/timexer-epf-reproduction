# 官方来源与许可范围

TimeXer架构及四个full模型由官方代码提供，本项目实现数据审计、训练组织、严格验收和预测层集成，不声称自行发明官方网络或等权平均方法。

- 论文：Wang等，*TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables*，NeurIPS 2024。
- 官方仓库：[thuml/TimeXer](https://github.com/thuml/TimeXer)。
- 固定提交：`76011909357972bd55a27adba2e1be994d81b327`。
- `patches/source_diff.patch`仅包含两处无关依赖延迟导入，适用于上述版本。

固定官方提交的根目录未发现单独LICENSE文件，本次没有替官方源码、数据或仓库所有者指定MIT/Apache等开放许可。官方源码与原始EPF CSV通过获取工具获得，不重复放入此仓库。Python依赖使用各自项目的分发渠道与许可。

结果表将论文参考与本项目实测值分列。三种子预测平均属于成熟集成思想的工程应用；成员checkpoint按验证MSE选择，不按测试表现筛选或拟合权重。
