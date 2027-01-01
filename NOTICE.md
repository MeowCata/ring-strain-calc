# 第三方数据与模型声明

本项目原创 Python 代码按根目录 LICENSE 采用 MIT 许可。

随包的 AIMNet2 wB97M-D3 member 0 权重转换自 Roman Zubatyuk 的官方发布，原始模型和相关实现按 MIT 许可提供。许可全文见 ringstrain/data/AIMNet2-LICENSE.txt。模型论文为 Zubatyuk et al., Digital Discovery 2025，DOI https://doi.org/10.1039/D4SC08572H。

随包的 RSE Atlas 快照来自 Isayev Lab，按 MIT 许可提供，全文见 ringstrain/data/RSE-Atlas-LICENSE.txt。数据论文为 Liu et al., JACS Au 2025，DOI https://doi.org/10.1021/jacsau.5c00667。

reference.csv 选取的 G4 和 RC4 论文均按 CC BY 4.0 开放，教材表按 CC BY-SA 4.0 开放。具体条目、链接、选取范围和来源说明见 docs/reference_sources.md。本项目只重新整理表值、规范化 SMILES 和出处，不把第三方代码复制进来。

RDKit、NumPy、SciPy 和 threadpoolctl 是运行时依赖，各自遵循其上游许可。它们不随本源码复制。发布包只包含本项目代码、随包数据和上述许可文件。
