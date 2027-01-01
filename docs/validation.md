# 数值核验与复现记录

## 软件与模型

测试环境包括 CPython 3.10.5、NumPy 1.26.4、SciPy 1.15.3、RDKit 2026.03.2 和 threadpoolctl 3.6.0。第二个环境为 CPython 3.14.3、NumPy 2.6.0、SciPy 1.18.1、RDKit 2026.09.3 和 threadpoolctl 3.8.0。两个环境运行相同的 54 项离线测试，结果均为 OK。

随包的 AIMNet2 NumPy 实现用官方 AIMNet2 member 0 CPU 结果核对 35 个固定几何，覆盖 14 个元素、不同电荷、短程截断和梯度。能量最大差小于 5×10⁻⁵ eV，力最大差小于 5×10⁻⁵ eV/Å，电荷最大差小于 3×10⁻⁶ e。权重由上游文件转换为无 pickle 的 NumPy 压缩档，脚本记录 SHA-256。

## 表值与模型

- `tests/test_reference.py` 逐条核对 107 个教材、G4 和 RC4 记录。66 条 G4 几何由原论文补充材料重建，独立复算与表值最大差 0.0562 kcal/mol。对应表格见 [verification-g4.csv](verification-g4.csv)。
- RSE Atlas 快照含 16,905 条原始记录。按连接关系、InChIKey、立体化学和开环守恒做保守筛选后，13,035 条进入查表。压缩表由 `tools/pack_atlas.py` 的固定提交和 SHA-256 生成，许可和来源见 [reference_sources.md](reference_sources.md)。
- 24 个常见单环结构强制使用 `compute`，和 Atlas 同一 AIMNet2 家族的电子能值平均绝对差 0.374 kcal/mol，中位数 0.308，最大 0.763。298 K 焓值平均绝对差 0.369，中位数 0.384，最大 0.859。这是工作流一致性检查，不能当实验准确度。
- 99 个文献结构强制使用 `compute`，88 条通过，11 条因没有合适开环切口或几何检查失败。通过项相对原表的平均绝对差为 2.369 kcal/mol，中位数 1.865，最大 18.760。单环 42/50 的平均绝对差为 1.649，多环 46/49 为 3.027。最大偏差出现在 `[2.2.2]propellane`。原表混合 G4、RC4 与零点或焓定义，不能视作同一实验基准。逐条结果见 [compare_literature.csv](compare_literature.csv)。
- 在 66 条 G4 烃结构中，62 条成功，平均绝对差 4.832，中位数 4.274，最大 12.199。这说明基团等价法和配平开环法是不同参考态，不能互相替代。
- 从 Atlas 的三至九元单环记录中按环大小各抽取 10 条，70 条结构中 67 条成功。此抽样是多元素、多官能团的工作流压力测试，不是随机代表性准确度评估。

## 复现命令

```powershell
python -m unittest discover -s tests -v
python tools/benchmark.py electronic docs/compare_electronic.csv -j 2
python tools/benchmark.py thermal docs/compare_thermal.csv -j 2
python tools/benchmark.py literature docs/compare_literature.csv -j 2
```

比较文件中的 `status`、`match`、`warnings` 和 `rdkit` 列必须一并阅读。测试不保证所有未来 RDKit 版本的规范化或立体感知结果完全相同。
