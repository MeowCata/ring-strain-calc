# Ringstrain · SMILES 环张力能计算器

从一个有机分子的 SMILES 查阅环张力数据，或在本机计算配平开环反应的能量差。支持 Python、命令行和 UTF-8 CSV。每条结果同时给出 **kcal/mol** 和 **kJ/mol**，均按一摩尔完整分子计。

选方法时先确定用途。

- **查常见分子**用默认 `auto`。优先返回有出处的参考值，未收录时尝试结构计算。不同来源的参考态和温度可能不同。
- **比较一组类似物**用 `--method compute`。所有可计算的环系在同一个势能模型下求气相电子能差。再核对参考反应、构型和提示，尤其是多环和含杂原子的分子。
- **只查已有记录**用 `--method lookup`。用 `--references` 列出同一结构的不同表值及出处。

## 先运行一条

在含有本文件和 `ringstrain` 文件夹的目录中打开终端。已安装依赖时直接运行下面的命令。

```powershell
python -m ringstrain "C1CC1" "C1CCCCC1" "C1CO1"
```

| 分子 | SMILES | kcal/mol | kJ/mol | 默认来源 |
|---|---|---:|---:|---|
| 环丙烷 | `C1CC1` | 27.60 | 115.48 | 教材燃烧热 |
| 环己烷 | `C1CCCCC1` | 0.00 | 0.00 | 教材燃烧热 |
| 环氧乙烷 | `C1CO1` | 26.55 | 111.09 | RC4 计算值 |
| 降冰片烷 | `C1CC2CCC1C2` | 16.40 | 68.62 | G4 文献几何 |
| 螺[2.2]戊烷 | `C1CC12CC2` | 63.40 | 265.27 | G4 计算值 |

`1 kcal = 4.184 kJ`。表中小数位用于展示与换算，不能据此推断预测精度。默认方法返回的来源可在每条结果中查看。

### 安装或换电脑

需要 Python 3.10 或更高版本，建议使用 64 位 Python。运行需要 RDKit、NumPy、SciPy、threadpoolctl。所有模型参数和参考表随包提供，安装好依赖即可在 CPU 上离线计算。SMILES 不会上传。

- 在源码目录中使用时，缺少依赖可运行 `python -m pip install -r requirements.txt`。
- 需要在其他目录导入时，可在本目录执行 `python -m pip install .`。也可以在 wheel 所在目录执行 `python -m pip install ringstrain_smiles-1.0.0-py3-none-any.whl`。安装后可直接用 `ringstrain` 命令。
- 使用全新环境时，首次安装依赖可能需要联网。若要复现随附示例所用的 Python 3.10 版本组合，可使用 `python -m pip install -r requirements.txt -c constraints-310.txt`。

在 Windows 上想把依赖单独装进虚拟环境时，可在项目目录运行以下命令。无需执行 PowerShell 激活脚本。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ringstrain "C1CC1"
```

下文使用虚拟环境时，将 `python` 换成对应的解释器路径即可。

## 批量 CSV

例子见 [常见分子](examples/molecules.csv)、[同一方法比较](examples/series.csv) 和 [含失败记录的文件](examples/edge_cases.csv)。文件使用逗号分隔、UTF-8 编码，可带 BOM，第一行须为表头。每个单元格放一个分子，名称、样品编号和备注分别放在其他列。

```csv
id,name,smiles
01,环丙烷,C1CC1
02,甲基环丙烷,CC1CC1
03,环氧乙烷,C1CO1
04,反式十氢萘,C1CC[C@H]2CCCC[C@@H]2C1
05,降冰片烷,C1CC2CCC1C2
06,螺[2.2]戊烷,C1CC12CC2
```

```powershell
python -m ringstrain -i examples/molecules.csv -o results.csv
python -m ringstrain -i examples/series.csv -o comparison.csv --method compute --jobs 2 --details --progress
python -m ringstrain.report comparison.csv -o comparison.html
```

- 默认寻找 `smiles` 列，忽略列名的大小写与两端空白。其他列名可指定 `--column 结构`。省略 `-o` 时，`input.csv` 会生成 `input.rse.csv`。
- 原有列和记录顺序保留，追加 `rse_` 开头的结果列。输出带 UTF-8 BOM。若需要保留前导零，请在电子表格软件中将编号列按文本导入。对来源不明的 CSV，建议把原始列都按文本导入，避免表格软件执行其中的公式。
- 输出文件已存在时默认停止。显式传入 `--force` 才会替换输出，始终拒绝覆盖输入。表头重复、列数不一致或编码错误会中止写入。单条无效 SMILES 会留下错误原因，后续记录照常处理。
- `--jobs 2` 表示两个本地进程，默认为 1。长任务可用 `--progress` 观察进度。`--details` 将完整反应、能量和构象统计写入 `rse_details` JSON 列，文件较大。
- 可选 HTML 报告支持筛选环系、检索、切换单位和查看结构。不同方法混在一起时禁用能量排序。用 `--details` 生成的开环计算结果会在结构上标出切口。报告可离线打开，需启用本地 JavaScript。较大数据集建议直接处理 CSV，或先选取部分结果生成报告。

命令行退出码为 `0` 时全部成功，`1` 表示有记录没有数值，CSV 模式下已保存其余结果。`2` 表示参数或文件错误，`130` 表示计算被手动中断。

## Python 调用

```python
from ringstrain import calculate, calculate_many, references

r = calculate("C1CC1").require()
print(r.kcal_mol, r.kj_mol, r.method)  # 27.6, 约 115.4784, textbook

r = calculate("CC1CC1", method="compute").require()
print(r.equation, r.kcal_mol, r.warnings)

for row in calculate_many(["C1CC12CC2", "C1CC", "CCCC"]):
    if row.ok:
        print(row.smiles, row.kcal_mol, row.method)
    else:
        print(row.smiles, row.status, row.error)

for ref in references("C1CCCCC1"):
    print(ref.method, ref.quantity, ref.kcal_mol, ref.url)
```

`calculate` 返回 `Result`。使用 `r.ok` 判断有无数值，合法数值可为零或负数。失败时能量为 `None`，`r.require()` 可主动抛出 `ValueError`。`r.as_dict()` 可直接交给 `json.dumps`。`calculate_many` 按输入顺序逐条返回结果，适合生成器或较长的列表。`references` 只查资料，合法输入无匹配时返回空元组，无效输入抛出 `ValueError`。

```python
from ringstrain import batch_csv
from ringstrain.report import render_report

if __name__ == "__main__":
    summary = batch_csv(
        "examples/series.csv",
        "my_results.csv",
        method="compute",
        jobs=2,
        include_details=True,
    )
    print(summary.total, summary.successful, summary.failed, summary.counts)
    render_report(summary.output, "my_report.html")
```

Windows 多进程脚本请保留上面的 `if __name__ == "__main__"`。交互式笔记本建议用默认 `jobs=1`。可运行 `python examples/python_api.py` 试用[完整例子](examples/python_api.py)，该示例的临时 CSV 会自动清理。

## 如何解读结果

| Python 字段 | 含义，CSV 列名前加 `rse_` |
|---|---|
| `kcal_mol`、`kj_mol` | 每摩尔完整分子的环张力值。多环按整个分子计算 |
| `status`、`error`、`warnings` | 结果状态、失败原因和需复核的假设 |
| `method`、`quantity`、`match` | 实际方法、物理量、查表匹配方式或所选断键的类型 |
| `canonical_smiles`、`resolved_smiles` | 规范化输入与计算实际采用的构型 |
| `cycle_rank`、`aromatic_rank` | 独立环数及其中的芳香环子图独立环数 |
| `ring_sizes`、`ring_types` | RDKit 的环大小列表和拓扑标签。标签可重叠 |
| `range_kind`、`low_kcal_mol`、`high_kcal_mol` | 范围的来源与端点，也提供 `low_kj_mol`、`high_kj_mol` |
| `equation`、`reference`、`source` | 参考反应或计算式、数据或模型名称、出处链接 |
| `details` | 表格记录或计算分项。命令行和 CSV 需加 `--details` |

**范围的含义**取决于 `range_kind`。`opening_candidates` 是本次成功计算的不同开环反应的最小至最大值。`known_isomers` 是同一 G4 表中已收录异构体的范围。两者都不能当作预测置信区间。只有一个可用值时范围留空，不能据此认定误差为零。

**立体化学**会影响结果。例子 `C1CCC2CCCCC2C1` 没有指定十氢萘的顺反。默认列出已收录的 1.0–3.8 kcal/mol，并标明采用较低张力的已知构型。已指定立体化学的输入将分别匹配。希望避免程序代选时使用 `--strict-stereo` 或 `strict_stereo=True`。

```powershell
python -m ringstrain "C1CCC2CCCCC2C1" --references
python -m ringstrain "C1CC[C@H]2CCCC[C@@H]2C1" "C1CC[C@H]2CCCC[C@H]2C1" --strict-stereo
python -m ringstrain "CC1CC1" --method compute --details --json
python -m ringstrain "C1CO1" --method enthalpy --search thorough --seed 517
python -m ringstrain --help
```

状态 `ok` 和 `no_ring` 有数值。`invalid` 表示输入错误，`unsupported` 表示超出方法范围，`not_found` 表示所选表没有可用记录，`ambiguous` 表示严格模式下构型不完整，`failed` 表示几何检查或计算失败。失败项的数值列留空。

## 方法与适用边界

| `--method` | 用途 |
|---|---|
| `auto` | 依次匹配 `textbook`、`g4`、`rc4`、`atlas`。未命中时尝试 `compute`，找不到合适切口的烃可再尝试 `groups` |
| `lookup` | 仅按上述顺序查表 |
| `textbook`、`g4`、`rc4` | 仅使用一种指定来源。教材燃烧热、G4 基团等价法或 RC4 同型反应 |
| `atlas`、`atlas-e` | RSE Atlas 中通过结构筛选的单环计算焓或电子能差 |
| `compute` | AIMNet2 配平开环电子能差。可处理许多取代环、杂环、稠环、桥环和螺环 |
| `enthalpy` | 同类开环反应的 298.15 K 气相焓差，含零点能和振动分析，耗时更长 |
| `groups`、`fragment` | 研究替代参考态。前者仅适用于基团库覆盖的中性烃，后者将更多环中单键拆成片段 |

结构计算可用 `--search fast` 做初筛，默认 `standard`。大环、柔性侧链和能量相近的分子建议用 `thorough` 并更换 `--seed` 复核。默认种子为 23063。查表结果不随搜索参数改变。

- 输入限单个连通、含碳、闭壳层的有机分子，最多 64 个重原子，净电荷为 0 或 ±1。三维计算的每个物种含氢至多 160 个原子。元素范围见[方法说明](docs/methods.md)。
- 多片段盐、同位素、自由基、金属配合物、纯芳香环及不能可靠保留的小环反式双键不报告估算值。混合芳香与非芳香环时，开环方法保留芳香骨架。合法无环分子只将环张力项记为 0。
- 开环参考物的位阻、氢键、共轭与构象会改变结果。**复杂笼状烃可能偏差很大**。在随附 99 条文献记录的强制开环检查中，88 条获得结果，与原表平均绝对差为 2.37 kcal/mol，最大为 18.76 kcal/mol。两边采用的能量定义不同。此检查不能给出未知分子相对于实验的误差上界。
- 环张力不能单独预测反应速率、活化能、溶液自由能或化学稳定性。需要定量结论时，应先固定立体构型和参考反应，再做更高水平热化学复核。

## 进一步核对

[方法、公式与警告](docs/methods.md) · [数值核验与逐条对照](docs/validation.md) · [表值来源与构型核对](docs/reference_sources.md) · [第三方许可](NOTICE.md)

从源码目录运行 `python -m unittest discover -s tests -v` 可执行离线测试。示例输出见 [默认方法 CSV](examples/molecules.results.csv)、[统一开环计算 CSV](examples/series.results.csv) 和 [错误处理 CSV](examples/edge_cases.results.csv)。
