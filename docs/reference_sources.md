# 环张力能参考数据与核对记录

## 使用这些数值

所有条目的单位均为 kcal/mol，计量对象为一摩尔完整分子。换算成 kJ/mol 时乘以 4.184。多环分子的参考值对应整个分子，各个环的数值不能直接相加。不同研究采用的参考态、计算方法和能量定义均会影响数值。比较一组分子时宜优先选择同一方法。

例如，教材按燃烧热法把环己烷的张力能列为 0.0 kcal/mol。Rablen 的 G4 基团等价法给出 2.1 kcal/mol，使用了不同的无张力参考态。个别 G4 数值小于零，表示给定构象相对于该方法的参考态略有稳定。原表的负值予以保留。

## 结构与立体化学

`reference.csv` 由三篇开放获取论文的 99 条计算值组成。`textbook.csv` 独立列出 8 个教材参考值。两表合计 107 条，含 100 个不同的带立体信息的规范化 SMILES。同一结构可有多条不同方法的记录。

| 字段 | 含义 |
|---|---|
| `name`、`smiles` | 英文名称与对应文献结构，SMILES 使用 RDKit 规范化 |
| `kcal_mol`、`method` | 原始数值及相应方法 |
| `citation`、`location`、`url`、`license` | 文献、原表位置、来源地址及许可 |
| `match_policy`、`notes` | 建议的结构匹配条件与必要的来源说明 |

`exact` 需与文献结构一致。`source_geometry` 表示文献给出确定的立体几何。若输入完全没有立体标签，可把文献几何作为明确标注的假设。输入已指定的立体信息必须保留。`stereo_required` 表示存在需要区分的立体构型或特定的融合方式。此时不可忽略立体化学后直接赋值。例如，顺式与反式十氢萘的 G4 数值分别为 3.8 与 1.0 kcal/mol。完全未指定顺反关系的十氢萘不能唯一选定其中一个数。

## 主要参考表

### 烃类基团等价法，66 条

Paul R. Rablen. [A Procedure for Computing Hydrocarbon Strain Energies Using Computational Group Equivalents, with Application to 66 Molecules](https://doi.org/10.3390/chemistry2020022). *Chemistry* **2020**, 2, 347–360. [正文 PDF](https://mdpi-res.com/d_attachment/chemistry/chemistry-02-00022/article_deploy/chemistry-02-00022.pdf) · [补充材料 PDF](https://mdpi-res.com/d_attachment/chemistry/chemistry-02-00022/article_deploy/chemistry-02-00022-s001.pdf)

选取表 5 中覆盖全部 66 种烃的 G4 列。计算量为 0 K 焓差，包含零点振动能。按指定构象的分子焓减去假想无张力分子的基团焓加和。以表 5 的首条数据为第 1 行。下述核对可帮助复查原表中的几个细节。

- 由补充材料 List S1 的 66 组 G4 优化坐标确定连接与立体化学。所有结构均通过 RDKit 规范 SMILES 往返校验。对十氢萘和双环[2.2.0]己烷另用两个桥头 C–H 键向量的相对方向核对顺反，对多甲基环己烷用甲基键相对于环平面的方向核对。
- 根据表 3 的 G4 基团焓、补充材料表 S1 的基团计数与 List S1 的 G4(0 K) 焓独立复算。取 1 hartree 约为 627.509474 kcal/mol。66 项与表 5 的最大绝对差为 0.0562 kcal/mol，与原表的数值舍入相符。这项核对检验数据转录与复算，不代表 G4 相对于实验的误差。
- 表 5 的首行误印为 cyclopropane。图 3、补充材料表 S1 与表 S4 以及几何文件 cp2_g4.log 均表明首行为 cyclopropene，G4 值为 54.3。第二行的 cyclopropane 对应 27.9。
- 苯价异构体 benzvalene 的图 3 与表 5 有数值出入。独立复算为 80.87，采用表 5 的 80.9。
- 甲基环己烷及多甲基衍生物采用原文列明的平伏键构象。各 SMILES 仅表示结构及其立体构型，不能单独指定椅式构象中的平伏键或直立键。

### 饱和三元环和四元环，25 条

Alicia Rey Planells, Antonio García Alcaraz, Arturo Espinosa Ferao. [Ring Strain Energies in Four-Membered Heterocycles Containing an Element of Groups 13–16](https://doi.org/10.1021/acs.inorgchem.5c04569). *Inorganic Chemistry* **2025**, 64, 24808–24817. [开放全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12728934/)

从表 1 中选取 B、C、N、O、Si、P、S、Se。主值对应四元环，括号内的值对应三元环。另从表 3 选取 5 种含两个杂原子的四元环，读取 RC4 列。结果与讨论第 IV 节第 2 段又列出四个同型反应计算值，分别为 1,2-oxaphosphetane、1,2-thiaphosphetane、环丁酮和 氮杂环丁烷-2-酮。这里使用的是原文构建加和模型时用作参考的四个计算值。采用气相同型反应，以 B3LYP-D4/def2-TZVP 优化结构，DLPNO-CCSD(T)/def2-QZVPP 计算单点能并加上零点振动能修正。

### 不饱和三元环，8 条

Alicia Rey Planells, Arturo Espinosa Ferao. [Accurate Ring Strain Energies of Unsaturated Three-Membered Heterocycles with One Group 13–16 Element](https://doi.org/10.1021/acs.inorgchem.2c00067). *Inorganic Chemistry* **2022**, 61, 6459–6468. [开放全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC9066411/)

选取表 2 中 1El 系列的 B、C、N、Si、P、S、Se 条目及 2Pn 系列的 N 条目。文中标记为拟环的物种已排除。采用 RC4 同型反应，B3LYP-D3/def2-TZVP 优化结构，DLPNO-CCSD(T)/def2-TZVPP 单点能加零点振动能修正。1H-氮杂环丙烯与 2H-氮杂环丙烯的双键位置不同，应分别识别。

以上三篇论文均按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 开放。此处选取对应数值，补充规范化 SMILES、匹配规则及核对说明。保留各行来源，`reference.csv` 按同一许可提供。

## 教材参考表

Steven Farmer, Dietmar Kennepohl, Krista Cunningham, Tim Soderberg, William Reusch, Kelly Matthews. [4.3: Stability of Cycloalkanes – Ring Strain](https://chem.libretexts.org/Bookshelves/Organic_Chemistry/Organic_Chemistry_(Morsch_et_al.)/04%3A_Organic_Compounds_-_Cycloalkanes_and_their_Stereochemistry/4.03%3A_Stability_of_Cycloalkanes_-_Ring_Strain). *Organic Chemistry (Morsch et al.)*, Chem LibreTexts. 表 1 的 Ring Strain 列。

`textbook.csv` 选取无取代单环环烷烃 n = 3–10 的教材近似值，补充规范化 SMILES 与来源信息，按原教材的 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 单独提供。原表采用的链烷烃参考燃烧热约为每摩尔 CH₂ 147.0 kcal，部分列已舍入。直接读取原表的张力能列。用其他来源的燃烧焓自行计算时，必须统一反应物与生成物的物态、温度、能量单位及无张力参考。
