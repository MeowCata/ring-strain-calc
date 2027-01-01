"""运行 python examples/python_api.py，或将示例函数复制到自己的项目中。"""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
if __package__ in (None, "") and (HERE.parent / "ringstrain").is_dir():
    sys.path.insert(0, str(HERE.parent))

from ringstrain import batch_csv, calculate, calculate_many, references


def main():
    # 单条计算。require() 在遇到无效输入时抛出 ValueError。
    r = calculate("C1CC1").require()
    print(f"环丙烷  {r.kcal_mol:.2f} kcal/mol  {r.kj_mol:.2f} kJ/mol  {r.method}")

    # 强制开环计算，保留参考反应。用 r.ok 判断是否有值，零与负数也是有效结果。
    r = calculate("CC1CC1", method="compute").require()
    print(f"甲基环丙烷  {r.kcal_mol:.2f} kcal/mol  {r.equation}")
    print("提示", *r.warnings)

    # 同一结构可以有多个参考值，分别列出来源与物理量。
    for record in references("C1CCCCC1"):
        print(f"环己烷  {record.method:9s}  {record.kcal_mol:7.3f} kcal/mol  {record.quantity}")

    # 批量计算保持输入顺序。故意保留一条闭环编号错误的 SMILES。
    smiles = ["C1CO1", "C1CC", "C1CC2CCC1C2", "C1CC12CC2", "CCCC"]
    for row in calculate_many(smiles):
        if row.ok:
            print(f"{row.smiles:12s}  {row.kcal_mol:7.2f} kcal/mol  {row.method}")
        else:
            print(f"{row.smiles:12s}  {row.status}  {row.error}")

    # 演示用临时文件，每次运行都安全。若要保留结果，可直接把输出改为 "my_results.csv"。
    with TemporaryDirectory() as folder:
        summary = batch_csv(HERE / "molecules.csv", Path(folder) / "results.csv", jobs=2)
        print(f"CSV 示例共 {summary.total} 行，得到数值 {summary.successful} 行。")
        print("各方法用量", summary.methods)


if __name__ == "__main__":
    main()
