"""Optional offline viewer for the calculator's CSV output.

Run with python -m ringstrain.report results.csv. No web server or online
assets are required. Use --details during calculation to highlight cut bonds.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

from rdkit import Chem, rdBase
from rdkit.Chem.Draw import rdMolDraw2D

from .cli import _LABELS, _RING


def _drawing(smiles, cuts):
    if not smiles or len(smiles) > 4096:
        return "", False
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() > 180:
            return "", False
        marked = []
        for pair in cuts:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not all(type(i) is int and 0 <= i < mol.GetNumAtoms() for i in pair)
            ):
                continue
            bond = mol.GetBondBetweenAtoms(*pair)
            if bond is not None and bond.IsInRing():
                marked.append(bond.GetIdx())
        canvas = rdMolDraw2D.MolDraw2DSVG(380, 200)
        opt = canvas.drawOptions()
        opt.clearBackground = False
        opt.padding = 0.155
        opt.bondLineWidth = 3.0
        opt.maxFontSize = 30
        opt.fixedBondLength = 76
        opt.highlightBondWidthMultiplier = 6
        opt.updateAtomPalette(
            {
                6: (0.065, 0.194, 0.19),
                7: (0.09, 0.32, 0.74),
                8: (0.78, 0.2, 0.14),
                16: (0.65, 0.38, 0.025),
            }
        )
        canvas.DrawMolecule(
            mol,
            highlightAtoms=[],
            highlightBonds=marked,
            highlightBondColors={idx: (1.0, 0.69, 0.30) for idx in marked},
        )
        canvas.FinishDrawing()
        # SVG is shown as an image, never injected as executable markup.
        image = base64.b64encode(canvas.GetDrawingText().encode("utf8")).decode("ascii")
        return "data:image/svg+xml;base64," + image, bool(marked)


def _number(value):
    if not value:
        return None
    n = float(value)
    if not math.isfinite(n):
        raise ValueError("结果文件含非有限数值。")
    return n


def _read(path, column, smiles_column):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        fields = {k.strip().casefold(): k for k in (reader.fieldnames or [])}
        required = {"rse_status", "rse_kcal_mol", "rse_method", "rse_canonical_smiles", "rse_formula"}
        if not required.issubset(fields):
            raise ValueError("请选择 ringstrain 生成的结果 CSV，原始 SMILES 文件请先运行计算。")
        if len(fields) != len(reader.fieldnames) or "" in fields:
            raise ValueError("结果 CSV 含空列名或重复列名。")

        def optional_column(arg, defaults):
            if arg is None:
                return next((fields[k] for k in defaults if k in fields), None)
            if not isinstance(arg, str) or arg.strip().casefold() not in fields:
                raise ValueError(f"指定的列 {arg!r} 不在文件中。")
            return fields[arg.strip().casefold()]

        label = optional_column(column, ("name", "名称", "分子", "描述", "id"))
        original = optional_column(smiles_column, ("smiles", "结构"))
        for index, row in enumerate(reader, 1):
            if None in row or None in row.values():
                raise ValueError(f"第 {reader.line_num} 行与表头列数不一致。")
            info = {k[4:]: row[v] for k, v in fields.items() if k.startswith("rse_")}
            canonical = info.get("canonical_smiles", "")
            smi = info.get("resolved_smiles") or canonical
            raw = row.get(original, "") or canonical
            name = (row.get(label, "") if label else "").strip()
            details = json.loads(info.get("details", "") or "{}")
            cuts = details.get("cuts", []) if isinstance(details, dict) else []
            try:
                drawing, marked = _drawing(smi, cuts if isinstance(cuts, list) else [])
            except (RuntimeError, ValueError):
                drawing, marked = "", False
            method = info.get("method")
            types = info.get("ring_types", "").split(" | ")
            source = info.get("source", "")
            url = urlsplit(source)
            if url.scheme != "https" or url.netloc not in ("doi.org", "chem.libretexts.org"):
                source = ""
            yield {
                "index": index,
                "name": name or raw or smi or f"第 {index} 行",
                "smiles": smi or raw,
                "original": raw,
                "assumed": bool(smi and smi != canonical),
                "formula": info.get("formula", ""),
                "method": _LABELS.get(method, method or "未得到数值"),
                "value": _number(info.get("kcal_mol")),
                "status": info.get("status"),
                "types": [_RING[t] for t in types if t in _RING],
                "low": _number(info.get("low_kcal_mol")),
                "high": _number(info.get("high_kcal_mol")),
                "kind": info.get("range_kind", ""),
                "equation": info.get("equation", ""),
                "ref": info.get("reference", ""),
                "url": source,
                "image": drawing,
                "marked": marked,
                "notes": info.get("warnings", ""),
                "error": info.get("error", ""),
            }


def render_report(
    input_path, output_path=None, *, name_column=None, smiles_column=None, overwrite=False
) -> Path:
    """Make an interactive, fully self-contained report of a results CSV."""
    if type(overwrite) is not bool:
        raise ValueError("overwrite 必须为布尔值。")
    source = Path(input_path).absolute()
    dest = Path(output_path).absolute() if output_path else source.with_suffix(".html")
    if source.resolve() == dest.resolve() or (dest.exists() and source.samefile(dest)):
        raise ValueError("不允许覆盖输入文件。")
    if dest.suffix.lower() not in (".html", ".htm"):
        raise ValueError("报告文件请使用 .html 扩展名。")
    if dest.exists() and not overwrite:
        raise FileExistsError(f"文件已存在，请使用不同的输出路径或 --force。{dest}")
    template = Path(__file__).with_name("data").joinpath("report.html").read_text(encoding="utf8")
    start, end = template.split("<!--MOLECULE_DATA-->")
    temp = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf8",
            newline="",
            dir=dest.parent,
            prefix=".rse-view-",
            suffix=".tmp",
            delete=False,
        ) as f:
            temp = Path(f.name)
            f.write(start)
            count = 0
            for count, row in enumerate(_read(source, name_column, smiles_column), 1):
                if count > 1:
                    f.write(",\n")
                payload = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                f.write(payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026"))
            if count == 0:
                raise ValueError("结果 CSV 没有数据行。")
            f.write(end)
        if overwrite:
            os.replace(temp, dest)
        elif os.name == "nt":
            os.rename(temp, dest)
        else:
            os.link(temp, dest)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return dest


def main(argv=None):
    if argv is None:
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf8", errors="backslashreplace")
    p = argparse.ArgumentParser(
        prog="python -m ringstrain.report",
        description="从结果 CSV 生成离线结构报告。计算时加 --details 可标出开环位置。",
    )
    p.add_argument("csv", help="计算结果 CSV")
    p.add_argument("-o", "--output", help="输出 HTML 文件")
    p.add_argument("--name-column", help="名称列，可省略")
    p.add_argument("--column", help="原始 SMILES 列名，默认自动识别 smiles 或 结构")
    p.add_argument("--force", action="store_true", help="允许替换已有 HTML 报告")
    args = p.parse_args(argv)
    try:
        result = render_report(
            args.csv,
            args.output,
            name_column=args.name_column,
            smiles_column=args.column,
            overwrite=args.force,
        )
        print(f"已生成离线报告  {result}")
        return 0
    except (ValueError, OSError, csv.Error) as exc:
        print(f"无法生成报告。{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
