"""Chinese-language command-line interface for the ring strain calculator."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from . import __version__
from .batch import batch_csv
from .core import DEFAULT_SEED, METHODS, SEARCHES, calculate_many
from .reference import references

_LABELS = {
    "textbook": "教材燃烧热",
    "g4": "G4 基团等价法",
    "rc4": "RC4 同型反应",
    "atlas": "RSE Atlas 计算焓",
    "atlas-e": "RSE Atlas 电子能",
    "compute": "AIMNet2 开环估算",
    "fragment": "AIMNet2 片段估算",
    "enthalpy": "AIMNet2 开环焓差",
    "groups": "AIMNet2 基团估算",
    "acyclic": "无环",
}
_RING = {
    "monocyclic": "单环",
    "polycyclic": "多环",
    "heterocyclic": "杂环",
    "spiro": "螺环",
    "fused": "稠环",
    "bridged": "桥环",
    "substituted": "带环外原子",
    "aromatic": "含芳香环",
    "separate_rings": "分离环系",
}
_EXAMPLES = r"""常用示例
  python -m ringstrain "C1CC1" "C1CO1"
  python -m ringstrain "CC1CC1" --method compute --details
  python -m ringstrain "C1CCCCC1" --references
  python -m ringstrain -i examples/molecules.csv -o results.csv --jobs 2
  python -m ringstrain -i input.csv --column 结构 --method compute

auto 依次查教材、G4、RC4、Atlas 焓，未命中时尝试计算。
lookup 仅查表。compute 全部按开环电子能差计算，便于比较同系列结构。
enthalpy 加做振动分析，计算 298.15 K 的气相开环焓差，耗时较长。
fragment 和 groups 用于研究不同参考态。单一数据源可选
textbook、g4、rc4、atlas 和 atlas-e。不同方法的能量不能直接混作一列来排序。
"""


def _parser():
    p = argparse.ArgumentParser(
        prog="ringstrain",
        description="从 SMILES 计算环张力能，单位为 kcal/mol 和 kJ/mol。",
        epilog=_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
        add_help=False,
    )
    p.add_argument("-h", "--help", action="help", help="显示本页帮助")
    p.add_argument("--version", action="version", version="%(prog)s " + __version__, help="显示版本")
    p.add_argument("smiles", metavar="SMILES", nargs="*", help="一个或多个 SMILES，建议分别加双引号")
    p.add_argument("-i", "--input", metavar="CSV", help="UTF-8 CSV 输入文件")
    p.add_argument("-o", "--output", metavar="CSV", help="输出 CSV，默认在输入文件名后加 .rse.csv")
    p.add_argument(
        "--column", metavar="NAME", default="smiles", help="SMILES 列名，默认 smiles，忽略大小写"
    )
    p.add_argument(
        "-m", "--method", choices=METHODS, metavar="METHOD", default="auto", help="计算方法，默认 auto"
    )
    p.add_argument(
        "--search", choices=SEARCHES, default="standard", help="构象和开环候选搜索力度，默认 standard"
    )
    p.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help=f"固定构象随机种子，默认 {DEFAULT_SEED}"
    )
    p.add_argument("--strict-stereo", action="store_true", help="拒绝未指定的潜在立体信息")
    p.add_argument(
        "-j", "--jobs", type=int, default=1, help="并行进程数，默认 1，批量计算可设为 2 或 4"
    )
    p.add_argument(
        "--references", action="store_true", help="列出结构对应的全部可用文献记录，限直接输入"
    )
    p.add_argument("--json", action="store_true", help="以 JSON 输出结果或批处理汇总")
    p.add_argument(
        "--details", action="store_true", help="附计算细节和能量分项。CSV 增加 rse_details 列"
    )
    p.add_argument("--force", action="store_true", help="允许替换已有输出文件，不允许覆盖输入文件")
    p.add_argument("--progress", action="store_true", help="将 CSV 处理进度写到标准错误")
    return p


def _safe(value):
    return "".join(c if c.isprintable() else f"\\u{ord(c):04x}" for c in value)


def _print_result(r, details):
    title = _safe(r.smiles) or "（空输入）"
    if not r.ok:
        print(f"{title}   [{r.status}]  {_safe(r.error)}")
    else:
        print(f"{title}   {r.kcal_mol:.2f} kcal/mol  |  {r.kj_mol:.2f} kJ/mol")
        types = "、".join(_RING[t] for t in r.ring_types if t in _RING)
        print(
            "  "
            + "  ·  ".join(
                k for k in (r.formula, types, _LABELS.get(r.method, r.method), r.method) if k
            )
        )
        if r.resolved_smiles and r.resolved_smiles != r.canonical_smiles:
            print(f"  采用构型  {r.resolved_smiles}")
        if r.low_kcal_mol is not None:
            text = "收录的异构体" if r.range_kind == "known_isomers" else "开环候选"
            print(f"  {text}范围  {r.low_kcal_mol:.2f} 至 {r.high_kcal_mol:.2f} kcal/mol")
        if r.equation:
            print(f"  参考  {r.equation}")
        if details and r.reference:
            print(f"  依据  {r.reference}\n  {r.source}")
    for note in r.warnings:
        print("  提示  " + _safe(note))
    if details and r.details:
        _json(r.details)


def _json(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))


def _print_refs(values, as_json):
    missing = False
    payload = []
    for smi in values:
        try:
            items = references(smi)
            message = "" if items else "没有可用的直接匹配条目。可试用 --method auto。"
        except ValueError as exc:
            items, message = (), str(exc)
        missing |= not bool(items)
        if as_json:
            payload.append(
                {
                    "smiles": smi,
                    "references": [{**asdict(x), "kj_mol": x.kj_mol} for x in items],
                    "message": message,
                }
            )
        else:
            print(_safe(smi))
            for x in items:
                print(
                    f"  {x.method:9s} {x.kcal_mol:9.3f} kcal/mol  {x.kj_mol:10.3f} kJ/mol  {x.quantity}"
                )
                print(f"    {x.name} | {x.smiles} | {x.match} | {x.location}")
                if x.notes:
                    print("    " + x.notes)
                print(f"    {x.url}")
            if message:
                print("  " + message)
    if as_json:
        _json(payload[0] if len(payload) == 1 else payload)
    return int(missing)


def _progress(n, r):
    print(f"已处理 {n} 行  {r.status}  {r.method}", file=sys.stderr, flush=True)


def main(argv=None):
    # Isolated CLI process only. Keep UTF-8 text intact in redirected output
    # on Windows systems with a legacy default encoding.
    if argv is None:
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = _parser()
    args = parser.parse_intermixed_args(argv)
    if args.input is not None and args.smiles:
        parser.error("请选择直接输入或 CSV 文件，两者不能同时使用。")
    if not args.input and not args.smiles:
        parser.print_help()
        return 2
    if not args.input and (args.output or args.force or args.progress or args.column != "smiles"):
        parser.error("输出路径、覆盖、进度及列名选项只适用于 CSV 输入。")
    if args.references:
        if args.input or args.method != "auto" or args.strict_stereo:
            parser.error("--references 仅用于直接查询所有来源，不同时指定文件、方法或严格模式。")
        return _print_refs(args.smiles, args.json)
    params = dict(
        method=args.method,
        search=args.search,
        seed=args.seed,
        strict_stereo=args.strict_stereo,
        jobs=args.jobs,
    )
    try:
        if args.input:
            report = batch_csv(
                args.input,
                args.output,
                column=args.column,
                overwrite=args.force,
                include_details=args.details,
                progress=_progress if args.progress else None,
                **params,
            )
            if args.json:
                _json({**asdict(report), "output": str(report.output), "failed": report.failed})
            else:
                print(
                    f"已保存 {report.output}   共 {report.total} 行，成功 {report.successful} 行，"
                    f"未得到数值 {report.failed} 行。"
                )
                if report.failed:
                    print("可查看 rse_status 和 rse_error 列定位原因。")
                if report.methods:
                    print("  ".join(f"{k} {n}" for k, n in report.methods.items()))
            return int(report.failed > 0)
        results = list(calculate_many(args.smiles, **params))
        if args.json:
            payload = [r.as_dict(include_details=args.details) for r in results]
            _json(payload[0] if len(payload) == 1 else payload)
        else:
            for i, result in enumerate(results):
                if i:
                    print()
                _print_result(result, args.details)
        return int(any(not r.ok for r in results))
    except (ValueError, OSError, RuntimeError) as exc:
        print("未完成  " + _safe(str(exc)), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("已中断计算，未提交未完成的输出。", file=sys.stderr)
        return 130
