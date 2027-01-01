"""Streaming CSV adapter. Preserve source columns and commit the result atomically."""

from __future__ import annotations

import csv
import json
import os
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable

from .core import DEFAULT_SEED, Result, calculate_many


@dataclass(frozen=True)
class BatchReport:
    output: Path
    total: int
    successful: int
    counts: dict[str, int]
    methods: dict[str, int]

    @property
    def failed(self) -> int:
        return self.total - self.successful


_FIELDS = (
    "kcal_mol",
    "kj_mol",
    "status",
    "method",
    "warnings",
    "error",
    "canonical_smiles",
    "resolved_smiles",
    "formula",
    "cycle_rank",
    "aromatic_rank",
    "ring_sizes",
    "ring_types",
    "quantity",
    "match",
    "range_kind",
    "low_kcal_mol",
    "high_kcal_mol",
    "low_kj_mol",
    "high_kj_mol",
    "equation",
    "reference",
    "source",
)


def _cell(value):
    if isinstance(value, tuple):
        return " | ".join(map(str, value))
    if isinstance(value, float):
        # Six decimal places preserve conversions and calculations in downstream
        # code. They do not describe the physical accuracy of the estimates.
        return f"{value:.6f}"
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return value


def _validate_header(header, column, reserved):
    if not header:
        raise ValueError("CSV 没有表头。")
    names = [cell.strip().casefold() for cell in header]
    if "" in names or len(set(names)) != len(names):
        raise ValueError("CSV 表头有空列名或重复列名，请为每列使用唯一名称。")
    if column.strip().casefold() not in names:
        raise ValueError(f"CSV 中没有 {column!r} 列。可用 --column 指定，现有列为 " + ", ".join(header))
    collision = set(names) & set(reserved)
    if collision:
        raise ValueError(
            "输入中已有结果列，请使用原始数据或改名后再运行。" + ", ".join(sorted(collision))
        )
    return names.index(column.strip().casefold())


def batch_csv(
    input_path: str | os.PathLike,
    output_path: str | os.PathLike | None = None,
    *,
    column: str = "smiles",
    method: str = "auto",
    search: str = "standard",
    seed: int = DEFAULT_SEED,
    strict_stereo: bool = False,
    jobs: int = 1,
    overwrite: bool = False,
    include_details: bool = False,
    progress: Callable[[int, Result], None] | None = None,
) -> BatchReport:
    """Process a UTF-8 CSV and append rse_* fields in the original row order.

    The output includes a UTF-8 BOM for desktop spreadsheet software. Input
    columns are copied verbatim as CSV fields. Row errors are written to
    rse_error. Malformed CSV structure aborts without replacing a valid file.
    """
    if type(overwrite) is not bool or type(include_details) is not bool:
        raise ValueError("overwrite 和 include_details 必须是布尔值。")
    if not isinstance(column, str) or not column.strip():
        raise ValueError("column 应为非空列名。")
    if progress is not None and not callable(progress):
        raise ValueError("progress 应为可调用对象或 None。")
    src = Path(input_path)
    dest = Path(output_path) if output_path is not None else src.with_name(src.stem + ".rse.csv")
    # A progress callback may change the process working directory.
    display_path = dest
    src, dest = src.absolute(), dest.absolute()
    if src.resolve() == dest.resolve() or (src.exists() and dest.exists() and src.samefile(dest)):
        raise ValueError("输入文件和输出文件必须不同。")
    if dest.exists() and not overwrite:
        raise FileExistsError(f"输出文件已存在，请指定新文件名或使用 --force。{dest}")
    if not dest.parent.is_dir():
        raise FileNotFoundError(f"输出目录不存在。{dest.parent}")
    fields = _FIELDS + (("details",) if include_details else ())
    names = ["rse_" + field for field in fields]
    pending = deque()
    temp = None
    total = ok = 0
    statuses, methods = Counter(), Counter()
    try:
        with src.open("r", encoding="utf-8-sig", newline="") as inf:
            reader = csv.reader(inf, strict=True)
            header = next(reader, None)
            idx = _validate_header(header, column, [*names, "rse_details"])

            def smiles_rows():
                for row in reader:
                    if not row:
                        continue
                    if len(row) != len(header):
                        raise ValueError(
                            f"CSV 第 {reader.line_num} 行有 {len(row)} 列，表头有 {len(header)} 列。"
                            "请检查引号和分隔符。"
                        )
                    pending.append(row)
                    yield row[idx]

            results = calculate_many(
                smiles_rows(),
                method=method,
                search=search,
                seed=seed,
                strict_stereo=strict_stereo,
                jobs=jobs,
            )
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8-sig",
                newline="",
                dir=dest.parent,
                prefix=".rse-",
                suffix=".tmp",
                delete=False,
            ) as outf:
                temp = Path(outf.name)
                writer = csv.writer(outf)
                writer.writerow(header + names)
                for total, result in enumerate(results, 1):
                    statuses[result.status] += 1
                    if result.ok:
                        ok += 1
                        methods[result.method] += 1
                    output = [_cell(getattr(result, name)) for name in fields]
                    writer.writerow(pending.popleft() + output)
                    if progress:
                        progress(total, result)
        if overwrite:
            os.replace(temp, dest)
        elif os.name == "nt":
            os.rename(temp, dest)  # Windows raises if the target already exists.
        else:
            os.link(temp, dest)  # Exclusive publish on POSIX.
    except UnicodeDecodeError as exc:
        raise ValueError("CSV 编码应为 UTF-8，可带 BOM。请用 UTF-8 CSV 格式另存。") from exc
    except csv.Error as exc:
        raise ValueError(f"CSV 格式错误，接近第 {reader.line_num} 行。{exc}") from exc
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return BatchReport(display_path, total, ok, dict(statuses), dict(methods))
