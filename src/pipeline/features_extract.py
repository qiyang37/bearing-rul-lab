#!/usr/bin/env python3
# XJTU-SY 全寿命离线特征：Pearson 峭度、2-8kHz 包络能量与 D 曲线；不依赖 app/
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.signal import butter, detrend, hilbert, sosfiltfilt

FS_HZ = 25600
BAND_HZ = (2000.0, 8000.0)
FILTER_ORDER = 4
BASELINE_RATIO = 0.1
BASELINE_MIN = 3
LOW_CONFIDENCE_RECORDS = 10
MIN_VALID_POINTS = 2048
WEIGHT_RMS = 0.5
WEIGHT_KURT = 0.3
WEIGHT_ENV = 0.2
CSV_COLUMNS = ("bearing", "index", "rms", "kurt", "env", "D")
BASELINE_RULE = "median-of-first-max3-floor10pct"
ENV_DEFINITION = "mean_square_hilbert_bandpass"
JSON_KEYS = (
    "schema_version", "generated_at", "fs_hz", "baseline_ratio", "baseline_rule",
    "env_definition", "weight", "bearing", "points", "baseline_n", "baseline_used",
    "baseline_low_confidence", "baseline", "point_range", "curve", "skipped",
)
BEARING_RE = re.compile(r"^Bearing\d+_\d+$", re.IGNORECASE)


class PrognosisError(RuntimeError):
    pass


class SkipFile(RuntimeError):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _is_bearing_name(name: str) -> bool:
    return bool(BEARING_RE.fullmatch(name))


def _safe_dirname(name: str) -> str:
    return name.replace("\\", "__").replace("/", "__")


def _list_csv(directory: Path) -> tuple[list[Path], list[dict[str, str]]]:
    files: list[Path] = []
    skipped: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in directory.iterdir():
        if not item.is_file() or item.suffix.lower() != ".csv":
            continue
        stem = item.stem
        if not stem.isdigit() or int(stem) < 1:
            skipped.append({"path": str(item), "index": stem, "reason": "bad_filename"})
            continue
        resolved = str(item.resolve()).lower()
        if resolved in seen:
            skipped.append({"path": str(item), "index": stem, "reason": "duplicate_filename"})
            continue
        seen.add(resolved)
        files.append(item)
    files.sort(key=lambda path: int(path.stem))
    return files, skipped


def _discover_bearings(input_dir: Path) -> tuple[list[Path], list[dict[str, str]]]:
    if not input_dir.exists():
        raise PrognosisError(f"输入目录不存在: {input_dir}")
    if not input_dir.is_dir():
        raise PrognosisError(f"输入不是目录: {input_dir}")
    direct_csv = [item for item in input_dir.iterdir() if item.is_file() and item.suffix.lower() == ".csv"]
    bearing_dirs = [
        item for item in input_dir.iterdir()
        if item.is_dir() and _is_bearing_name(item.name) and any(sub.suffix.lower() == ".csv" for sub in item.iterdir())
    ]
    bearing_dirs.sort(key=lambda item: item.name.lower())
    if _is_bearing_name(input_dir.name):
        if direct_csv:
            return [input_dir], []
        raise PrognosisError(f"Bearing 目录下没有 CSV: {input_dir}")
    if direct_csv and bearing_dirs:
        raise PrognosisError("结构歧义：根目录既有 CSV 又有 Bearing 子目录")
    if direct_csv:
        raise PrognosisError("根目录下直接存在 CSV；请传入 Bearing 目录或仅含 Bearing 子目录的工况根目录")
    if not bearing_dirs:
        raise PrognosisError("未发现 CSV：目录下没有 Bearing* 子目录及其 CSV")
    return bearing_dirs, []


def _assign_bearing_names(paths: list[Path]) -> tuple[list[tuple[Path, str]], list[str]]:
    names = [path.name for path in paths]
    lowered = [name.lower() for name in names]
    duplicates = {name for name in lowered if lowered.count(name) > 1}
    pairs: list[tuple[Path, str]] = []
    warnings: list[str] = []
    for path, name in zip(paths, names):
        if name.lower() in duplicates:
            pairs.append((path, f"{path.parent.name}/{name}"))
            warnings.append(f"warning bearing_name_conflict path={path} name={path.parent.name}/{name}")
        else:
            pairs.append((path, name))
    return pairs, warnings


def _read_signal(path: Path) -> tuple[np.ndarray, int]:
    def parse(handle) -> tuple[np.ndarray, int]:
        reader = csv.reader(handle)
        try:
            next(reader)
        except StopIteration:
            raise SkipFile("too_few_points")
        values: list[float] = []
        dropped = 0
        for row in reader:
            if not row:
                dropped += 1
                continue
            text = row[0].strip()
            if not text:
                dropped += 1
                continue
            try:
                value = float(text)
            except ValueError:
                dropped += 1
                continue
            if not math.isfinite(value):
                dropped += 1
                continue
            values.append(value)
        return np.asarray(values, dtype=np.float64), dropped

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            values, dropped = parse(handle)
    except UnicodeDecodeError:
        try:
            with path.open("r", encoding="utf-8", newline="") as handle:
                values, dropped = parse(handle)
        except Exception as exc:
            raise SkipFile("read_error") from exc
    except OSError as exc:
        raise SkipFile("read_error") from exc
    if values.size < MIN_VALID_POINTS:
        raise SkipFile("too_few_points")
    return values, dropped


def _band_sos(fs: int) -> np.ndarray:
    return butter(
        FILTER_ORDER,
        [BAND_HZ[0] / (fs / 2.0), BAND_HZ[1] / (fs / 2.0)],
        btype="band",
        output="sos",
    )


def _features(raw: np.ndarray, fs: int) -> tuple[float, float, float, int]:
    x = detrend(raw, type="linear")
    rms = float(np.sqrt(np.mean(x * x)))
    deviation = float(np.std(x, ddof=0))
    if deviation < 1e-12:
        raise SkipFile("constant_signal")
    kurt = float(np.mean(((x - float(np.mean(x))) / deviation) ** 4))
    try:
        filtered = sosfiltfilt(_band_sos(fs), x)
        envelope = np.abs(hilbert(filtered))
    except Exception as exc:
        raise SkipFile("compute_error") from exc
    env = float(np.mean(envelope * envelope))
    if not all(math.isfinite(value) for value in (rms, kurt, env)):
        raise SkipFile("compute_error")
    return rms, kurt, env, int(x.size)


def _baseline(records: list[dict[str, object]]) -> tuple[int, int, dict[str, float], bool]:
    count = len(records)
    baseline_n = max(BASELINE_MIN, count // 10)
    used = min(count, baseline_n)
    baseline = {
        key: float(np.median([float(item[key]) for item in records[:used]]))
        for key in ("rms", "kurt", "env")
    }
    return baseline_n, used, baseline, count < LOW_CONFIDENCE_RECORDS


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print(f"warning overwrite path={path}", file=sys.stderr)
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", delete=False, dir=str(path.parent)
    )
    temp_name = Path(handle.name)
    try:
        with handle:
            handle.write(content)
        os.replace(temp_name, path)
    except OSError as exc:
        try:
            temp_name.unlink(missing_ok=True)
        finally:
            raise PrognosisError(f"输出写入失败: {path}；请关闭文件后重试") from exc


def _write_features(path: Path, bearing: str, curve: list[dict[str, object]]) -> None:
    lines = [",".join(CSV_COLUMNS)]
    for item in curve:
        lines.append(
            ",".join(
                [
                    bearing,
                    str(item["index"]),
                    f"{float(item['rms']):.10g}",
                    f"{float(item['kurt']):.10g}",
                    f"{float(item['env']):.10g}",
                    f"{float(item['D']):.10g}",
                ]
            )
        )
    _atomic_write(path, "\n".join(lines) + "\n")


def _write_curves(
    path: Path,
    bearing: str,
    fs: int,
    points: int,
    baseline_n: int,
    baseline_used: int,
    low_confidence: bool,
    baseline: dict[str, float],
    curve: list[dict[str, object]],
    skipped: list[dict[str, str]],
    point_range: dict[str, int] | None,
) -> None:
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "fs_hz": fs,
        "baseline_ratio": BASELINE_RATIO,
        "baseline_rule": BASELINE_RULE,
        "env_definition": ENV_DEFINITION,
        "weight": {"rms": WEIGHT_RMS, "kurt": WEIGHT_KURT, "env": WEIGHT_ENV},
        "bearing": bearing,
        "points": points,
        "baseline_n": baseline_n,
        "baseline_used": baseline_used,
        "baseline_low_confidence": low_confidence,
        "baseline": baseline,
        "point_range": point_range,
        "curve": [{"index": item["index"], "D": item["D"]} for item in curve],
        "skipped": skipped,
    }
    if set(payload) != set(JSON_KEYS):
        raise PrognosisError("内部契约错误：JSON 键集合不一致")
    _atomic_write(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )


def _process_bearing(
    bearing_dir: Path,
    display_name: str,
    out_dir: Path,
    fs: int,
) -> dict[str, object]:
    files, skipped = _list_csv(bearing_dir)
    records: list[dict[str, object]] = []
    for path in files:
        try:
            raw, _dropped = _read_signal(path)
            rms, kurt, env, points = _features(raw, fs)
        except SkipFile as exc:
            skipped.append({"path": str(path), "index": path.stem, "reason": exc.reason})
            continue
        records.append(
            {
                "index": int(path.stem),
                "rms": rms,
                "kurt": kurt,
                "env": env,
                "n_points": points,
                "D": None,
            }
        )
    if not records:
        _write_features(out_dir / "features.csv", display_name, [])
        _write_curves(
            out_dir / "d_curves.json",
            display_name,
            fs,
            0,
            max(BASELINE_MIN, 0),
            0,
            True,
            {"rms": 0.0, "kurt": 0.0, "env": 0.0},
            [],
            skipped,
            None,
        )
        return {"bearing": display_name, "records": 0, "skipped": len(skipped), "status": "zero"}

    baseline_n, baseline_used, baseline, low_confidence = _baseline(records)
    if any((not math.isfinite(value)) or value <= 0 for value in baseline.values()):
        for item in records:
            skipped.append(
                {"path": str(bearing_dir), "index": str(item["index"]), "reason": "baseline_invalid"}
            )
        _write_features(out_dir / "features.csv", display_name, [])
        _write_curves(
            out_dir / "d_curves.json", display_name, fs, len(records), baseline_n, baseline_used,
            low_confidence, baseline, [], skipped, None,
        )
        return {"bearing": display_name, "records": 0, "skipped": len(skipped), "status": "baseline_invalid"}

    rms0, kurt0, env0 = baseline["rms"], baseline["kurt"], baseline["env"]
    curve: list[dict[str, object]] = []
    for item in records:
        try:
            value = (
                WEIGHT_RMS * float(item["rms"]) / rms0
                + WEIGHT_KURT * float(item["kurt"]) / kurt0
                + WEIGHT_ENV * float(item["env"]) / env0
            )
        except ZeroDivisionError:
            value = float("nan")
        if not math.isfinite(value):
            skipped.append(
                {"path": str(bearing_dir), "index": str(item["index"]), "reason": "d_unavailable"}
            )
            continue
        item["D"] = value
        curve.append(item)

    point_range = None
    if records:
        sizes = [int(item["n_points"]) for item in records]
        point_range = {"min": min(sizes), "max": max(sizes)}
    _write_features(out_dir / "features.csv", display_name, curve)
    _write_curves(
        out_dir / "d_curves.json", display_name, fs, len(records), baseline_n, baseline_used,
        low_confidence, baseline, curve, skipped, point_range,
    )
    status = "ok" if curve else "zero"
    return {"bearing": display_name, "records": len(curve), "skipped": len(skipped), "status": status}


def _build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        description=(
            "XJTU-SY 全寿命特征。fs 默认 25600；2-8kHz（2000-8000Hz）包络能量使用 "
            "mean_square_hilbert_bandpass；峭度为 Pearson（正态≈3）；"
            "不是 broadband_ratio。"
        ),
        epilog=(
            "输出默认 data/prognosis/<bearing>/；权重 0.5/0.3/0.2；"
            "baseline_n=max(3,N//10)；N<10 标 low_confidence；退出码 0/1/2。"
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    parser.add_argument("input", type=Path, help="工况根目录或单个 Bearing 目录")
    parser.add_argument("--out", type=Path, default=None, help="输出目录；默认 data/prognosis/<bearing>/")
    parser.add_argument("--fs", type=int, default=FS_HZ, help="采样率 Hz；默认 25600")
    args = parser.parse_args(argv)
    if args.fs <= 0:
        print("error: --fs 必须为正整数", file=sys.stderr)
        return 2
    if args.fs != FS_HZ:
        print(f"warning fs={args.fs} 非默认 25600", file=sys.stderr)
    try:
        bearing_dirs, discovery_skipped = _discover_bearings(args.input)
        pairs, name_warnings = _assign_bearing_names(bearing_dirs)
    except PrognosisError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for line in name_warnings + [f"skip path={item['path']} reason={item['reason']}" for item in discovery_skipped]:
        print(line, file=sys.stderr)

    total_records = 0
    total_skipped = len(discovery_skipped)
    any_success = False
    summaries: list[dict[str, object]] = []
    for bearing_dir, display_name in pairs:
        safe_name = _safe_dirname(display_name)
        if args.out is None:
            out_dir = Path("data") / "prognosis" / safe_name
        elif len(pairs) == 1:
            out_dir = args.out
        else:
            out_dir = args.out / safe_name
        try:
            summary = _process_bearing(bearing_dir, display_name, out_dir, args.fs)
        except PrognosisError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        summaries.append(summary)
        total_records += int(summary["records"])
        total_skipped += int(summary["skipped"])
        any_success = any_success or bool(summary["records"])
        print(
            f"bearing={summary['bearing']} records={summary['records']} "
            f"baseline={summary.get('status')} skipped={summary['skipped']}"
        )
    out_label = str(args.out) if args.out is not None else "data/prognosis"
    print(
        f"bearings={len(pairs)} records={total_records} skipped={total_skipped} out={out_label}"
    )
    if not any_success:
        return 2
    return 1 if total_skipped else 0


if __name__ == "__main__":
    raise SystemExit(main())