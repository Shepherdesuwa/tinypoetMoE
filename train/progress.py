"""Write a live Markdown report and a loss chart from mixed pretraining metrics."""

import fcntl
import json
import os
import time
from datetime import datetime
from itertools import groupby
from pathlib import Path
from zoneinfo import ZoneInfo

from core.files import atomic_file


DOMAIN_LABELS = {"prose": "古文", "shi": "诗", "ci": "词", "qu": "曲"}
TRAIN_BIN_STEPS = 50


class MetricsTail:
    def __init__(self, path):
        self.path = path
        self.revision = None
        self.offset = 0
        self.rows = {"train": [], "val": []}

    def update(self):
        with self.path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            identity = stat.st_dev, stat.st_ino
            if self.revision != identity or stat.st_size < self.offset:
                self.revision = identity
                self.offset = 0
                for rows in self.rows.values():
                    rows.clear()
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                self.offset += len(line)
                row = json.loads(line)
                if row.get("event") in self.rows:
                    self.rows[row["event"]].append(row)
        return self.revision, self.offset


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def training_active(run):
    try:
        with (run / ".lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


def earlier_curves(meta):
    curves = {"train": [], "val": []}
    segments = []
    while continuation := meta.get("continuation"):
        source = meta["initial_checkpoint"]
        run = Path(source["path"]).parent
        if not (run / "metrics.jsonl").is_file() or not (run / "run.json").is_file():
            break
        meta = read_json(run / "run.json")
        if meta.get("run_id") != source["run_id"]:
            break
        tail = MetricsTail(run / "metrics.jsonl")
        tail.update()
        segments.append({event: [row for row in rows if row["step"] <= continuation["step"]]
                         for event, rows in tail.rows.items()})
    for event in curves:
        curves[event] = [row for segment in reversed(segments) for row in segment[event]]
    return curves


def cjk_font():
    from matplotlib.font_manager import FontProperties, findfont

    for family in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Droid Sans Fallback"):
        try:
            return FontProperties(fname=findfont(family, fallback_to_default=False))
        except ValueError:
            continue
    return None


def plot_losses(path, curves, settings, round_start=None):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    font = cjk_font()
    labels = (
        ("训练与验证损失", "训练（每 50 步加权）", "固定验证集", "累计输入 Token（百万）", "损失", "阶段切换")
        if font else ("Training and validation loss", "Train (50-step bins)", "Fixed validation set",
                      "Cumulative input tokens (millions)", "Loss", "Phase transition")
    )
    title, train_label, val_label, xlabel, ylabel, transition = labels
    options = {"fontproperties": font} if font else {}
    figure = Figure(figsize=(10.4, 6.6), dpi=140, layout="constrained", facecolor="#f7f9fc")
    canvas = FigureCanvasAgg(figure)
    axis = figure.add_subplot()
    train = []
    for _, group in groupby(curves["train"], key=lambda row: (row["phase"], (row["step"] - 1) // TRAIN_BIN_STEPS)):
        batch = list(group)
        targets = sum(row["target_tokens"] for row in batch)
        loss = sum(row["loss"] * row["target_tokens"] for row in batch) / targets
        train.append((batch[-1]["total_input_tokens"] / 1e6, loss))
    val = [(row["total_input_tokens"] / 1e6, row["loss"]) for row in curves["val"]]
    for points, label, color, marker in ((train, train_label, "#2463a7", None), (val, val_label, "#b74725", "o")):
        if points:
            x, y = zip(*points)
            axis.plot(x, y, label=label, color=color, linewidth=1.7,
                      marker=marker if len(points) > 1 else "o", markersize=3.5)
    seen_tokens = max(points[-1][0] for points in (train, val) if points)
    for phase in settings["phases"][:-1]:
        x = phase["end"] / 1e6
        if x <= seen_tokens:
            axis.axvline(x, color="#687987", linestyle="--", linewidth=1)
            label = (("续训起点" if font else "Continuation starts") if phase["end"] == round_start else transition)
            axis.annotate(label, (x, 0.92), xycoords=axis.get_xaxis_transform(), xytext=(-6, 0),
                          textcoords="offset points", ha="right", va="top", color="#526272", fontsize=9, **options)
    axis.set_title(title, loc="left", fontweight="bold", **options)
    axis.set_xlabel(xlabel, **options)
    axis.set_ylabel(ylabel, **options)
    axis.set_xlim(left=0)
    axis.grid(axis="y", color="#dce3eb", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color("#acb8c6")
    axis.tick_params(colors="#3a4a60", labelsize=9)
    axis.legend(loc="upper right", frameon=False, prop=font)
    with atomic_file(path) as temporary:
        canvas.print_png(temporary)


def render_progress(run, meta, curves, result, status, refresh, zone, image):
    latest = curves["train"][-1] if curves["train"] else {}
    val = curves["val"][-1] if curves["val"] else {}
    best = min(curves["val"], key=lambda row: row["loss"], default=None)
    train_config = meta["config"]
    budget = train_config["pretrain"]["token_budget"]
    continuation = meta.get("continuation", {})
    start_tokens = continuation.get("input_tokens", 0)
    first_phase = continuation.get("previous_phases", 0)
    step = result.get("step", latest.get("step", continuation.get("step", 0)))
    tokens = result.get("input_tokens", latest.get("total_input_tokens", start_tokens))
    phase = latest.get("phase", first_phase + 1)
    phases = train_config["pretrain"]["phases"]
    prose = phases[phase - 1]["weights"]["prose"]
    device = meta["environment"]
    hardware = f"物理 GPU {device['physical_gpu']} · {device['gpu_name']}" if device["physical_gpu"] else "CPU"
    saved = run / "last.pt"
    saved_at = datetime.fromtimestamp(saved.stat().st_mtime, zone).strftime("%H:%M:%S %Z") if saved.is_file() else "—"
    rows = [
        ("已读入 Token", f"{tokens:,} / {budget:,}"),
        ("已更新步数", f"{step:,}"),
        ("本轮预训练阶段", f"{phase - first_phase} / {len(phases) - first_phase} · 古文 {prose:.0%}，诗词曲 {1 - prose:.0%}"),
        ("运行设备", hardware),
        ("批次配置", f"{device['precision'].upper()} · {train_config['context_length']} 上下文 · "
         f"micro-batch {train_config['batch_size']} × 梯度累积 {train_config['grad_accum']}"),
        ("最近存档时间", saved_at),
    ]
    if continuation:
        rows.insert(0, ("本轮已读入 Token", f"{tokens - start_tokens:,} / {budget - start_tokens:,}"))
        rows.append(("上一轮最佳验证损失", f"{continuation['best_loss']:.4f}"))
    if latest:
        rows += [("最近训练损失", f"{latest['loss']:.4f}（第 {latest['step']:,} 步）"),
                 ("学习率", f"{latest['lr']:.3g}")]
    if val:
        rows += [("最近验证损失", f"{val['loss']:.4f}（第 {val['step']:,} 步）"),
                 ("验证困惑度", f"{val['perplexity']:.2f}" if val["perplexity"] is not None else "—"),
                 ("最佳验证损失", f"{best['loss']:.4f}（第 {best['step']:,} 步）")]
    if result.get("training_seconds"):
        rows.append(("纯训练耗时", f"{result['training_seconds'] / 60:.1f} 分钟"))

    stamp = datetime.now(zone).strftime("%Y-%m-%d %H:%M:%S %Z")
    progress = min(1, (tokens - start_tokens) / (budget - start_tokens))
    lines = ["# TinyPoet-MoE 预训练实时进度", "", f"**{status} · {progress:.1%}**", "",
             "| 项目 | 当前数值 |", "| --- | --- |"]
    lines.extend(f"| {name} | {value} |" for name, value in rows)
    lines.extend(["", f"更新时间 {stamp}。{refresh}。", "", f"训练目录 `{run.name}`", ""])
    if image is not None:
        chart_stamp = datetime.fromtimestamp(image.stat().st_mtime, zone).strftime("%H:%M:%S %Z")
        lines.extend(["## 损失曲线", "", f"出图时间 {chart_stamp}。", "", f"![训练与验证损失]({image.name})", "",
                      "训练曲线每 50 步按有效目标 Token 数加权，验证曲线使用每次固定留出集的原始记录。"
                      "训练会预测结构标记和正文，验证记录正文及结束标记的损失。", ""])
    if val:
        lines.extend(["## 各文体", "", "| 文体 | 训练读入 Token | 重复读入 Token | 最近验证损失 |",
                      "| --- | ---: | ---: | ---: |"])
        for domain, name in DOMAIN_LABELS.items():
            loss = val["genres"][domain]["loss"]
            lines.append(f"| {name} | {latest['domain_input_tokens'][domain]:,} | "
                         f"{latest['repeated_input_tokens'][domain]:,} | {loss:.4f} |")
        lines.append("")
    checkpoints = [(token, row) for row in curves["val"] for token in row["milestones"]
                   if (run / f"tokens-{token}.pt").is_file()]
    if checkpoints:
        lines.extend(["## 里程碑检查点", "", "| 累计输入 Token | 优化器步 | 验证损失 |",
                      "| ---: | ---: | ---: |"])
        lines.extend(f"| [{token:,}](tokens-{token}.pt) | {row['step']:,} | {row['loss']:.4f} |"
                     for token, row in checkpoints)
        lines.append("")
    return "\n".join(lines)


def watch_progress(run, config, *, once=False):
    run = run.resolve()
    meta = read_json(run / "run.json")
    if meta.get("pipeline") != "tiny-poet-mixed-pretrain-v1":
        raise ValueError("The progress watcher requires a mixed pretraining run")
    interval, plot_interval = config["interval_seconds"], config["plot_interval_seconds"]
    if min(interval, plot_interval) < 1:
        raise ValueError("Progress refresh intervals must be positive")
    zone = ZoneInfo(config["timezone"])
    tail = MetricsTail(run / "metrics.jsonl")
    earlier = earlier_curves(meta)
    round_start = meta.get("continuation", {}).get("input_tokens")
    document, image = run / "训练进度.md", run / "loss.png"
    result_path = run / "result.json"
    plotted, last_plot = None, 0.0
    with (run / ".progress.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            result = read_json(result_path) if result_path.is_file() else {}
            revision = tail.update()
            complete = result.get("complete", False)
            status = "训练已完成" if complete else "正在训练" if training_active(run) else "等待训练更新"
            now = time.monotonic()
            if (any(tail.rows.values()) or any(earlier.values())) and revision != plotted and (
                plotted is None or revision[0] != plotted[0] or complete or now - last_plot >= plot_interval
            ):
                curves = {event: earlier[event] + rows for event, rows in tail.rows.items()}
                plot_losses(image, curves, meta["config"]["pretrain"], round_start)
                plotted, last_plot = revision, now
            refresh = "最终记录" if complete else "单次快照" if once else f"每 {interval} 秒更新"
            content = render_progress(run, meta, tail.rows, result, status, refresh, zone, image if plotted else None)
            with atomic_file(document) as temporary:
                temporary.write_text(content, encoding="utf-8")
            if once or complete:
                break
            time.sleep(interval)
    return {"document": str(document), "loss_plot": str(image) if plotted is not None else None}
