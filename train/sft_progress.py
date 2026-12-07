"""Render live SFT progress from recorded metrics."""

import fcntl
import time
from datetime import datetime
from itertools import groupby
from zoneinfo import ZoneInfo

from configs.loader import load, project_path
from core.files import atomic_file
from train.progress import MetricsTail, cjk_font, read_json, training_active


LABELS = {
    "stage1": ("阶段一 · 原作默写", "Stage 1 · Recitation"),
    "stage2": ("阶段二 · 按体式成篇", "Stage 2 · Composition by form"),
    "mixed": ("混合 SFT", "Mixed SFT"),
    "psi": ("Luna V1 创作 SFT", "Luna V1 composition SFT"),
}
BIN_STEPS = 5


def plot_sft_losses(path, tails):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    font = cjk_font()
    xlabel = "优化器步" if font else "Optimizer step"
    train_label = "训练损失（每 5 步加权）" if font else "Training loss (5-step bins)"
    val_label = "验证损失" if font else "Validation loss"
    figure = Figure(figsize=(10, 5.5 if len(tails) == 1 else 8), dpi=140, layout="constrained")
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots(nrows=len(tails), squeeze=False)
    for axis, (stage, tail) in zip(axes[:, 0], tails.items()):
        label = LABELS[stage][0 if font else 1]
        curves = tail.rows
        train = []
        for _, group in groupby(curves["train"], key=lambda row: (row["step"] - 1) // BIN_STEPS):
            rows = list(group)
            tokens = sum(row["target_tokens"] for row in rows)
            loss = sum(row["loss"] * row["target_tokens"] for row in rows) / tokens
            train.append((rows[-1]["step"], loss))
        val = [(row["step"], row["loss"]) for row in curves["val"]]
        axis.set_title(label, loc="left", fontproperties=font, fontweight="bold")
        axis.set_xlabel(xlabel, fontproperties=font)
        axis.set_ylabel("Loss")
        max_step = max((points[-1][0] for points in (train, val) if points), default=1)
        axis.set_xlim(0, max(2, max_step * 1.05))
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(axis="y", color="#dce3eb")
        axis.spines[["top", "right"]].set_visible(False)
        for points, name, color, marker in (
            (train, train_label, "#2463a7", "."),
            (val, val_label, "#b74725", "o"),
        ):
            if points:
                steps, losses = zip(*points)
                axis.plot(steps, losses, label=name, color=color, marker=marker, markersize=4)
        if train or val:
            axis.legend(frameon=False, prop=font)
        else:
            axis.text(0.5, 0.5, "等待训练记录" if font else "Waiting for metrics", ha="center", va="center",
                      transform=axis.transAxes, fontproperties=font)
    with atomic_file(path) as temporary:
        canvas.print_png(temporary)


def render_sft_progress(run, tails, configs, budgets, tests, zone, interval, chart, failed):
    title = LABELS[next(iter(tails))][0] if len(tails) == 1 else "两阶段 SFT"
    lines = [
        f"# TinyPoet-MoE {title} 进度",
        "",
        "| 阶段 | 状态 | 已完成 Epoch | 已读入 Token | 优化器步 | 最近训练 Loss | 最佳验证 Loss | 测试 Loss |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stage, tail in tails.items():
        label = LABELS[stage][0]
        folder = run / stage
        result = read_json(folder / "result.json") if (folder / "result.json").is_file() else {}
        latest = tail.rows["train"][-1] if tail.rows["train"] else {}
        best = min(tail.rows["val"], key=lambda row: row["loss"], default=None)
        trained = result.get("complete")
        test = tests.get(stage)
        status = "测试完成" if test else "运行中断" if failed else "训练完成" if trained else "训练中" if training_active(folder) else "等待训练更新"
        tokens = latest.get("total_input_tokens", 0)
        step = latest.get("step", 0)
        epochs = f"{latest.get('epoch', 0)} / {configs[stage]['sft']['epochs']}"
        loss = f"{latest['loss']:.4f}" if latest else "—"
        validation = f"{best['loss']:.4f}（第 {best['step']} 步）" if best else "—"
        testing = f"[{test['loss']:.4f}]({stage}/test.json)" if test else "—"
        lines.append(
            f"| {label} | {status} | {epochs} | {tokens:,} / {budgets[stage]:,} | {step} | {loss} | {validation} | {testing} |"
        )
    stamp = datetime.now(zone).strftime("%Y-%m-%d %H:%M:%S %Z")
    refresh = "最终记录" if failed or len(tests) == len(tails) else f"每 {interval} 秒更新"
    settings = next(iter(configs.values()))
    device = settings["device"]
    hardware = "CPU" if device == "cpu" else f"物理 GPU {device.partition(':')[2] or '1'}"
    lines += [
        "",
        f"更新时间 {stamp} · {refresh}",
        "",
        f"{hardware} · {settings['precision'].upper()} · micro-batch {settings['batch_size']} × "
        f"梯度累积 {settings['grad_accum']}",
        "",
    ]
    if chart:
        lines += ["## 损失曲线", "", "![训练与验证损失](loss.png)", "",
                  "训练曲线每 5 步按目标 Token 数加权，验证曲线来自固定留出集。", ""]
    return "\n".join(lines)


def watch_sft_progress(run, config, *, once=False):
    run = run.resolve()
    interval, plot_interval = config["interval_seconds"], config["plot_interval_seconds"]
    if min(interval, plot_interval) < 1:
        raise ValueError("Progress refresh intervals must be positive")
    zone = ZoneInfo(config["timezone"])
    stages = next(((tag,) for tag in ("psi", "mixed") if (run / f"{tag}-config.yaml").is_file()), ("stage1", "stage2"))
    configs = {stage: load("sft", run / f"{stage}-config.yaml") for stage in stages}
    budgets = {}
    for stage, settings in configs.items():
        manifest = read_json(project_path(settings["data"]) / "manifest.json")
        budgets[stage] = sum(g["input_tokens"] for g in manifest["splits"]["train"]["genres"].values())
        budgets[stage] *= settings["sft"]["epochs"]
    tails = {stage: MetricsTail(run / stage / "metrics.jsonl") for stage in stages}
    document, image = run / "训练进度.md", run / "loss.png"
    with (run / ".progress.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plotted, last_plot = None, 0.0
        while True:
            revisions = tuple(tail.update() if tail.path.is_file() else None for tail in tails.values())
            tests = {stage: read_json(path) for stage in stages if (path := run / stage / "test.json").is_file()}
            complete = len(tests) == len(stages)
            exit_status = run / "workflow-exit"
            failed = exit_status.is_file() and exit_status.read_text().strip() != "0"
            now = time.monotonic()
            if revisions != plotted and (once or complete or now - last_plot >= plot_interval):
                plot_sft_losses(image, tails)
                plotted, last_plot = revisions, now
            content = render_sft_progress(run, tails, configs, budgets, tests, zone, interval, image.is_file(), failed)
            with atomic_file(document) as temporary:
                temporary.write_text(content, encoding="utf-8")
            if once or complete or failed:
                break
            time.sleep(interval)
    return {"document": str(document), "loss_plot": str(image)}
