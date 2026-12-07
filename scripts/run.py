#!/usr/bin/env python3
"""TinyPoet-MoE data preparation, training, and generation."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.loader import load, project_path
from core.runtime import configure_device


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tokenizer", help="build the pinned tokenizer")
    commands.add_parser("prepare", help="normalize verse and split duplicate groups")
    prepare = commands.add_parser("prepare-mixed", help="pack the pretraining corpus")
    prepare.add_argument("--verse-only", action="store_true", help="prepare only the verse splits")

    pretrain = commands.add_parser("pretrain", help="run or resume both Luna V1 pretraining windows")
    pretrain.add_argument("--run-name", required=True)
    sft = commands.add_parser("sft", help="run or resume Luna V1 SFT and evaluate the best checkpoint")
    sft.add_argument("--run-name", required=True)
    sft.add_argument("--init", type=Path, help="500M best checkpoint (defaults to the published training source)")

    mixed = commands.add_parser("pretrain-mixed", help="run, benchmark, or resume one pretraining window")
    mixed_source = mixed.add_mutually_exclusive_group()
    mixed_source.add_argument("--resume", type=Path, help="resume an existing run's last.pt")
    mixed_source.add_argument("--extend-from", type=Path, help="extend a completed run from its last.pt")
    mixed.add_argument("--run-name")
    mixed.add_argument("--benchmark", type=int, metavar="STEPS", help="time each sampling phase without saving weights")

    verse = commands.add_parser("pretrain-verse", help="run a small verse-only training or overfit check")
    verse.add_argument("--overfit", type=int, metavar="WORKS")
    tune = commands.add_parser("sft-step", help="run the SFT training engine with an explicit configuration")
    tune.add_argument("--init", type=Path)
    for command in (verse, tune):
        command.add_argument("--routing", choices=("fixed", "learned"))
        command.add_argument("--resume", type=Path)
        command.add_argument("--run-name")

    for name, help_text in (("watch", "monitor a pretraining window"), ("watch-sft", "monitor an SFT run")):
        monitor = commands.add_parser(name, help=help_text)
        monitor.add_argument("--run", type=Path, required=True)
        monitor.add_argument("--once", action="store_true")

    evaluate = commands.add_parser("evaluate", help="measure loss on a held-out split")
    evaluate.add_argument("--split", choices=("val", "test"))
    evaluate.add_argument("--output", type=Path)
    meter = commands.add_parser("evaluate-meter", help="generate and check the frozen Luna V1 benchmark questions")
    meter.add_argument("--cases", type=Path, help="frozen V1 question report")
    meter.add_argument("--limit", type=int, help="evaluate only the first N questions for a smoke check")
    meter.add_argument("--output", type=Path, required=True, help="write a new JSON report")
    generate = commands.add_parser("generate", help="generate poetry with a trained checkpoint")
    generate.add_argument("--genre", choices=("shi", "ci", "qu"), help="required for verse-only checkpoints")
    generate.add_argument("--task")
    generate.add_argument("--meter-template", type=Path, help="UTF-8 file containing a complete template")
    generate.add_argument("--title")
    generate.add_argument("--tune")
    generate.add_argument("--form")
    for command in (evaluate, meter, generate):
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--tokenizer", type=Path, help="override the checkpoint's tokenizer directory")
    for command in (pretrain, sft, mixed, verse, tune, evaluate, meter, generate):
        command.add_argument("--device", help="cpu or cuda:<physical index>")
    for command in commands.choices.values():
        command.add_argument("--config", type=Path)
    return parser, parser.parse_args()


def device_for(config, override):
    if override is not None:
        config["device"] = override
    return configure_device(config["device"])


def run(args):
    command = args.command
    if command == "pretrain":
        from train.pretraining import load_pretraining_config, run_pretraining

        config = load_pretraining_config(args.config)
        target = device_for(config, args.device)
        return run_pretraining(config, target, args.run_name)
    if command == "sft":
        from train.sft_workflow import load_sft_config, run_sft_workflow

        config = load_sft_config(args.config)
        target = device_for(config, args.device)
        return run_sft_workflow(config, target, run_name=args.run_name, init=args.init)
    if command == "pretrain-mixed":
        from train.pretraining import load_pretraining_config

        if args.config is None:
            config = load_pretraining_config()
            config.pop("continuation")
        else:
            config = load("pretrain_mixed", args.config)
        target = device_for(config, args.device)
        from train.mixed_pretrain import train_mixed

        return train_mixed(config, target, resume=args.resume, extend_from=args.extend_from,
                           run_name=args.run_name, benchmark=args.benchmark)
    if command in {"pretrain-verse", "sft-step"}:
        config = load("train", args.config)
        target = device_for(config, args.device)
        from train.train import train

        stage = "pretrain" if command == "pretrain-verse" else "sft"
        directory = train(config, target, stage, init=getattr(args, "init", None), resume=args.resume,
                          run_name=args.run_name, overfit=getattr(args, "overfit", None), routing=args.routing)
        return {"run_directory": str(directory), "result": str(directory / "result.json")}
    if command in {"tokenizer", "prepare", "prepare-mixed", "watch", "watch-sft"}:
        configure_device("cpu")
        if command == "tokenizer":
            from model.tokenizer import build_tokenizer

            return build_tokenizer(load("tokenizer", args.config))
        if command == "prepare":
            from data.prepare import prepare

            return prepare(load("data", args.config))
        if command == "prepare-mixed":
            from data.mixed_pretrain import prepare_mixed

            config_path = args.config or project_path("configs/pretraining/data.yaml")
            return prepare_mixed(load("mixed_data", config_path), verse_only=args.verse_only)
        if command == "watch":
            from train.progress import watch_progress

            return watch_progress(args.run, load("progress", args.config), once=args.once)
        from train.sft_progress import watch_sft_progress

        return watch_sft_progress(args.run, load("progress", args.config), once=args.once)

    config = load("eval", args.config)
    target = device_for(config, args.device)
    if command == "evaluate":
        if args.split is not None:
            config["split"] = args.split
        from eval.eval import evaluate

        return evaluate(config, target, args.checkpoint, args.tokenizer, args.output)
    if command == "evaluate-meter":
        from eval.meter import evaluate_meter

        return evaluate_meter(config, target, args.checkpoint, args.tokenizer, cases_path=args.cases,
                              output_path=args.output, limit=args.limit)
    from inference.generate import generate

    return generate(config, target, args.checkpoint, args.tokenizer, args.genre, task=args.task,
                    title=args.title, tune=args.tune, form=args.form,
                    meter_template=args.meter_template.read_text(encoding="utf-8").strip() if args.meter_template else None)


def main():
    parser, args = arguments()
    try:
        result = run(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
