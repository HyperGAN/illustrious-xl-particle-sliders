import argparse
import json
from pathlib import Path

from .model import download


def main(argv=None, *, provider=None):
    import sys
    argv = sys.argv[1:] if argv is None else list(argv)
    if any(arg == "--vibe" or arg.startswith("--vibe=") for arg in argv):
        from particle_sliders_vibe.image_cli import entry

        def host(model):
            from .vibe import VibeHost
            return VibeHost(model)

        return entry(
            argv,
            product="illustrious-xl-particle-sliders",
            env_model="ILLUSTRIOUS_MODEL",
            default_model="/mnt/nvme/sliders/model-cache/illustrious-xl-v2.0",
            host_factory=host,
            provider=provider,
        )
    p = argparse.ArgumentParser(prog="illustrious-xl-particle-sliders")
    cmds = p.add_subparsers(dest="command", required=True)
    fetch = cmds.add_parser("download")
    fetch.add_argument("model")
    draw = cmds.add_parser("render")
    train = cmds.add_parser("train")
    for command in [draw, train]:
        command.add_argument("model")
        command.add_argument("prompt")
        command.add_argument("output", type=Path)
        command.add_argument("--seed", type=int, default=31)
        command.add_argument("--size", type=int, default=768)
        command.add_argument("--steps", type=int, default=20)
    train.add_argument("--treatment", required=True)
    train.add_argument("--updates", type=int, default=1)
    train.add_argument("--export-policy", choices=("paired-up-v2", "raw"), default="paired-up-v2")
    draw.add_argument("--adapter")
    draw.add_argument("--strength", type=float)
    draw.add_argument("--step-gains", type=json.loads)
    p.epilog = 'Train a visual effect slider with --vibe "pirate captain". Use --vibe PHRASE --help for its options.'
    args = p.parse_args(argv)
    if args.command == "download":
        download(args.model)
        return
    from .runtime import Runtime
    runtime = Runtime(args.model)
    profile = dict(seed=args.seed, size=args.size, steps=args.steps)
    if args.command == "train":
        from .training import fit
        return fit(runtime, args.prompt, args.treatment, args.output, updates=args.updates,
                   export_policy=args.export_policy, **profile)
    if args.adapter:
        runtime.load_raw(args.adapter)
    strength = float(bool(args.adapter)) if args.strength is None else args.strength
    image, schedule = runtime.render(args.prompt, strength=strength, gains=args.step_gains, **profile)
    from PIL.PngImagePlugin import PngInfo
    meta = PngInfo()
    meta.add_text("illustrious_schedule", json.dumps(schedule))
    with args.output.open("xb") as f:
        image.save(f, format="PNG", pnginfo=meta)


if __name__ == "__main__":
    main()
