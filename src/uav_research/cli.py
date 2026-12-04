"""Commands for the published UAV policy experiment."""
import argparse
import json

from .config import load_config
from .runtime import resolve_output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train', help='Train or resume one online policy')
    train.add_argument('--config', required=True)
    train.add_argument('--resume')
    train.add_argument('--device')
    evaluate = commands.add_parser('evaluate', help='Evaluate one frozen model on validation scenes')
    evaluate.add_argument('--checkpoint', required=True)
    evaluate.add_argument('--device', default='cpu')
    evaluate.add_argument('--moment-repeats', type=int, default=64)
    export = commands.add_parser('export-actor', help='Export a model for local execution')
    export.add_argument('--checkpoint', required=True)
    for command in (train, evaluate, export):
        command.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    output = resolve_output(args.output)
    if args.command == 'train':
        from .diffusion_dppo.config import DppoConfig
        from .diffusion_dppo.runner import train_online

        cfg = load_config(args.config)
        if not isinstance(cfg, DppoConfig) or not cfg.diffusion.ablation:
            parser.error('Use a final paper experiment config')
        if args.device:
            cfg.run.device = args.device
        cfg.validate()
        result = train_online(cfg, output, resume=args.resume)
    elif args.command == 'evaluate':
        from .diffusion_dppo.report import evaluate_checkpoint

        result = evaluate_checkpoint(args.checkpoint, output, device=args.device,
                                     moment_repeats=args.moment_repeats)['summary']
    else:
        from .diffusion_dppo.runner import export_actor

        result = export_actor(args.checkpoint, output)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
