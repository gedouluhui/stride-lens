"""Capture a real Linear + BatchNorm forward pass without exporting values or addresses."""
import argparse
import json
from pathlib import Path

from stridelens import capture, write_report
from stridelens.report import atomic_write


def build_example():
    """Build and run a deterministic CPU model; return the model, input, and output."""
    import torch

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        linear = torch.nn.Linear(4, 3)
        batchnorm = torch.nn.BatchNorm1d(3)
    model = torch.nn.Sequential(linear, batchnorm).eval()
    with torch.no_grad():
        linear.weight.fill_(1234567.0)
        linear.bias.fill_(2345678.0)
        batchnorm.running_mean.fill_(3456789.0)
    inputs = torch.tensor([[8675309.0, 11.0, 12.0, 13.0],
                           [21.0, 22.0, 23.0, 24.0]], dtype=torch.float32)
    with torch.no_grad():
        output = model(inputs)
    return model, inputs, output


def linear_batchnorm_snapshot() -> dict:
    """Return layout-only evidence for real model parameters, buffers, and activations."""
    model, inputs, output = build_example()
    linear, batchnorm = model[0], model[1]
    tensors = {
        'input': inputs,
        'linear.weight': linear.weight.detach(),
        'linear.bias': linear.bias.detach(),
        'batchnorm.weight': batchnorm.weight.detach(),
        'batchnorm.bias': batchnorm.bias.detach(),
        'batchnorm.running_mean': batchnorm.running_mean.detach(),
        'batchnorm.running_var': batchnorm.running_var.detach(),
        'batchnorm.num_batches_tracked': batchnorm.num_batches_tracked.detach(),
        'output': output,
    }
    return capture(tensors, view_requests={'output': [-1]})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='linear-batchnorm.html')
    parser.add_argument('--json', dest='json_out', default='linear-batchnorm.json')
    parser.add_argument('--force', action='store_true', help='replace existing outputs explicitly')
    args = parser.parse_args(argv)
    outputs = [Path(args.out), Path(args.json_out)]
    if len({path.resolve() for path in outputs}) != len(outputs):
        parser.error('HTML and JSON output paths must differ')
    if not args.force and any(path.exists() for path in outputs):
        parser.error('output exists; use --force to replace it')
    snapshot = linear_batchnorm_snapshot()
    write_report(snapshot, args.out, overwrite=args.force)
    atomic_write(args.json_out, json.dumps(snapshot, indent=2, ensure_ascii=True, allow_nan=False) + '\n',
                 overwrite=args.force)
    print('Layout evidence written. Tensor values and raw addresses were not exported.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
