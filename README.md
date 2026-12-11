# StrideLens

[![CI](https://github.com/gedouluhui/stride-lens/actions/workflows/ci.yml/badge.svg)](https://github.com/gedouluhui/stride-lens/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/tag/gedouluhui/stride-lens?label=release&sort=semver)](https://github.com/gedouluhui/stride-lens/releases)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://github.com/gedouluhui/stride-lens/blob/main/pyproject.toml)
[![License](https://img.shields.io/github/license/gedouluhui/stride-lens)](LICENSE)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/gedouluhui/stride-lens/badge)](https://securityscorecards.dev/viewer/?uri=github.com/gedouluhui/stride-lens)



![Recorded terminal session](docs/assets/demo.svg)

*The demo captures a small model, its transposes and its column views, then compares every pair for byte-level overlap. Nine of the twenty-one pairs read the same bytes; the rest are independent copies. Paths shortened; every other character is the recorded output. Raw transcript: [docs/assets/demo.txt](docs/assets/demo.txt).*

**Your tensors can share storage without sharing a single element. See the difference.**

StrideLens reads real PyTorch CPU tensors and produces a self-contained, interactive layout report. Trace an index to its storage-relative byte offset, see broadcast aliases, compare slices, and inspect actual `view()` attempts. No model is required; GPU, API key, server, and remote assets are not used.

```python
import torch
from stridelens import capture, write_report

x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
report = capture({"even": x[:, ::2], "odd": x[:, 1::2]})
print(report["pairs"][0])
# same_storage_region=True, overlap='no', overlap_bytes=0
write_report(report, "layout.html")
```

Open `layout.html` locally. Select a tensor, click a logical element, or enter its index. All addresses are relative to anonymous storage regions; tensor values and raw process addresses are not exported.

## Install

### Install from GitHub Release

```sh
python -m pip install "https://github.com/gedouluhui/stride-lens/releases/download/v0.2.0/stridelens-0.2.0-py3-none-any.whl"
```

Requires Python 3.10+. The wheel has no runtime dependencies; this command installs the wheel attached to the v0.2.0 GitHub Release. No PyPI publication is claimed.

Capturing live tensors requires the optional PyTorch dependency. Install the CPU build separately:

```sh
python -m pip install "torch>=2.5,<3" --index-url https://download.pytorch.org/whl/cpu
```

PyTorch remains optional when rendering saved evidence. For browser checks, the separate `browser` extra remains available.

### Install from a source checkout (alternative)

```sh
git clone https://github.com/gedouluhui/stride-lens.git
cd stride-lens
python -m pip install '.[capture]'
```

The `capture` extra installs the optional CPU-compatible PyTorch dependency.

## Try it

From a checkout, in your own Python environment:

```sh
python -m pip install '.[capture]'
python -m stridelens demo --out demo.html --json demo.json
```

The demo uses seven synthetic tensors, including disjoint slices, a real reshape copy, a zero-stride broadcast, and an empty view. You can also download [the generated demo HTML](docs/demo.html) and open it locally without installing anything.

Rendering saved evidence does **not** import PyTorch:

```sh
python -m stridelens render demo.json --out another-report.html
```

Existing outputs are protected; add `--force` only when you intend to replace them. HTML and JSON writes are individually atomic, not a multi-file transaction.

## Real Linear + BatchNorm example

Run an actual `torch.nn.Linear` → `torch.nn.BatchNorm1d` forward pass in eval mode and capture its input, output, parameters, and buffers:

```sh
python examples/linear_batchnorm.py --out linear-batchnorm.html --json linear-batchnorm.json
```

The example explicitly detaches parameters before capture. Its JSON contains layout metadata only: no tensor values, state-dict payload, model/source code, or raw process addresses. The HTML is self-contained and works offline.

## Investigate a view

```python
snapshot = capture(
    {"transpose": x.t(), "strided slice": x[:, ::2]},
    view_requests={"transpose": [-1], "strided slice": [-1]},
)
# Flattening the transpose is rejected by PyTorch.
# The noncontiguous strided slice can still be viewed as [6].
write_report(snapshot, "views.html")
```

View attempts call real `tensor.view()` and never automatically make a contiguous copy. Adjacent merge barriers explain stride discontinuities; they are not a complete causal diagnosis for every rejected view. Named tensors, for example, may reject a view for another reason.

## What the evidence means

| Report field | Meaning |
|---|---|
| Same storage region | Same nonempty base pointer and byte extent during one live capture; not Python object identity |
| Overlap: yes/no | Exact addressed-byte intersection, or a proof from disjoint bounds/empty tensors |
| Overlap: unknown | Enumeration was capped; this is **not** a no-overlap result |
| Internal overlap | Multiple logical indices address the same bytes; exact only when enumerated |
| Element size | Bytes per element recorded from each tensor; all offset and overlap arithmetic uses it |
| Offsets | Bytes from the tensor's storage start, not absolute memory addresses |

Different external storage wrappers can still overlap, including unaligned buffers. Pair analysis accounts for bytes, rather than merely comparing first-element pointers or storage IDs. Cross-dtype views of one allocation are supported: for example, a float32 tensor and its float64/uint8 views can partially overlap, and the reported count is the exact shared-byte intersection when enumerated.

## Deliberate limits

- Accepts exact `torch.Tensor`, CPU, strided float16/bfloat16/float32/float64, integer (including uint8 and newer unsigned integer dtypes when available), and bool. No CUDA, sparse, quantized, meta, complex/float8, conjugate/negative flags, or tensor subclasses. Explicitly use `parameter.detach()` if appropriate; StrideLens does not do it silently.
- At most 32 tensors, 16 axes, 128-character names. Enumeration defaults to at most 4,096 elements per tensor; `max_elements` can lower that limit. Large tensors retain metadata and conservative pair conclusions.
- The page displays 64 logical cells at a time. Enter any valid index above the grid to select it and jump to its page; Previous/Next browse contiguous index ranges. Use Left/Right and Home/End from the grid's single keyboard entry. Display paging never changes the analysis budget.
- No tensor values, model/source code, or raw addresses are exported automatically. **Names and shapes remain metadata you may consider sensitive.** Choose labels carefully before sharing.
- JSON validation checks types, bounds, view-address sequence equivalence even beyond the enumeration budget, exact same-region byte-interval intersections at each recorded element size, and consistency of pair conclusions involving provably identical address sets. The view check uses a bounded symbolic floor-sum representation, not element sampling. It cannot authenticate who created a snapshot or independently prove missing cross-region addresses. Reports are not signed attestations. The snapshot schema remains `stridelens.snapshot.v1`; existing v1 reports, including earlier float32-only captures, still render.
- This is not a profiler: no GPU allocation timeline, kernel-copy detection, latency measurement, or speedup claim.

Python 3.10+ is the supported syntax floor. Local behavior was exercised on Python 3.12.3 / torch 2.12.0+cpu. Other versions and real-user usefulness require independent verification; a workflow file alone is not a successful CI run.

## Why not another tensor visualizer?

[Interactive tensor-layout explanations](https://guillesanbri.com/tensor-layouts/) are excellent for learning. [PyTorch memory tools](https://pytorch.org/blog/understanding-gpu-memory-1/) address allocation history. StrideLens focuses on a small, shareable report from **your actual tensors**, with bounded byte-overlap conclusions and explicit uncertainty. If printing `shape` and `stride()` already answers your question, use that simpler solution.

## Development and verification

```sh
python -m pip install build setuptools wheel
python scripts/verify.py
python -m build --no-isolation
python scripts/check_sdist.py dist/stridelens-0.2.0.tar.gz
python examples/linear_batchnorm.py --out linear-batchnorm.html --json linear-batchnorm.json
```

Optional real-browser regression (fresh isolated contexts, no shared profile):

```sh
python -m pip install '.[browser]'
python -m playwright install chromium
python scripts/check_browser.py
# Or use an already installed Edge, without downloading a browser:
python scripts/check_browser.py --channel msedge
```

The browser check exercises 360/1280px viewports, arbitrary-index paging, keyboard navigation, visible/accessible labels, reduced-motion controls, unsafe labels, and a real JSON download saved inside a temporary project directory. Missing browser dependencies fail explicitly, rather than count as passing tests.

The tests use real CPU tensors, direct scalar addresses as an independent mapping reference, every supported dense dtype family, cross-dtype and unaligned shared buffers, known disjoint/overlapping cases, legacy v1 snapshots, a real Linear/BatchNorm forward pass, malformed reports, and CLI subprocesses. Review regressions include empty huge-axis allocation and contradictory metadata. Tests are not a proof of correctness or a measure of adoption.

To contribute: open an Issue with a minimal **synthetic** tensor example, torch/Python version, expected outcome, and actual result. Never include private weights or raw memory dumps. Add a failing regression test before changing behavior. Be respectful and focus discussion on reproducible evidence; maintainers may remove abusive or unrelated content.

## 中文简介

把真实 CPU 张量的形状、步长和共享关系变成可离线打开的交互报告。区分“同一存储”与“实际重叠”，用真实 PyTorch 验证 view 请求；默认不导出张量值或原始内存地址。大张量超出枚举预算时明确显示未知，不宣称测得显存或性能优势。

## License and provenance

MIT. Original implementation developed with AI assistance and reviewed through explicit regression tests. PyTorch is an optional separately installed dependency, not bundled. The linked explanatory articles and upstream projects are references, not code/assets copied into this repository.

## Quickstart and support

### Problem
Show whether real CPU tensors share storage, actually overlap, or can be viewed, without exporting tensor values or raw addresses.

### Install
```sh
python -m pip install '.[capture]'
```

### Success
```sh
python -m stridelens demo --out demo.html --json demo.json
```
Expected: The synthetic tensor demo completes and writes local HTML/JSON evidence; exit 0.

### Deliberate failure
```sh
python -m stridelens render missing-report.json --out should-not-exist.html
```
Expected: A missing input is rejected with a nonzero exit and no report is published.

### Evidence and coverage boundaries
Evidence uses real CPU tensors, direct scalar-address oracles, known overlap/disjoint cases, malformed reports, CLI subprocesses, and optional real-browser checks. Conclusions are bounded by the enumeration budget; unknown is not treated as no overlap. This is not a profiler or a GPU measurement tool.

### Support status
Version 0.2.0 supports Python 3.10+ and exact CPU strided torch.Tensor inputs for float16/bfloat16/float32/float64, integer, and bool dtypes. Local behavior was exercised on Python 3.12.3 with torch 2.12.0+cpu; PyTorch is optional for rendering saved evidence. Maintenance is best-effort with no SLA.

### Limitations
CUDA, sparse, quantized, meta, complex/float8, conjugate/negative, and tensor subclasses are unsupported. Defaults cap 32 tensors, 16 axes, and 4,096 enumerated elements per tensor. Names and shapes remain potentially sensitive metadata.
