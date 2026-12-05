# Changelog

## 0.1.3 — 2026-11-30

- Make capture-extra installation explicit, reject dependency-bypassing demo installs, ship every documentation-checker input, and control closed-stdout help/version/report failures.

- Pin build, setuptools and wheel versions in CI so no-isolation builds use the validated PEP 639 license metadata implementation on every supported Python lane.

## Unreleased

## 0.2.0 — 2026-11-30

- Generalize dense CPU capture, validation, and reporting from float32 to float16/bfloat16/float64, integer, and bool tensors using each tensor's recorded `element_size`.
- Compute exact byte offsets and overlap for cross-dtype storage views and unaligned wrappers, while keeping sparse/meta/subclass rejection and `stridelens.snapshot.v1` rendering compatibility.
- Add a real Linear + BatchNorm layout-only example, cross-dtype browser regressions, bilingual documentation, and CI coverage for `v*` tags.

## 0.1.2 — 2026-11-28

- Align public governance, bilingual quickstarts, issue templates, documentation validation, and immutable CI Action pins.
- Record producer provenance from the package version and expose pair evidence in an accessible visible table column.
- Regenerate the public demo and release evidence for the current source.
- Current source version. Publication status and supported environments are documented in [README.md](README.md).

## 0.1.1

- Current source version. Publication status and supported environments are documented in [README.md](README.md).
