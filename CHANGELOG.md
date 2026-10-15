# Changelog

All notable changes to dopeval are documented in this file.

## 0.1.0 - 2026-10-15

- Added the provider-independent public framework for defining suites, running eval and holdout splits, gating results against committed baselines, and replaying artifacts.
- Added equivalent `dopeval` and `python -m dopeval` command forms for inspection, evaluation, holdout, baseline creation, and baseline comparison.
- Added strict inline typing for the supported Python API and custom result-codec protocol.
- Added standalone user and contributor documentation, including optional DeepEval evaluator and guarded prompt-improvement guidance.
- Preserved existing suite, baseline, artifact, replay, exception, ordering, and timing compatibility, including reads of pre-timing artifacts.
- Added reproducible formatting, linting, strict type-checking, test, distribution, and installed-wheel verification across supported Python versions.
