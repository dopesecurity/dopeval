"""Render semantic differences between approved evaluation baselines.

Compare a working baseline file with the version committed at a git ref:
    python -m dopeval.baseline_diff --baseline <path> --base-ref main
"""

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path
from statistics import fmean
from typing import Literal, TypedDict, cast

from dopeval.baseline import baseline_bucket


class BaselineMeta(TypedDict, total=False):
    prompt_sha256: str
    corpus_sha256: str
    corpus_count: int
    runs: int
    judge: str
    model: str
    reasoning_effort: str
    test_fingerprints: dict[str, str]
    case_fingerprints: dict[str, str]


Evidence = dict[str, bool | float]
Tests = dict[str, dict[str, Evidence]]
LegacyBucket = dict[str, list[str]]


class LegacyCheckAggregate(TypedDict):
    accuracy: float


class LegacyAggregate(TypedDict):
    per_check: dict[str, LegacyCheckAggregate]


class Baseline(TypedDict, total=False):
    meta: BaselineMeta
    tests: Tests
    gate: LegacyBucket
    backlog: LegacyBucket
    flaky: LegacyBucket
    aggregate: LegacyAggregate


NoteBlock = tuple[Literal["note"], str]
TableBlock = tuple[Literal["table"], str, list[str], list[list[str]]]
ListBlock = tuple[Literal["list"], str, list[str]]
Block = NoteBlock | TableBlock | ListBlock


def _num(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _delta(previous: int | float | None, current: int | float | None) -> str:
    if previous is None or current is None:
        return "-"
    if isinstance(previous, int) and isinstance(current, int):
        return f"{current - previous:+d}"
    return f"{current - previous:+.3f}"


def _test_fingerprints(meta: BaselineMeta) -> dict[str, str]:
    # TODO(#5036): Drop case_fingerprints once main contains a renamed baseline.
    return meta.get("test_fingerprints", meta.get("case_fingerprints", {}))


def _test_metric_statuses(baseline: Baseline) -> dict[tuple[str, str], str]:
    # TODO(#5036): Remove the legacy branch once main contains the native baseline.
    if "tests" not in baseline:
        statuses: dict[tuple[str, str], str] = {}
        for metrics_by_test, bucket in (
            (baseline.get("gate", {}), "stable_pass"),
            (baseline.get("backlog", {}), "stable_fail"),
            (baseline.get("flaky", {}), "flaky"),
        ):
            for test_id, metrics in metrics_by_test.items():
                for metric_name in metrics:
                    statuses[(test_id, metric_name)] = bucket
        return statuses
    return {
        (test_id, metric_name): baseline_bucket(evidence)
        for test_id, metrics in baseline["tests"].items()
        for metric_name, evidence in metrics.items()
    }


def _bucket_counts(statuses: dict[tuple[str, str], str]) -> dict[str, int]:
    counts = Counter(statuses.values())
    return {
        bucket: counts[bucket] for bucket in ("stable_pass", "stable_fail", "flaky")
    }


def _metric_values(baseline: Baseline) -> dict[str, float]:
    # TODO(#5036): Remove the legacy branch once main contains the native baseline.
    if "tests" not in baseline:
        return {
            metric_name: aggregate["accuracy"]
            for metric_name, aggregate in baseline.get("aggregate", {})
            .get("per_check", {})
            .items()
        }
    values: dict[str, list[float]] = {}
    for metrics in baseline["tests"].values():
        for metric_name, evidence in metrics.items():
            value = evidence.get("score", float(evidence["passed"]))
            values.setdefault(metric_name, []).append(value)
    return {metric: fmean(observations) for metric, observations in values.items()}


def build_blocks(previous: Baseline, current: Baseline) -> list[Block]:
    """Compare two baselines and return renderable diff blocks.

    Blocks cover configuration, bucket counts, per-metric values, bucket
    transitions, and added, removed, or changed tests.
    """
    pm, cm = previous.get("meta", {}), current.get("meta", {})
    blocks: list[Block] = []

    if pm.get("corpus_count") != cm.get("corpus_count"):
        blocks.append(
            (
                "note",
                "WARNING: corpus scope changed (test count differs); aggregate "
                "deltas are not directly comparable.",
            )
        )
    elif pm.get("corpus_sha256") != cm.get("corpus_sha256"):
        blocks.append(
            (
                "note",
                "NOTE: corpus content changed at the same test count; per-metric "
                "deltas are comparable.",
            )
        )

    settings: list[tuple[str, object, object]] = [
        ("prompt SHA", pm.get("prompt_sha256"), cm.get("prompt_sha256")),
        ("corpus SHA", pm.get("corpus_sha256"), cm.get("corpus_sha256")),
        ("corpus tests", pm.get("corpus_count"), cm.get("corpus_count")),
        ("runs", pm.get("runs"), cm.get("runs")),
        ("judge", pm.get("judge"), cm.get("judge")),
        ("model", pm.get("model"), cm.get("model")),
        (
            "reasoning effort",
            pm.get("reasoning_effort"),
            cm.get("reasoning_effort"),
        ),
    ]
    blocks.append(
        (
            "table",
            "Configuration",
            ["setting", "base", "working", "changed"],
            [
                [
                    name,
                    (str(old)[:12] if old is not None else "-"),
                    (str(new)[:12] if new is not None else "-"),
                    "yes" if old != new else "no",
                ]
                for name, old, new in settings
            ],
        )
    )

    ps = _test_metric_statuses(previous)
    cs = _test_metric_statuses(current)
    pb = _bucket_counts(ps)
    cb = _bucket_counts(cs)
    blocks.append(
        (
            "table",
            "Buckets (test/metric pairs)",
            ["bucket", "base", "working", "delta"],
            [
                [b, _num(pb.get(b)), _num(cb.get(b)), _delta(pb.get(b), cb.get(b))]
                for b in ("stable_pass", "stable_fail", "flaky")
            ],
        )
    )

    pp = _metric_values(previous)
    cp = _metric_values(current)
    blocks.append(
        (
            "table",
            "Per-metric baseline values",
            ["metric", "base", "working", "delta"],
            [
                [
                    metric,
                    _num(pp.get(metric)),
                    _num(cp.get(metric)),
                    _delta(
                        pp.get(metric),
                        cp.get(metric),
                    ),
                ]
                for metric in sorted(set(pp) | set(cp))
            ],
        )
    )

    transitions = Counter(
        (ps.get(pair, "absent"), cs.get(pair, "absent"))
        for pair in set(ps) | set(cs)
        if ps.get(pair) != cs.get(pair)
    )
    blocks.append(
        (
            "table",
            f"Test/metric bucket transitions: {sum(transitions.values())}",
            ["from", "to", "pairs"],
            [
                [old, new, str(n)]
                for (old, new), n in sorted(transitions.items(), key=lambda x: -x[1])
            ],
        )
    )

    previous_pairs = set(ps)
    current_pairs = set(cs)
    added_pairs = sorted(current_pairs - previous_pairs)
    removed_pairs = sorted(previous_pairs - current_pairs)
    blocks.append(
        (
            "list",
            f"Added test/metric associations: {len(added_pairs)}",
            [f"{test_id}: {metric}" for test_id, metric in added_pairs],
        )
    )
    blocks.append(
        (
            "list",
            f"Removed test/metric associations: {len(removed_pairs)}",
            [f"{test_id}: {metric}" for test_id, metric in removed_pairs],
        )
    )

    previous_fingerprints = _test_fingerprints(pm)
    current_fingerprints = _test_fingerprints(cm)
    previous_tests = set(previous_fingerprints)
    current_tests = set(current_fingerprints)
    added = sorted(current_tests - previous_tests)
    removed = sorted(previous_tests - current_tests)
    changed = sorted(
        test_id
        for test_id in previous_tests & current_tests
        if previous_fingerprints[test_id] != current_fingerprints[test_id]
    )
    blocks.append(("list", f"Added tests: {len(added)}", added))
    blocks.append(("list", f"Removed tests: {len(removed)}", removed))
    blocks.append(("list", f"Changed test inputs: {len(changed)}", changed))
    return blocks


def _text_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    cells = [headers] + (rows or [["-"] * len(headers)])
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    lines = ["  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))]
    lines.append("  ".join("-" * w for w in widths))
    lines.extend("  ".join(v.ljust(widths[i]) for i, v in enumerate(r)) for r in rows)
    return lines


def render_text(blocks: list[Block]) -> str:
    """Render diff blocks as plain text."""
    lines = ["Baseline semantic diff (base -> working)", ""]
    for block in blocks:
        if block[0] == "note":
            lines += [block[1], ""]
        elif block[0] == "table":
            _, title, headers, rows = block
            lines += [title, *_text_table(headers, rows), ""]
        elif block[0] == "list":
            _, title, items = block
            lines += [title, *(f"  {c}" for c in items), ""]
    return "\n".join(lines).rstrip() + "\n"


def render_markdown(blocks: list[Block]) -> str:
    """Render diff blocks as Markdown."""
    lines = ["### Baseline semantic diff (base → working)", ""]
    for block in blocks:
        if block[0] == "note":
            lines += [f"> {block[1]}", ""]
        elif block[0] == "table":
            _, title, headers, rows = block
            lines += [f"#### {title}", ""]
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("| " + " | ".join("---" for _ in headers) + " |")
            lines += ["| " + " | ".join(row) + " |" for row in rows]
            lines.append("")
        elif block[0] == "list":
            _, title, items = block
            lines += [f"**{title}**", ""]
            lines += [f"- {c}" for c in items]
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_diff(previous: Baseline, current: Baseline, fmt: str = "text") -> str:
    """Render a semantic diff between two baselines as ``text`` or ``markdown``."""
    blocks = build_blocks(previous, current)
    return render_markdown(blocks) if fmt == "markdown" else render_text(blocks)


def load_git_baseline(*, path: Path, ref: str) -> Baseline:
    """Load the baseline at ``path`` as committed at git ``ref``.

    Raises:
        SystemExit: If git cannot show the file at ``ref``.
    """
    result = subprocess.run(
        ["git", "-C", str(path.parent), "show", f"{ref}:./{path.name}"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SystemExit(result.stderr.strip() or f"no baseline at {ref}")
    return cast(Baseline, json.loads(result.stdout))


def main() -> None:
    """Print the semantic diff between a baseline file and its committed version."""
    parser = argparse.ArgumentParser(
        description="Diff a working baseline against its version at a git ref."
    )
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--base-ref", default="main")
    parser.add_argument("--format", choices=["text", "markdown"], default="text")
    args = parser.parse_args()
    previous = load_git_baseline(path=args.baseline.resolve(), ref=args.base_ref)
    current = cast(Baseline, json.loads(args.baseline.read_text()))
    print(render_diff(previous, current, args.format), end="")


if __name__ == "__main__":
    main()
