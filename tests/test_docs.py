import ast
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_ROOT = PROJECT_ROOT / "docs"
README = PROJECT_ROOT / "README.md"
DOC_NAMES = {
    "deepeval.md",
    "dopeval-reference.md",
    "suite-authoring.md",
    "suite-workflow.md",
}
ROOT_DOCUMENTS = (
    PROJECT_ROOT / "AGENTS.md",
    PROJECT_ROOT / "CONTRIBUTING.md",
    PROJECT_ROOT / "PATTERNS.md",
    README,
    PROJECT_ROOT / "SECURITY.md",
)
WORKFLOW_FORBIDDEN_TERMS = (
    "AWS",
    "seeded tenant",
    "analytics-agent",
    "agentic-search",
    "Athena",
    "inner-15",
    "holdout-73",
    "SYSTEM_PROMPT_TEMPLATE",
    "optimise",
    "optimize",
)
REJECTED_DOCUMENTATION = (
    "exact contract",
    "imperative framework",
    "immutable manifest",
    "complete example authoring code",
    "--test-id",
    "applies_to",
    "group_*",
)


def compact(text: str) -> str:
    return " ".join(text.split())


def documentation_text() -> str:
    return "\n".join((DOCS_ROOT / name).read_text() for name in sorted(DOC_NAMES))


def test_readme_routes_consumers_to_standalone_guides():
    assert {path.name for path in DOCS_ROOT.glob("*.md")} == DOC_NAMES

    readme = compact(README.read_text())
    routes = {
        "docs/suite-authoring.md": "build or materially change a suite",
        "docs/suite-workflow.md": "evaluate a change",
        "docs/dopeval-reference.md": "commands, APIs, gates",
        "docs/deepeval.md": "add an optional LLM judge",
    }
    for name, goal in routes.items():
        assert name in readme
        assert re.search(rf"\]\({re.escape(name)}\) — {goal}", readme)

    for contract in (
        "uv add --dev dopeval",
        "uv run dopeval suites/my_suite inspect --tests",
        "uv run dopeval suites/my_suite eval",
        "known failure can still satisfy a baseline regression gate",
        "from dopeval.codecs import ResultCodec",
        "from dopeval.suites import RunEnvironment",
    ):
        assert contract in README.read_text()


def test_guides_document_the_imperative_api_only():
    documentation = documentation_text()

    for obsolete in (
        "python -m agent_eval",
        "group_*.py",
        "applies_to=",
        "names=",
        "execute(test",
        "def tests(",
        "inventory",
        " promote",
        "promotion",
        "--force",
    ):
        assert obsolete not in documentation

    for contract in (
        "@dopeval.test",
        "@dopeval.execution",
        "@dopeval.metric",
        "@dopeval.batch_metric",
        "dopeval.TestSplits",
        "--from-artifacts",
        "baseline evidence metrics",
        "Outcome(value=",
    ):
        assert contract in documentation


def test_guides_preserve_evaluation_and_evidence_contracts():
    documentation = f"{documentation_text()}\n{README.read_text()}"
    workflow = compact((DOCS_ROOT / "suite-workflow.md").read_text())
    reference = compact((DOCS_ROOT / "dopeval-reference.md").read_text())

    for term in REJECTED_DOCUMENTATION:
        assert term not in documentation

    for definition in (
        "**flow** is the command-level operation",
        "**run** is one complete execution of the tests selected by a flow",
        "**execution** is the one system-under-test interaction",
    ):
        assert definition in reference

    for inspect_contract in (
        "suite membership with the evidence already committed",
        "does not run tests or the system",
        "cannot statically infer metric calls",
        "baseline evidence metrics",
    ):
        assert inspect_contract in reference

    for workflow_contract in (
        "complete eval corpus",
        "independent final check",
        "leaves the committed `baseline.json` in the suite directory unchanged",
        "remeasure saved system results without running the system again",
        "current metrics",
    ):
        assert workflow_contract in workflow


def test_authoring_example_matches_the_example_suite():
    authoring = (DOCS_ROOT / "suite-authoring.md").read_text()
    match = re.search(
        r"Here is the complete example code:\n\n```python\n(.*?)\n```",
        authoring,
        re.DOTALL,
    )
    assert match is not None

    documented = ast.parse(match.group(1))
    example = ast.parse((PROJECT_ROOT / "example" / "suite.py").read_text())
    if ast.get_docstring(example, clean=False) is not None:
        example.body = example.body[1:]

    assert ast.dump(documented, include_attributes=False) == ast.dump(example, include_attributes=False)


def test_suite_workflow_is_generic():
    workflow = (DOCS_ROOT / "suite-workflow.md").read_text()

    for term in WORKFLOW_FORBIDDEN_TERMS:
        assert term.casefold() not in workflow.casefold()

    for topic in (
        "eval",
        "holdout",
        "baseline",
        "manual",
        "replay",
        "inspect",
    ):
        assert topic in workflow.casefold()


def test_deepeval_recipe_and_improvement_guardrails_are_complete():
    guide = (DOCS_ROOT / "deepeval.md").read_text()
    match = re.search(
        r"Put this code.*?\n\n```python\n(.*?)\n```",
        guide,
        re.DOTALL,
    )
    assert match is not None
    ast.parse(match.group(1))

    for contract in (
        "from deepeval import evaluate",
        "from deepeval.metrics import GEval",
        "SingleTurnParams",
        ").test_results",
        "result.metrics_data",
        "Outcome(",
        "@dopeval.batch_metric",
        "https://deepeval.com/docs/evaluation-introduction",
        "https://deepeval.com/docs/vibe-coding",
        "https://deepeval.com/docs/prompt-optimization-introduction",
        "must never change tests, metrics, gates, expectations, holdout membership",
        "committed `baseline.json`",
        "holdout runs only after candidate selection",
        "manual, human-reviewed action",
    ):
        assert contract in guide

    assert "deepeval" not in (PROJECT_ROOT / "pyproject.toml").read_text().casefold()
    assert "does not depend on DeepEval or bundle an official DeepEval integration" in guide


def test_public_documentation_has_no_private_repository_references():
    public_text = "\n".join(
        path.read_text() for path in (*ROOT_DOCUMENTS, *(DOCS_ROOT / name for name in sorted(DOC_NAMES)))
    )
    for forbidden in (
        "analytics-service",
        "scripts/agent_eval",
        "/Users/",
    ):
        assert forbidden not in public_text


def test_relative_documentation_links_exist():
    documents = (*ROOT_DOCUMENTS, *(DOCS_ROOT / name for name in sorted(DOC_NAMES)))
    for document in documents:
        for target in re.findall(r"\[[^]]*\]\(([^)]+)\)", document.read_text()):
            if "://" in target or target.startswith("#"):
                continue
            path = (document.parent / target.split("#", 1)[0]).resolve()
            assert path.exists(), f"broken link in {document}: {target}"
