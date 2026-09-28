"""LSAR must be installable, and an installed copy must find its checkout.

pyproject.toml named a build backend, ``setuptools.backends._legacy``,
that no setuptools release has ever shipped, so ``pip install .``,
``pip install -e .``, ``pip install git+https://...`` and the ``lsar``
console script all failed before reading a line of LSAR. Nothing noticed,
because the README installs with ``pip install -r requirements.txt``,
which never calls the backend.

Fixing the backend exposed the next two problems: setuptools refused the
flat layout (``outputs``, ``calibration`` and ``venue_criteria`` look
like packages to it), and a regular wheel holds only the code while
config.yaml, venue_criteria/ and calibration/ stay in the checkout.
"""

from __future__ import annotations

import fnmatch
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

import lsar.utils.file_io as file_io

REPO_ROOT = Path(__file__).resolve().parents[1]

tomllib = pytest.importorskip("tomllib")  # stdlib from 3.11


def _pyproject() -> dict:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_the_declared_build_backend_can_be_imported() -> None:
    backend = _pyproject()["build-system"]["build-backend"]
    module = importlib.import_module(backend.split(":")[0])
    assert hasattr(module, "build_wheel")


def test_only_the_lsar_package_is_discovered() -> None:
    find = _pyproject()["tool"]["setuptools"]["packages"]["find"]
    assert find["include"] == ["lsar*"]


def test_every_template_the_code_loads_ships_as_package_data() -> None:
    """The review and report templates are read relative to the package."""
    patterns = _pyproject()["tool"]["setuptools"]["package-data"]["lsar"]
    package = REPO_ROOT / "lsar"
    templates = [
        p.relative_to(package).as_posix()
        for p in package.rglob("*")
        if p.is_file() and p.parent.name == "templates"
    ]
    assert templates, "expected review/report templates under lsar/"
    unshipped = [t for t in templates if not any(fnmatch.fnmatch(t, pat) for pat in patterns)]
    assert not unshipped, f"templates missing from package-data: {unshipped}"


def test_the_console_script_target_exists() -> None:
    target = _pyproject()["project"]["scripts"]["lsar"]
    module_name, _, attr = target.partition(":")
    assert callable(getattr(importlib.import_module(module_name), attr))


# --- finding the checkout ------------------------------------------------


def test_a_checkout_finds_itself() -> None:
    assert file_io.get_project_root() == REPO_ROOT


def test_prompt_lookups_still_resolve_to_the_same_directory() -> None:
    """The venue-criteria lookups moved from __file__-relative paths to
    get_project_root(). In a checkout the two must be the same directory,
    or every review prompt would change."""
    from lsar.stage4_review_generation import prompt_builder

    assert Path(prompt_builder.__file__).resolve().parents[2] == file_io.get_project_root()


def _install_outside_a_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Pretend file_io.py lives in a venv's site-packages inside a host
    project that has its own config.yaml -- EDM-ARS's layout."""
    host = tmp_path / "host_project"
    fake = host / ".venv" / "Lib" / "site-packages" / "lsar" / "utils" / "file_io.py"
    fake.parent.mkdir(parents=True)
    (host / "config.yaml").write_text("llm: {}\n", encoding="utf-8")
    monkeypatch.setattr(file_io, "__file__", str(fake))
    return host


def test_an_installed_copy_never_adopts_a_host_projects_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _install_outside_a_checkout(tmp_path, monkeypatch)
    monkeypatch.delenv(file_io.LSAR_HOME_ENV, raising=False)
    with pytest.raises(FileNotFoundError) as excinfo:
        file_io.get_project_root()
    assert str(host) not in str(excinfo.value)
    assert file_io.LSAR_HOME_ENV in str(excinfo.value)


def test_an_installed_copy_uses_lsar_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_outside_a_checkout(tmp_path, monkeypatch)
    monkeypatch.setenv(file_io.LSAR_HOME_ENV, str(REPO_ROOT))
    assert file_io.get_project_root() == REPO_ROOT


def test_lsar_home_pointing_at_the_wrong_directory_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _install_outside_a_checkout(tmp_path, monkeypatch)
    monkeypatch.setenv(file_io.LSAR_HOME_ENV, str(host))
    with pytest.raises(FileNotFoundError, match="not an LSAR checkout"):
        file_io.get_project_root()


@pytest.mark.skipif(
    os.environ.get("LSAR_TEST_BUILD") != "1",
    reason="builds a wheel (slow); set LSAR_TEST_BUILD=1 to run",
)
def test_a_wheel_builds_and_carries_the_templates(tmp_path: Path) -> None:
    import shutil
    import zipfile

    # Build from a copy: an in-tree build leaves build/ and *.egg-info
    # behind in the checkout.
    src = tmp_path / "src"
    shutil.copytree(
        REPO_ROOT, src,
        ignore=shutil.ignore_patterns(
            ".git", "build", "dist", "*.egg-info", "outputs", "__pycache__", ".env"
        ),
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", str(src), "--no-deps",
         "--no-build-isolation", "-w", str(tmp_path / "dist")],
        check=True, capture_output=True,
    )
    (wheel,) = (tmp_path / "dist").glob("lsar-*.whl")
    names = set(zipfile.ZipFile(wheel).namelist())
    assert "lsar/stage4_review_generation/templates/edm_template.md" in names
    assert "lsar/stage6_report/templates/report_template.md.j2" in names
    assert not any(n.startswith(("calibration/", "venue_criteria/", "outputs/")) for n in names)


# --- the two dependency lists ------------------------------------------
#
# requirements.txt capped pymupdf4llm below 1.0 while pyproject.toml left
# it open, so the two install paths resolved different PDF converters --
# and the environment that produced every calibration anchor ran neither
# of them: it had pymupdf4llm 1.27.2.2, installed 2026-03-20, hours before
# the cap was added and months before the first anchor was reviewed.

#: The converter the calibration anchors (EDM 2026-07, JEDM/JLA 2026-07-10,
#: AERA Open 2026-08-07) were reviewed with.
CALIBRATION_CONVERTER_VERSION = "1.27.2.2"

#: Import name -> distribution name, where they differ.
_DIST_FOR_IMPORT = {
    "yaml": "pyyaml",
    "dotenv": "python-dotenv",
    "fitz": "pymupdf",
    "fpdf": "fpdf2",
}


def _norm(name: str) -> str:
    return name.lower().replace("_", "-")


def _requirement_lines(path: Path) -> list[str]:
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line and not line.startswith("-r"):
            lines.append(line)
    return lines


def _requirement(spec: str):
    requirements = pytest.importorskip("packaging.requirements")
    return requirements.Requirement(spec)


def test_requirements_txt_and_pyproject_declare_the_same_runtime_set() -> None:
    txt = {str(_requirement(s)) for s in _requirement_lines(REPO_ROOT / "requirements.txt")}
    toml = {str(_requirement(s)) for s in _pyproject()["project"]["dependencies"]}
    assert txt == toml, f"only in requirements.txt: {txt - toml}; only in pyproject: {toml - txt}"


def test_dev_requirements_match_the_dev_extra() -> None:
    txt = {str(_requirement(s)) for s in _requirement_lines(REPO_ROOT / "requirements-dev.txt")}
    extra = {str(_requirement(s)) for s in _pyproject()["project"]["optional-dependencies"]["dev"]}
    assert txt == extra


def test_the_converter_pin_admits_the_calibration_converter() -> None:
    specs = [
        s for s in [*_requirement_lines(REPO_ROOT / "requirements.txt"),
                    *_pyproject()["project"]["dependencies"]]
        if _norm(_requirement(s).name) == "pymupdf4llm"
    ]
    assert len(specs) == 2, specs
    for spec in specs:
        assert _requirement(spec).specifier.contains(CALIBRATION_CONVERTER_VERSION), spec


def _third_party_imports() -> set[str]:
    import ast

    stdlib = set(sys.stdlib_module_names)
    found: set[str] = set()
    for folder in ("lsar", "scripts"):
        for path in (REPO_ROOT / folder).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module]
                else:
                    continue
                for name in names:
                    top = name.split(".")[0]
                    if top not in stdlib and top != "lsar":
                        found.add(_norm(_DIST_FOR_IMPORT.get(top, top)))
    return found


def test_every_imported_package_is_declared_and_every_declared_one_is_used() -> None:
    """semanticscholar was declared and never imported; the S2 searcher
    talks to the API over httpx. The reverse gap -- an import nobody
    declared -- is how a host environment ends up without tenacity."""
    declared = {
        _norm(_requirement(s).name)
        for s in _requirement_lines(REPO_ROOT / "requirements.txt")
    }
    imported = _third_party_imports()
    assert imported - declared == set(), f"imported but not declared: {imported - declared}"
    assert declared - imported == set(), f"declared but never imported: {declared - imported}"


# --- the console script ------------------------------------------------


def test_the_console_script_prints_a_known_failure_instead_of_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    import lsar.pipeline as pipeline_module

    class _NoCheckout:
        def __init__(self, *a, **k) -> None:
            raise FileNotFoundError("Set LSAR_HOME to a clone")

    monkeypatch.setattr(pipeline_module, "LSARPipeline", _NoCheckout)
    monkeypatch.setattr(sys, "argv", ["lsar", "paper.pdf"])
    with pytest.raises(SystemExit) as excinfo:
        pipeline_module.main()
    assert excinfo.value.code == 1
    assert "lsar: Set LSAR_HOME to a clone" in capsys.readouterr().err


def test_the_console_script_reports_the_score(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    import lsar.pipeline as pipeline_module

    class _Scored:
        def __init__(self, *a, **k) -> None:
            pass

        def run(self, pdf_path, venue=None):  # noqa: ANN001, ANN201
            return "# report", {"scores": {"overall_score": 6.5, "recommendation": "Weak Accept"}}

    monkeypatch.setattr(pipeline_module, "LSARPipeline", _Scored)
    monkeypatch.setattr(sys, "argv", ["lsar", "paper.pdf", "--venue", "EDM"])
    pipeline_module.main()
    out = capsys.readouterr().out
    assert "Overall score: 6.5" in out
    assert "Weak Accept" in out


@pytest.mark.parametrize("error", ["IncompleteReviewError", "TruncatedResponseError"])
def test_the_console_script_prints_a_refused_review_without_a_traceback(
    error: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """run() now reports a review Stage 4 refuses as ScoringFailedError;
    main() names the two J1 guard errors as well, so neither reaches a
    user as a traceback whichever way it arrives."""
    import lsar.pipeline as pipeline_module
    from lsar.stage4_review_generation import reviewer
    from lsar.utils import retry

    exc_type = getattr(reviewer, error, None) or getattr(retry, error)

    class _Refused:
        def __init__(self, *a, **k) -> None:
            pass

        def run(self, pdf_path, venue=None):  # noqa: ANN001, ANN201
            raise exc_type("cut off at the token cap")

    monkeypatch.setattr(pipeline_module, "LSARPipeline", _Refused)
    monkeypatch.setattr(sys, "argv", ["lsar", "paper.pdf"])
    with pytest.raises(SystemExit) as excinfo:
        pipeline_module.main()
    assert excinfo.value.code == 1
    assert "lsar: cut off at the token cap" in capsys.readouterr().err


def test_the_console_script_answers_help_without_a_checkout_or_a_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """`lsar --help` used to be read as a PDF path: the pipeline was built
    first and the answer was "DEEPSEEK_API_KEY is not set"."""
    import lsar.pipeline as pipeline_module

    class _MustNotBuild:
        def __init__(self, *a, **k) -> None:
            raise AssertionError("--help built the pipeline")

    monkeypatch.setattr(pipeline_module, "LSARPipeline", _MustNotBuild)
    monkeypatch.setattr(sys, "argv", ["lsar", "--help"])
    with pytest.raises(SystemExit) as excinfo:
        pipeline_module.main()
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "usage: lsar" in out
    assert "--venue" in out


def test_the_console_script_passes_the_pdf_and_venue_on(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    import lsar.pipeline as pipeline_module

    seen: dict = {}

    class _Recorder:
        def __init__(self, *a, **k) -> None:
            pass

        def run(self, pdf_path, venue=None):  # noqa: ANN001, ANN201
            seen.update(pdf_path=pdf_path, venue=venue)
            return "# report", {"scores": {}}

    monkeypatch.setattr(pipeline_module, "LSARPipeline", _Recorder)
    monkeypatch.setattr(sys, "argv", ["lsar", "--venue", "JLA", "paper.pdf"])
    pipeline_module.main()
    assert seen == {"pdf_path": Path("paper.pdf"), "venue": "JLA"}


# --- the version --------------------------------------------------------


def test_one_version_everywhere() -> None:
    """pyproject.toml said 0.4.0 and lsar.__version__ 0.1.0, as did every
    report's lsar_version, while the README dated a fix "after 0.4.0": an
    installed copy could not say whether it had the fix."""
    import lsar
    from lsar.stage6_report.report_assembler import ReportAssembler

    assert lsar.__version__ == _pyproject()["project"]["version"]

    from tests.test_stage6 import _make_test_data

    assembler = ReportAssembler({"verification": {"crossref_enabled": False}})
    _, report_json = assembler.assemble(*_make_test_data())
    assert report_json["lsar_version"] == lsar.__version__
