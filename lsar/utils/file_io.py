"""File I/O utilities for reading/writing JSON, YAML, Markdown.

Handles output directory management, config loading, and
paper ID generation for the LSAR pipeline.
"""

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv

from lsar.utils.credentials import PROVIDER_KEY_ENV, read_key
from lsar.utils.logger import apply_config_logging, get_logger

logger = get_logger("lsar.file_io")


#: Environment variable naming an LSAR checkout, for when the package is
#: installed somewhere that is not inside one (a plain `pip install .`
#: or `pip install git+...` puts only the code in site-packages).
#: EDM-ARS uses the same name for the same directory.
LSAR_HOME_ENV = "LSAR_HOME"


def _is_project_root(path: Path) -> bool:
    """A directory holding LSAR's config AND its venue criteria.

    config.yaml alone is not enough. Walking up from an installed copy in
    a virtualenv reaches the directory that holds the venv, and a host
    project (EDM-ARS keeps its own config.yaml at its root) would then be
    taken for LSAR's and its config loaded as LSAR's.
    """
    return (path / "config.yaml").is_file() and (path / "venue_criteria").is_dir()


def get_project_root() -> Path:
    """Find the LSAR project root: the checkout holding config.yaml.

    Walks up from this file's location first, so a clone or an editable
    install always uses its own tree, exactly as before. Only when the
    package is not inside a checkout (a regular, non-editable install)
    does it fall back to the directory named by ``LSAR_HOME``.

    Returns:
        Path to the project root directory.

    Raises:
        FileNotFoundError: If no checkout can be found.
    """
    current = Path(__file__).resolve().parent
    for _ in range(10):
        if _is_project_root(current):
            return current
        current = current.parent

    home = os.environ.get(LSAR_HOME_ENV, "").strip()
    if home:
        candidate = Path(home).expanduser().resolve()
        if _is_project_root(candidate):
            return candidate
        raise FileNotFoundError(
            f"{LSAR_HOME_ENV} is set to {candidate}, but that directory is not "
            "an LSAR checkout (it needs config.yaml and venue_criteria/)."
        )

    raise FileNotFoundError(
        "Could not find the LSAR project root: the lsar package is not inside "
        "a checkout, and config.yaml, venue_criteria/ and calibration/ live "
        f"in the checkout, not in the package. Set {LSAR_HOME_ENV} to a clone "
        "of https://github.com/cgpan/LSAR-public, or install the clone with "
        "`pip install -e .`."
    )


def load_config(config_path: Optional[Path] = None) -> dict:
    """Load configuration from config.yaml and merge with .env values.

    Args:
        config_path: Optional explicit path to config.yaml.
            If None, auto-detects from project root.

    Returns:
        Configuration dictionary.
    """
    if config_path is None:
        root = get_project_root()
        config_path = root / "config.yaml"

    config = read_yaml(config_path)

    # The `logging` block was never read. Its level is the weakest
    # setting (see lsar.utils.logger), so applying it cannot undo a
    # host's LSAR_QUIET or an explicit -v.
    apply_config_logging((config or {}).get("logging"), Path(config_path).parent)

    provider = ((config or {}).get("llm") or {}).get("provider")
    _load_credentials(config_path, provider=provider)

    return config


def _load_credentials(config_path: Path, provider: Optional[str] = None) -> None:
    """Load .env, looking beside the config AND at the project root.

    This used to look only beside the config file. Pass --config for a
    config kept anywhere other than the project root -- a calibration
    variant, a per-experiment override -- and no .env was found, so every
    credential was silently absent. The provider then answered the empty
    key with an authentication error, which reads as a provider outage or
    a revoked key rather than as a missing file. That misdiagnosis cost
    hours of chasing a rate limit that did not exist.

    A .env beside the config still wins, so a genuinely per-config
    environment is still possible; the project root is the fallback.

    Finding no .env is only worth a warning when the key is not already
    in the environment. A host that imports LSAR (EDM-ARS loads its own
    .env first) has the key, and "every provider call will fail" in the
    middle of a review that then succeeds sends people chasing nothing.
    ``provider`` names the key to check; without it, any provider's key
    counts.
    """
    candidates = [config_path.parent / ".env"]
    try:
        root_env = get_project_root() / ".env"
        if root_env not in candidates:
            candidates.append(root_env)
    except FileNotFoundError:
        pass

    for env_path in candidates:
        if env_path.exists():
            load_dotenv(env_path)
            logger.debug("Loaded .env from %s", env_path)
            return

    looked_in = " and ".join(str(c.parent) for c in candidates)
    if provider in PROVIDER_KEY_ENV:
        key_envs = [PROVIDER_KEY_ENV[provider]]
    else:
        key_envs = list(PROVIDER_KEY_ENV.values())
    present = [k for k in key_envs if read_key(k)]
    if present:
        logger.debug(
            "No .env found (looked in %s); using %s from the environment.",
            looked_in, present[0],
        )
        return

    logger.warning(
        "No .env found (looked in %s) and %s is not set in the environment, "
        "so every provider call will fail as an authentication error.",
        looked_in,
        " or ".join(key_envs),
    )


def read_json(path: Path) -> dict:
    """Read and parse a JSON file.

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed JSON as a dictionary.
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: dict, indent: int = 2) -> None:
    """Write data to a JSON file.

    Args:
        path: Output file path.
        data: Dictionary to serialize.
        indent: JSON indentation level.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
    logger.debug("Wrote JSON to %s", path)


def read_yaml(path: Path) -> dict:
    """Read and parse a YAML file.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed YAML as a dictionary.
    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_markdown(path: Path) -> str:
    """Read a Markdown file as a string.

    Args:
        path: Path to the Markdown file.

    Returns:
        File contents as a string.
    """
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def write_markdown(path: Path, content: str) -> None:
    """Write a string to a Markdown file.

    Args:
        path: Output file path.
        content: Markdown content to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    logger.debug("Wrote Markdown to %s", path)


def ensure_output_dir(paper_id: str, base_dir: Optional[Path] = None) -> Path:
    """Create and return the output directory for a paper.

    Args:
        paper_id: Unique identifier for the paper.
        base_dir: Base output directory. Defaults to project_root/outputs.

    Returns:
        Path to the paper's output directory (outputs/{paper_id}/).
    """
    if base_dir is None:
        base_dir = get_project_root() / "outputs"

    output_dir = base_dir / paper_id
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.debug("Ensured output directory: %s", output_dir)
    return output_dir


def generate_paper_id(pdf_path: Path) -> str:
    """Generate a unique paper ID from a PDF filename.

    Creates a slug from the filename plus a timestamp.
    Example: 'smith2026_knowledge_tracing_20260320_143022'

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        A filesystem-safe paper ID string.
    """
    stem = pdf_path.stem
    # Clean: lowercase, replace non-alphanumeric with underscores, collapse multiples
    slug = re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")
    # Truncate to reasonable length
    slug = slug[:50]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{slug}_{timestamp}"
