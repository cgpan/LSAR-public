"""File I/O utilities for reading/writing JSON, YAML, Markdown.

Handles output directory management, config loading, and
paper ID generation for the LSAR pipeline.
"""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv

from lsar.utils.logger import get_logger

logger = get_logger("lsar.file_io")


def get_project_root() -> Path:
    """Find the LSAR project root by looking for config.yaml.

    Walks up from this file's location until config.yaml is found.

    Returns:
        Path to the project root directory.

    Raises:
        FileNotFoundError: If config.yaml cannot be found.
    """
    current = Path(__file__).resolve().parent
    for _ in range(10):
        if (current / "config.yaml").exists():
            return current
        current = current.parent

    raise FileNotFoundError(
        "Could not find project root (no config.yaml found in parent directories)"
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

    _load_credentials(config_path)

    return config


def _load_credentials(config_path: Path) -> None:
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

    logger.warning(
        "No .env found (looked in %s). API keys must already be in the "
        "environment, or every provider call will fail as an "
        "authentication error.",
        " and ".join(str(c.parent) for c in candidates),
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
