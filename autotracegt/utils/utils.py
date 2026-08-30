import os
import re
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

DEFAULT_CONCURRENCY = int(os.environ.get("CONCURRENCY", 32))
DEFAULT_MODEL = os.environ.get("MODEL", "gpt-4o")
MAX_JSON_RETRIES = int(os.environ.get("JSON_RETRIES", 3))
_offline_dir_env = os.environ.get("OFFLINE_CODING_DIR")
OFFLINE_CODING_DIR: Path | None = Path(_offline_dir_env) if _offline_dir_env else None

_PARSE_REPAIR_MSG = (
    "Your previous response contained malformed or missing JSON in one or more "
    "required sections. Please rewrite your complete response from scratch, "
    "ensuring every JSON block is valid and well-formed."
)
PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
RESULTS_DIR = Path(__file__).parent.parent / "coding_results"
OPEN_CODING_RESULTS = RESULTS_DIR / "open_coding" / "open_coding.json"
AXIAL_CODING_RESULTS = RESULTS_DIR / "axial_coding" / "axial_coding.json"
CODEBOOK_PATH = RESULTS_DIR / "codebook" / "codebook.json"


def _resolve_prompt_path(path: str | Path) -> Path:
    """Resolve a prompt path: if not absolute/relative-with-slash, look it up in PROMPTS_DIR."""
    p = Path(path)
    if p.is_absolute() or len(p.parts) > 1:
        return p
    # bare filename like "open_coding.md" or "open_coding"
    if p.suffix != ".md":
        p = p.with_suffix(".md")
    return PROMPTS_DIR / p


def load_prompt(path: str | Path, **variables) -> str:
    """Load a Markdown prompt file and interpolate variables.

    Bare filenames (e.g. "open_coding" or "open_coding.md") are resolved
    relative to prompts/. Full or multi-part paths are used as-is.

    Placeholders in the template are written as {{var_name}} (double braces).
    Single braces (e.g. JSON) are left untouched.
    Unrecognised placeholders raise a KeyError.

    Args:
        path: Filename, relative, or absolute path to the .md file.
        **variables: Key-value pairs to substitute into the template.

    Returns:
        The rendered string.

    Example:
        >>> prompt = load_prompt("open_coding", task="fix the bug")
    """
    text = _resolve_prompt_path(path).read_text(encoding="utf-8")

    def _replace(match: re.Match) -> str:
        key = match.group(1)
        if key not in variables:
            raise KeyError(key)
        return str(variables[key])

    return re.sub(r"\{\{([a-zA-Z_][a-zA-Z0-9_]*)\}\}", _replace, text)


def get_prompt_variables(path: str | Path) -> set[str]:
    """Return the set of variable names required by a Markdown prompt file.

    Bare filenames are resolved relative to prompts/.
    Only matches {{name}} double-brace placeholders; single-brace patterns are ignored.

    Args:
        path: Filename, relative, or absolute path to the .md file.

    Returns:
        Set of variable name strings.

    Example:
        >>> get_prompt_variables("open_coding")
        {'task', 'tools', 'status', 'preceding_memo', 'trajectory'}
    """
    text = _resolve_prompt_path(path).read_text(encoding="utf-8")
    return set(re.findall(r"\{\{([a-zA-Z_][a-zA-Z0-9_]*)\}\}", text))


