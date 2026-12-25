"""Your profile (profile.yaml) and resumes (resumes/ folder).

Edit those two things to steer matching; there is no settings UI.

* ``profile.yaml``: target titles plus a few optional filters.
* ``resumes/``: one file per resume (.pdf, .docx, .tex, .md, .txt). Every job is matched
  to its closest resume, and Claude scores the job against that resume.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

log = logging.getLogger(__name__)

RESUME_EXTENSIONS = {".pdf", ".docx", ".tex", ".md", ".txt"}


class Profile(BaseModel):
    """Contents of profile.yaml."""

    model_config = ConfigDict(extra="forbid")

    titles: list[str] = Field(
        default_factory=list,
        description="Job titles you want. A job matches if its title contains all words "
        "of one of these (any order), e.g. 'Software Engineer' matches "
        "'Senior Software Engineer, Backend'.",
    )
    exclude_titles: list[str] = Field(
        default_factory=list, description="Skip titles containing any of these words."
    )
    locations: list[str] = Field(
        default_factory=list, description="Allowed location substrings. Empty = anywhere."
    )
    remote_ok: bool = True
    remote_only: bool = False
    dealbreakers: list[str] = Field(
        default_factory=list, description="Skip jobs whose title/description contain these."
    )


def load_profile(path: Path) -> Profile:
    """Load profile.yaml (an empty profile if the file is missing)."""
    if not path.exists():
        log.warning("Profile file %s not found; copy profile.example.yaml to create it", path)
        return Profile()
    return Profile.model_validate(yaml.safe_load(path.read_text()) or {})


@dataclass(frozen=True)
class ResumeFile:
    """A resume found on disk."""

    name: str
    path: Path
    sha256: str
    text: str


def extract_text(path: Path) -> str:
    """Plain text from a PDF, DOCX, LaTeX, Markdown or text resume."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        return "\n".join((page.extract_text() or "") for page in PdfReader(path).pages).strip()
    if suffix == ".docx":
        from docx import Document

        return "\n".join(p.text for p in Document(str(path)).paragraphs).strip()
    if suffix == ".tex":
        return latex_to_text(path.read_text(encoding="utf-8", errors="replace"))
    return path.read_text(encoding="utf-8", errors="replace").strip()


_TEX_ESCAPES = {
    r"\%": "%", r"\&": "\x00amp", r"\_": "_", r"\$": "\x00dollar", r"\#": "#",
    r"\texteuro": "€", r"\textbar": "|", r"\textasciitilde": "~",
}


def latex_to_text(src: str) -> str:
    """Rough plain text from a LaTeX resume: the document body with markup removed.

    Good enough for embeddings and for Claude to read; layout is not preserved.
    """
    body = src.split(r"\begin{document}", 1)[-1].split(r"\end{document}", 1)[0]
    body = re.sub(r"(?<!\\)%.*", "", body)  # comments
    body = re.sub(r"\\href\{[^}]*\}", "", body)  # keep the link text, drop the URL
    body = re.sub(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?", "\n", body)
    body = re.sub(r"\\(?:v|h)space\*?\{[^}]*\}", " ", body)
    body = re.sub(r"\\multicolumn\{[^}]*\}\{[^}]*\}", "", body)
    body = re.sub(r"\$\|\$|\$\\vert\$", "|", body)
    body = body.replace("\\\\", "\n").replace(r"\item", "\n- ")
    for esc, ch in _TEX_ESCAPES.items():
        body = body.replace(esc, ch)
    body = body.replace("---", "—").replace("--", "–").replace("~", " ")
    body = re.sub(r"\\[a-zA-Z]+\*?", " ", body)  # remaining commands (keep their arguments)
    body = re.sub(r"[{}$&]", " ", body)  # grouping, math mode, table columns
    body = body.replace("\x00amp", "&").replace("\x00dollar", "$")
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in body.splitlines())
    return "\n".join(line for line in lines if line and line != "-").strip()


def scan_resumes(folder: Path) -> list[ResumeFile]:
    """Read every resume in the folder. Unreadable or empty files are skipped with a warning."""
    if not folder.exists():
        return []
    out: list[ResumeFile] = []
    for path in sorted(folder.iterdir()):
        if (
            path.suffix.lower() not in RESUME_EXTENSIONS
            or path.name.startswith(".")
            or path.stem.lower() == "readme"
        ):
            continue
        try:
            text = extract_text(path)
        except Exception as e:  # noqa: BLE001
            log.warning("Could not read resume %s: %s", path.name, e)
            continue
        if not text:
            log.warning("Resume %s has no extractable text (scanned image PDF?)", path.name)
            continue
        out.append(
            ResumeFile(
                name=path.stem,
                path=path,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                text=text,
            )
        )
    return out
