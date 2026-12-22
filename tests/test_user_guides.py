"""Offline regression checks for the user guides and installed CLI."""

from pathlib import Path
import re
import subprocess
import sys
import tomllib
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]


def local_links(text):
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    for pair in re.findall(r'\]\(([^)\n]+)\)|(?:href|src|srcset)="([^"]+)"', text):
        ref = urlsplit(pair[0] or pair[1])
        if not ref.scheme and not ref.netloc:
            yield unquote(ref.path), unquote(ref.fragment)


def test_public_links():
    pages = [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md"), *(ROOT / "prompts").glob("*.md")]
    pages.append(ROOT / ".github/pull_request_template.md")
    for page in pages:
        for path, anchor in local_links(page.read_text(encoding="utf-8")):
            dest = (page.parent / path).resolve() if path else page
            assert dest.is_relative_to(ROOT) and dest.exists(), (page.name, path)
            if anchor and dest.suffix == ".md":
                headings = re.findall(r"^#+ (.+)$", dest.read_text(encoding="utf-8"), re.M)
                ids = {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in headings}
                assert anchor in ids, (page.name, path, anchor)


def test_citation_version():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert f'version: "{version}"' in (ROOT / "CITATION.cff").read_text(encoding="utf-8").splitlines()


def test_installed_cli_lists_native_environments(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "freefall.sim.cli", "list"],
        cwd=tmp_path,
        capture_output=True,
        check=True,
        encoding="utf-8",
    )
    for name in ("libero", "robotwin", "robodojo"):
        assert f"| {name} |" in result.stdout
    assert "sandbox" not in result.stdout
