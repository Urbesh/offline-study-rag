"""Sync CHANGELOG.md into README.md between CHANGELOG:START/END markers."""

from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).absolute().parents[2]
CHANGELOG_PATH = ROOT / "CHANGELOG.md"
README_PATH = ROOT / "README.md"

START_MARKER = "<!-- CHANGELOG:START -->"
END_MARKER = "<!-- CHANGELOG:END -->"
VERSION_HEADING_RE = re.compile(r"^##\s+\[([^\]]+)\]")


def shift_headings(text: str) -> str:
    """Shift Markdown headings down by one level outside fenced code blocks."""
    lines = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
        elif not in_fence and re.match(r"^#{1,5}\s", line):
            line = "#" + line
        lines.append(line)
    return "\n".join(lines)


def split_sections(changelog_text: str) -> list[tuple[str, str]]:
    """Split CHANGELOG.md into (label, body) tuples starting at each `## ` heading."""
    sections: list[tuple[str, str]] = []
    current_label: str | None = None
    buffer: list[str] = []

    for line in changelog_text.splitlines():
        match = VERSION_HEADING_RE.match(line)
        if match:
            if current_label is not None:
                sections.append((current_label, "\n".join(buffer).strip()))
            current_label = match.group(1)
            buffer = [line]
        elif current_label is not None:
            buffer.append(line)

    if current_label is not None:
        sections.append((current_label, "\n".join(buffer).strip()))

    cleaned: list[tuple[str, str]] = []
    for label, body in sections:
        # Drop trailing horizontal rules used to separate versions in CHANGELOG.md.
        body = re.sub(r"(?:\n---\s*)+\Z", "", body).strip()
        # Skip an empty [Unreleased] placeholder section.
        body_lines = [ln for ln in body.splitlines()[1:] if ln.strip() and not ln.strip().startswith("<!--")]
        if label.lower() == "unreleased" and not body_lines:
            continue
        cleaned.append((label, body))
    return cleaned


def render_readme_block(sections: list[tuple[str, str]]) -> str:
    """Render the latest release inline and older releases inside <details>."""
    if not sections:
        return "See [CHANGELOG.md](CHANGELOG.md) for release history."

    _, latest_body = sections[0]
    parts = [shift_headings(latest_body)]

    if len(sections) > 1:
        older_labels = ", ".join(label for label, _ in sections[1:])
        older_bodies = "\n\n---\n\n".join(shift_headings(body) for _, body in sections[1:])
        parts.append(
            f"<details>\n"
            f"<summary>Older releases ({older_labels})</summary>\n\n"
            f"{older_bodies}\n\n"
            f"</details>"
        )

    parts.append("See [CHANGELOG.md](CHANGELOG.md) for the standalone changelog file.")
    return "\n\n".join(parts)


def main() -> int:
    changelog_text = CHANGELOG_PATH.read_text(encoding="utf-8")
    readme_text = README_PATH.read_text(encoding="utf-8")

    if START_MARKER not in readme_text or END_MARKER not in readme_text:
        raise ValueError(f"Missing {START_MARKER} or {END_MARKER} in README.md")

    sections = split_sections(changelog_text)
    rendered = render_readme_block(sections)

    pattern = re.compile(
        re.escape(START_MARKER) + r".*?" + re.escape(END_MARKER),
        re.DOTALL,
    )
    replacement = f"{START_MARKER}\n\n{rendered}\n\n{END_MARKER}"
    updated = pattern.sub(lambda _: replacement, readme_text, count=1)

    if updated != readme_text:
        README_PATH.write_text(updated, encoding="utf-8")
        print("Updated README.md with latest CHANGELOG.md contents.")
    else:
        print("README.md is already up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
