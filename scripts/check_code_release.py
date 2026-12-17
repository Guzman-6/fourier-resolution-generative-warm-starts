"""Validate the code-only publication candidate without running physics."""

from pathlib import Path
import ast
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

REQUIRED = (
    "README.md",
    "requirements.txt",
    "CONTRIBUTING.md",
    ".gitignore",
    "docs/environment.md",
    "docs/script_reference.md",
    "docs/reproduce_beams2d.md",
    "docs/reproduce_thermoelastic2d.md",
    "docs/reproduce_heatconduction2d.md",
    "docs/licensing_and_release.md",
)

def main():
    errors = []

    for name in REQUIRED:
        if not (ROOT / name).is_file():
            errors.append(f"Missing required file: {name}")

    py_files = sorted(
        p for folder in ("src", "scripts", "experiments")
        for p in (ROOT / folder).rglob("*.py")
        if "__pycache__" not in p.parts
    )

    for path in py_files:
        try:
            ast.parse(
                path.read_text(encoding="utf-8"),
                filename=str(path),
            )
        except (SyntaxError, UnicodeError) as exc:
            errors.append(f"Python syntax/read error: {path}: {exc}")

    pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    links_checked = 0

    for path in ROOT.rglob("*.md"):
        text = path.read_text(encoding="utf-8")
        for target in pattern.findall(text):
            target = target.split("#", 1)[0].strip()
            if not target or target.startswith(
                ("https://", "http://", "mailto:", "/")
            ):
                continue
            links_checked += 1
            if not (path.parent / target).resolve().exists():
                errors.append(
                    f"Broken Markdown link: "
                    f"{path.relative_to(ROOT)} -> {target}"
                )

    print("=== CODE-ONLY REPOSITORY CHECK ===")
    print("Python scripts checked:", len(py_files))
    print("Local documentation links checked:", links_checked)
    print("Errors:", len(errors))

    for error in errors:
        print("ERROR:", error)

    if errors:
        return 1

    print("PASS: Static repository checks.")
    print("Training, FEM and MMA were NOT executed.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
