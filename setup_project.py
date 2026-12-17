from pathlib import Path

FOLDERS = [
    "data/raw",
    "data/processed",
    "notebooks",
    "src",
    "models",
    "reports/figures",
]

GITIGNORE_CONTENT = """# Python
__pycache__/
*.py[cod]
*.egg-info/
.venv/
venv/
env/

# Jupyter
.ipynb_checkpoints/

# OS & Editors
.DS_Store
Thumbs.db
.vscode/
.idea/

# Environment variables
.env

# Large raw/processed data (optional: uncomment if files exceed GitHub limits)
# data/raw/*.csv
# data/raw/*.parquet
# models/*.joblib
"""


def main():
    root = Path.cwd()
    for folder in FOLDERS:
        path = root / folder
        path.mkdir(parents=True, exist_ok=True)
        # Keep empty folders tracked in Git
        gitkeep = path / ".gitkeep"
        if not gitkeep.exists():
            gitkeep.touch()

    # Make src a Python package
    init_file = root / "src" / "__init__.py"
    if not init_file.exists():
        init_file.write_text('"""AirWise Colombo source package."""\n', encoding="utf-8")

    # Create .gitignore
    gitignore_path = root / ".gitignore"
    if not gitignore_path.exists():
        gitignore_path.write_text(GITIGNORE_CONTENT, encoding="utf-8")

    print("✅ AirWise Colombo folder structure & .gitignore successfully created!")


if __name__ == "__main__":
    main()