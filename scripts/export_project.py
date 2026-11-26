"""Create a project ZIP that excludes local secrets and machine-specific files."""
from pathlib import Path
import argparse
import zipfile


EXCLUDED_DIRS = {'.git', '.venv', '.venv-stable', '.pip-tmp', '__pycache__', '.pytest_cache'}


def _should_include(path: Path) -> bool:
    parts = set(path.parts)
    name = path.name
    if parts & EXCLUDED_DIRS or any(part.startswith('.venv-') for part in path.parts):
        return False
    if name == '.env' or (name.startswith('.env.') and name != '.env.example'):
        return False
    if name.endswith('.pyc') or name.endswith('.zip'):
        return False
    if path.as_posix().startswith(('data/research_results/', 'data/model_backups/')):
        return False
    return path.is_file() and not path.is_symlink()


def create_archive(root: Path, destination: Path) -> int:
    root = root.resolve()
    destination = destination.resolve()
    files = sorted(path for path in root.rglob('*') if _should_include(path.relative_to(root)))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(root).as_posix())
    return len(files)


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=root / 'dist' / 'ids-project.zip')
    args = parser.parse_args()
    count = create_archive(root, args.output)
    print(f'Created project ZIP with {count} files. Local secrets and virtual environments were excluded.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
