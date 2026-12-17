"""Export the data-free release with no inherited Git objects or generated files."""
import argparse
import fnmatch
import json
from pathlib import Path
import shutil
import subprocess


def export(source, destination, *, initialize=False):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError('Release output must be a new directory')
    policy = json.loads((source / 'release/excluded-content.json').read_text())
    excluded = set(policy['excluded_paths'])
    paths = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=source).decode().split('\0')
    allowed = {'.github', '.gitignore', 'AGENTS.md', 'LICENSE', 'README.md', 'CITATION.bib', 'CITATION.cff', 'pyproject.toml',
               'src', 'tests', 'examples', 'web', 'docs', 'release', 'tools'}
    destination.mkdir(parents=True)
    for name in sorted(set(filter(None, paths))):
        path = Path(name)
        if name in excluded or any(fnmatch.fnmatchcase(name, pattern) for pattern in policy.get('excluded_patterns', [])):
            continue
        if path.parts[0] not in allowed and not (len(path.parts) == 1 and name.startswith('requirements') and name.endswith('.txt')):
            continue
        if any(part in {'.git', '.verification', '.qa', '__pycache__', 'dist', '.venv', 'local-data'} for part in path.parts):
            continue
        if path.name.startswith('.env') or path.suffix in {'.pem', '.key'}:
            raise ValueError('Private configuration is not a release input')
        original = source / path
        if original.is_symlink():
            raise ValueError('Release inputs must be regular files')
        if not original.is_file():
            continue
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
    # Permissions are portable Git source permissions, not inherited ACLs.
    for path in destination.rglob('*'):
        path.chmod(0o755 if path.is_dir() else 0o644)
    if initialize:
        subprocess.run(['git', 'init', '--quiet', '--initial-branch=main', str(destination)], check=True)
        subprocess.run(['git', 'add', '.'], cwd=destination, check=True)
        identity = []
        for key in ('user.name', 'user.email'):
            value = subprocess.check_output(['git', 'config', '--get', key], cwd=source, text=True).strip()
            identity += ['-c', key + '=' + value]
        subprocess.run(['git', *identity, '-c', 'commit.gpgsign=false', 'commit', '--quiet', '-m',
                        'Publish data-free VectraFlow-D source release'], cwd=destination, check=True)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--init-git', action='store_true')
    args = parser.parse_args()
    print(export(args.source, args.output, initialize=args.init_git))
