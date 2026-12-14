"""Check the explicit release boundary, optionally including all reachable history.

Content-fingerprint comparison against the private corpus is a separate private
verification step; this tool never needs or fetches excluded datasets.
"""
import argparse
import fnmatch
import json
from pathlib import Path
import subprocess


def check(root, *, history=False):
    root = Path(root).resolve()
    policy = json.loads((root / 'release/excluded-content.json').read_text())
    excluded = set(policy['excluded_paths'])
    patterns = policy.get('excluded_patterns', [])
    assert all(not (root / path).exists() for path in excluded), 'Excluded file exists in release'
    paths = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=root).decode().split('\0')
    assert not [name for name in paths if (root / name).is_file() and any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)], 'Excluded dataset or recording directory contains release files'
    for path in (root / 'examples/pipelines').glob('*.json'):
        config = json.loads(path.read_text())
        assert config['schema_version'] == 'pipeline.v2'
        assert 'snapshot' not in config and 'events' not in config
    if history:
        objects = subprocess.check_output(['git', 'rev-list', '--objects', '--all'], cwd=root, text=True)
        names = {line.partition(' ')[2] for line in objects.splitlines()}
        found = {name for name in names if name in excluded or any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)}
        if found:
            raise ValueError('Excluded paths remain reachable in Git history; export a new root instead of merging inherited history: ' + ', '.join(sorted(found)))
    return {'status': 'passed', 'excluded_paths': len(excluded), 'reachable_history_checked': history}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--history', action='store_true')
    args = parser.parse_args()
    print(json.dumps(check(args.root, history=args.history)))
