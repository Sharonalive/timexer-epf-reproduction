"""Acquire the pinned official source and EPF data; never resets existing work."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'source/TimeXer'
COMMIT = '76011909357972bd55a27adba2e1be994d81b327'


def git(*args):
    return subprocess.check_output(['git', *map(str, args)], text=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--from-local', type=Path)
    args = parser.parse_args()
    if not SOURCE.exists():
        SOURCE.parent.mkdir(parents=True, exist_ok=True)
        if args.from_local:
            git('clone', '--local', '--no-hardlinks', '--no-checkout', args.from_local.resolve(), SOURCE)
            git('-C', SOURCE, '-c', 'core.autocrlf=false', 'checkout', '--detach', COMMIT)
            git('-C', SOURCE, 'remote', 'set-url', 'origin', 'https://github.com/thuml/TimeXer.git')
        else:
            SOURCE.mkdir()
            git('-C', SOURCE, 'init')
            git('-C', SOURCE, 'remote', 'add', 'origin', 'https://github.com/thuml/TimeXer.git')
            git('-C', SOURCE, 'fetch', '--depth', '1', 'origin', COMMIT)
            git('-C', SOURCE, '-c', 'core.autocrlf=false', 'checkout', '--detach', 'FETCH_HEAD')
    if git('-C', SOURCE, 'rev-parse', 'HEAD') != COMMIT:
        raise RuntimeError('Existing source has a different commit; it was not reset.')
    patch = ROOT / 'patches/source_diff.patch'
    probe = subprocess.run(['git', '-C', str(SOURCE), 'apply', '--check', str(patch)], capture_output=True)
    if probe.returncode == 0:
        git('-C', SOURCE, 'apply', patch)
    elif subprocess.run(['git', '-C', str(SOURCE), 'apply', '--reverse', '--check', str(patch)], capture_output=True).returncode:
        raise RuntimeError('Existing modifications do not match the provided patch.')
    manifest = json.loads((ROOT / 'provenance/source_files.json').read_text(encoding='utf-8'))
    for rel, item in manifest['files'].items():
        path = SOURCE / rel
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != item['sha256']:
            lf = data.replace(b'\r\n', b'\n')
            if hashlib.sha256(lf).hexdigest() != item['lf_sha256']:
                raise RuntimeError('Source content differs: ' + rel)
            candidate = lf.replace(b'\n', b'\r\n') if item['historical_crlf'] else lf
            if hashlib.sha256(candidate).hexdigest() != item['sha256']:
                raise RuntimeError('Cannot reproduce historical newline bytes: ' + rel)
            path.write_bytes(candidate)
    print('Pinned source, lazy-import patch and five datasets verified:', COMMIT)


if __name__ == '__main__':main()
