"""Locate research assets and verify them after downloading from the team Drive."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from sna.core.config import DRIVE_FOLDER_URL, PROJECT_ROOT
from sna.core.provenance import sha256


DRIVE_LINK = DRIVE_FOLDER_URL
T06 = PROJECT_ROOT / 'notebooks/05_duc_kha_evaluation/results/manifest.json'


def parse_sha256sums(path: Path):
    """Parse standard `<64-hex>  <relative_path>` checksum file."""
    expected = {}
    for raw in path.read_text(encoding='utf-8').splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f'Invalid SHA256SUMS line: {raw!r}')
        digest, rel = parts[0].lower(), parts[1].lstrip('*')
        expected[rel] = digest
    if not expected:
        raise ValueError(f'No checksum entries found in {path}')
    return expected


def verify(root, expected):
    if not expected:
        raise ValueError('No checksum entries provided to verify')
    failures = 0
    for name, digest in expected.items():
        path = root / name
        if not path.is_file():
            print(f'MISSING {name}')
            failures += 1
        else:
            actual = sha256(path)
            status = 'OK' if actual == digest else 'HASH MISMATCH'
            print(f'{status} {name} {actual}')
            failures += actual != digest
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT / 'data')
    parser.add_argument('--manifest', type=Path, default=T06,
                        help='JSON containing a filename-to-SHA-256 "assets" mapping')
    parser.add_argument('--sha256sums', type=Path, default=None,
                        help='Optional SHA256SUMS.txt file (takes precedence over --manifest)')
    args = parser.parse_args()
    if args.sha256sums is not None:
        try:
            expected = parse_sha256sums(args.sha256sums)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
        expected = manifest.get('assets')
        if not expected:
            parser.error('Manifest has no assets (for final archives use --sha256sums SHA256SUMS.txt)')
    print(f'Team Drive: {DRIVE_LINK}\nAsset root: {args.root}')
    return int(verify(args.root, expected) != 0)


if __name__ == '__main__':
    sys.exit(main())
