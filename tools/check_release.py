"""Check that this checkout, and the packages built from it, are fit to release.

    python tools/check_release.py                   # versions and documentation links
    python -m build --outdir release-dist
    python tools/check_release.py --artifacts release-dist   # also the wheel and the sdist

Needs only the standard library. The expected version is the one in pyproject.toml.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import tomllib
from urllib.parse import unquote, urlsplit
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FORMAT = 'opal_v2_cycle7_het_dof_bma_safek0_v1'  # Match opal.fewshot without importing inference dependencies.
FROZEN_WEIGHTS = 'C8_HYB15_CANON10_B5X8_SAFEK0_CLEAN16.json'
CACHE_NAME = 'depmap_24q4_features.npz'   # published only as a separate file with this hash
CACHE_SHA256 = 'c9a66d8ce7af29823a9b4b142e6273c3138683c6ddd6b42cfa3815c67c7fb463'
FORBIDDEN_SUFFIXES = {'.npz', '.npy', '.pkl', '.pt', '.pth', '.h5', '.h5ad', '.parquet', '.xlsx'}
# Local planning and correspondence files that must never leave the owner's machine.
PRIVATE_NAMES = {'plan.md', 'outreach.md', 'outreach_register.json', 'context.md', 'roadmap.md', 'build_evidence_demo.py'}
TABLE_SUFFIXES = {'.csv', '.tsv', '.gz', '.jsonl'}
# The only tables a package may carry. Any other table could be screen data whose
# licence does not allow redistribution, so a new one must be reviewed and added here.
PUBLIC_TABLES = {
    'src/data/gene_pair_priors.csv.gz',
    'src/data/gene_synonyms.csv.gz',
    'examples/example_screen_SHEN26_HCT116.csv',
    # Aggregate memory and timing runs, no screen data.
    'docs/replication/recorded_results/footprint.jsonl',
}


# Labs whose data may not be redistributed, directly or through weights trained on them. A weights file may name them only under "excluded_labs" or "excluded".
RESTRICTED_LABS = {'ABBVIE25', 'KLINGBEIL24', 'SCHEMATIC25', 'DU17', 'HAN17', 'PARPI25', 'RAS+', 'ChemoGenix'}


def check_weights():
    """No shipped weights file may list a restricted lab among its training labs."""
    files = sorted((ROOT / 'src' / 'weights').rglob('*.json'))
    if not files:
        raise ValueError('no weights files under src/weights')
    frozen = ROOT / 'src' / 'weights' / 'default.json'
    expected_hash = one(r'^([0-9a-f]{64})  ' + re.escape(FROZEN_WEIGHTS) + r'$', 'docs/replication/recorded_results/FROZEN_C8.sha256')
    if not frozen.is_file() or hashlib.sha256(frozen.read_bytes()).hexdigest() != expected_hash:
        raise ValueError('src/weights/default.json does not match FROZEN_C8.sha256')
    for path in files:
        data = json.loads(path.read_text(encoding='utf-8'))
        trained_on = set(data.get('training_labs', [])) | set(data.get('labs', []))
        if trained_on & RESTRICTED_LABS:
            raise ValueError(f'{path.relative_to(ROOT).as_posix()} lists restricted training labs: {sorted(trained_on & RESTRICTED_LABS)}')
        if data.get('format') == DEFAULT_FORMAT and not data.get('training_labs'):
            raise ValueError(f'{path.relative_to(ROOT).as_posix()} does not record its training labs')
    return len(files)


def read(name):
    return (ROOT / name).read_text(encoding='utf-8')


def one(pattern, name):
    found = re.findall(pattern, read(name), re.M)
    if len(found) != 1:
        raise ValueError(f'Expected one match of {pattern} in {name}, found {found}')
    return found[0]


def check_version():
    version = tomllib.loads(read('pyproject.toml'))['project']['version']
    stated = {
        'src/__init__.py': one(r'^BUILD_ID = "([^"]+)"', 'src/__init__.py'),
        'CITATION.cff': one(r'^version: "?([^"\s]+)"?', 'CITATION.cff'),
    }
    for name, value in stated.items():
        if value != version:
            raise ValueError(f'{name} states version {value}, pyproject.toml {version}')
    return version


def prose(path):
    """Markdown without code, where brackets are not links."""
    text = re.sub(r'^\s*(```|~~~).*?^\s*\1', '', path.read_text(encoding='utf-8'), flags=re.M | re.S)
    return re.sub(r'`[^`\n]*`', lambda m: m[0].replace('[', '').replace('](', ''), text)


def anchors(path):
    """Heading anchors as GitHub makes them."""
    text = re.sub(r'^\s*(```|~~~).*?^\s*\1', '', path.read_text(encoding='utf-8'), flags=re.M | re.S)
    found = set(re.findall(r'(?:id|name)="([^"]+)"', text))
    for title in re.findall(r'^#{1,6}\s+(.+?)\s*#*\s*$', text, re.M):
        title = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', title).replace('`', '').replace('*', '')
        slug = re.sub(r'[^\w\- ]', '', title.lower()).replace(' ', '-')
        name, n = slug, 0
        while name in found:
            n += 1
            name = f'{slug}-{n}'
        found.add(name)
    return found


def check_links():
    documents = [*ROOT.glob('*.md'), *(ROOT / 'docs').rglob('*.md'), *(ROOT / 'src').rglob('*.md')]
    broken, count = [], 0
    for document in sorted(documents):
        text = prose(document)
        for target in re.findall(r'\]\(\s*<?([^)\s>]+)', text) + re.findall(r'(?:href|src)="([^"]+)"', text):
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc:
                continue
            count += 1
            path = document.parent / unquote(parsed.path) if parsed.path else document
            # The cache exists in some working trees but never in the repository.
            if not path.exists() or path.name == CACHE_NAME:
                broken.append(f'{document.relative_to(ROOT).as_posix()}: {target}')
            elif parsed.fragment and path.suffix == '.md' and unquote(parsed.fragment) not in anchors(path):
                broken.append(f'{document.relative_to(ROOT).as_posix()}: {target} (no such heading)')
    if broken:
        raise ValueError('Broken links:\n  ' + '\n  '.join(broken))
    return len(documents), count


def inspect(name, payload):
    """Reject array banks, checkpoints and private files, also when renamed or inside another archive."""
    if Path(name).name.casefold() in PRIVATE_NAMES:
        raise ValueError('Private file in a package: ' + name)
    if Path(name).suffix.lower() in FORBIDDEN_SUFFIXES:
        raise ValueError('Data or checkpoint file in a package: ' + name)
    if payload[:4] == b'PK\x03\x04':
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for member in archive.namelist():
                inspect(f'{name}/{member}', archive.read(member))


def check_package(path, version):
    """The package holds every source file unchanged, no stray module and no unlisted table."""
    if path.suffix == '.whl':
        expected, prefix = f'opal_research-{version}-py3-none-any.whl', 'opal/'
        with zipfile.ZipFile(path) as archive:
            members = {m: archive.read(m) for m in archive.namelist() if not m.endswith('/')}
        members = {('src/' + m[len(prefix):] if m.startswith(prefix) else m): p for m, p in members.items()}
    else:
        expected, prefix = f'opal_research-{version}.tar.gz', f'opal_research-{version}/'
        with tarfile.open(path) as archive:
            members = {m.name.removeprefix(prefix): archive.extractfile(m).read() for m in archive if m.isfile()}
    if path.name != expected:
        raise ValueError(f'Unexpected package {path.name}, expected {expected}')
    for name, payload in members.items():
        inspect(name, payload)
        if Path(name).suffix.lower() in TABLE_SUFFIXES and name not in PUBLIC_TABLES:
            raise ValueError(f'Unlisted table in {path.name}: {name}')
    source = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in (ROOT / 'src').rglob('*')
              if p.is_file() and (p.suffix in {'.py', '.json'} or p.relative_to(ROOT).as_posix() in PUBLIC_TABLES)}
    packed = {n for n in members if n.startswith('src/') and Path(n).suffix in {'.py', '.json'}}
    wrong = sorted(n for n in source if members.get(n) != source[n]) + sorted(packed - set(source))
    if wrong:
        raise ValueError(f'{path.name} differs from the source tree: {wrong}')
    return len(source)


def check_artifacts(directory, version):
    paths = sorted(p for p in directory.iterdir() if p.is_file())
    packages = [p for p in paths if p.suffix == '.whl' or p.name.endswith('.tar.gz')]
    if sorted(p.suffix for p in packages) != ['.gz', '.whl']:
        raise ValueError('Expected one wheel and one sdist in ' + str(directory))
    for path in set(paths) - set(packages):
        if path.suffix.lower() in FORBIDDEN_SUFFIXES and (
                path.name != CACHE_NAME or hashlib.sha256(path.read_bytes()).hexdigest() != CACHE_SHA256):
            raise ValueError('Unknown or altered data file: ' + path.name)
    return {p.name: dict(source_files=check_package(p, version), bytes=p.stat().st_size,
                         sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in packages}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--artifacts', type=Path, help='directory with one built wheel and one sdist')
    args = parser.parse_args()
    version = check_version()
    weights = check_weights()
    documents, links = check_links()
    report = dict(status='passed', version=version, weights_files=weights, documents=documents, relative_links=links)
    if args.artifacts:
        report['artifacts'] = check_artifacts(args.artifacts, version)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
