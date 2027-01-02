"""Check that this checkout, and the packages built from it, are fit to release.

    python tools/check_release.py                   # full gate from a complete checkout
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
BASELINE_FORMAT = 'opal-v2-weights/1'
FROZEN_WEIGHTS = 'C8_HYB15_CANON10_B5X8_SAFEK0_CLEAN16.json'
# Opal-FewShot ships as a release asset beside the other four models. No model is a default.
FEWSHOT_WEIGHTS_DIR = 'release-assets/fewshot'
FEWSHOT_WEIGHTS = FEWSHOT_WEIGHTS_DIR + '/opal-fewshot.json'
FEWSHOT_TRACK = 'docs/fewshot/track.json'
CACHE_NAME = 'depmap_24q4_features.npz'   # published only as a separate file with this hash
CACHE_SHA256 = 'c9a66d8ce7af29823a9b4b142e6273c3138683c6ddd6b42cfa3815c67c7fb463'
RELEASE_CHECKPOINTS = {
    'release-assets/norman/opal_v2_norman_dev86.npz': '9254793f29130f44b2f237d8d07d8a20b5697c3d7ed24c5738b7842a627b25c9',
    'release-assets/norman/opal_v2_norman_full126.npz': '04a6f0b8e42ff397390455a519d300b02ed6c1671c8d00a95fda96a33c201762',
    'release-assets/emeraldbay/opal_v2_emeraldbay_weights.npz': '469f6cc13e48296cb382b1b756652e66533ee472184318881cb054bf1ee8ed2b',
    'release-assets/chem/opal_v2_chem_weights.npz': 'fd29e9ad7a7816b2651deba98901b2bdf1dae58abfaad560585843ecadb65ca2',
    'release-assets/norman/opal-norman-balanced-full126.npz': 'b17668d0a0c57189ec14056cf3d6bcd28d79af2d5c66d20cdaf6b0d3ac7af7f7',
    'release-assets/growth/opal-growth-full.npz': '5cb215e423ee69e55d84615f1cf9a03adf4f8745ef37fdd3b4cd72d853984eb9',
    'release-assets/growth/opal-growth-compact-r64.npz': 'fc7e353b2af67840ab6e07d5f8788960412f7b8b914a0ac810d7930dd96f7e37',
    'release-assets/growth/opal-growth-tiny-r32.npz': 'e3f68fda7a49a91f583ddc1899b4634e1ca8e9901988ffbedf9856d43c3a5ecc',
}
# Each research track locks its preregistration with a digest recorded beside it.
# Three lock shapes are in use, one per research run, and each is read in the form the
# run wrote it rather than rewritten into a common format:
#   'key'   a JSON lock holding one digest under the named field
#   'sum'   a sha256sum line, '<digest>  <file name>'
#   'files' a JSON lock holding a digest per file name, covering more than the document
PREREGISTRATIONS = {
    'tools/norman/PREREGISTRATION_NORMAN_V3_DEEP.md': (
        'key', 'tools/norman/PREREGISTRATION_NORMAN_V3_DEEP.sha256.json', 'preregistration_sha256'),
    'tools/growth/PREREGISTRATION_GROWTH_V3_FRONTIER.md': (
        'key', 'tools/growth/PREREGISTRATION_GROWTH_V3_FRONTIER.sha256.json', 'sha256'),
    'tools/chem/PREREGISTRATION_CHEM_V5_SURFACE.md': (
        'key', 'tools/chem/PREREGISTRATION_CHEM_V5_SURFACE.sha256.json', 'sha256'),
    'tools/emeraldbay/PREREGISTRATION.json': (
        'key', 'tools/emeraldbay/PREREGISTRATION.sha256.json', 'sha256'),
    'tools/emeraldbay/PREREGISTRATION_BENCH.json': (
        'sum', 'tools/emeraldbay/PREREGISTRATION_BENCH.sha256'),
    'tools/norman/bench/PREREGISTRATION.md': (
        'files', 'tools/norman/bench/PREREGISTRATION.sha256.json'),
}
# Match the inputs in tools/norman/reproduce.py:verify_preregistration without importing
# its research dependencies into the standard-library release check.
NORMAN_BENCH_INPUTS = {'PREREGISTRATION.md', 'splits.json', 'DATA_LICENSES.md', 'norman_log2.npz'}
UPSTREAM_DATA_NAMES = {'norman_log2.npz', 'nci_almanac_top50_617.npz'}
SEALED_LEDGER = 'docs/emeraldbay/SPENT_HOLDOUT_LEDGER.json'
NORMAN_SEALED_LEDGER = 'tools/norman/bench/SPENT_HOLDOUT_LEDGER.json'
SEALED_LEDGER_FILES = {
    'bench_preregistration_sha256': 'tools/emeraldbay/PREREGISTRATION_BENCH.json',
    'splits_sha256': 'tools/emeraldbay/splits_locked.json',
}
SEALED_LEDGER_WEIGHTS = 'release-assets/emeraldbay/opal_v2_emeraldbay_weights.npz'
# The superseded 09:59:58 run and the 10:12:46 stable recheck have no original receipt
# bytes in this release. Their weights are available and still checked.
UNAVAILABLE_EMERALDBAY_RECEIPTS = {
    ('2026-12-31T09:59:58+05:30', 'superseded'),
    ('2026-12-31T10:12:46+05:30', 'stable_recheck'),
}
# The replication manifest lists the shipped files at their release paths. It is refreshed
# with the tree, unlike MANIFEST_box_build.sha256, which records the research box's own
# historical layout and is never regenerated.
MANIFEST = 'docs/replication/MANIFEST.sha256'
PROTECTED_INVENTORY = 'docs/replication/PROTECTED_INVENTORY.sha256'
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


# Labs whose data may not be redistributed, directly or through weights trained on them.
RESTRICTED_LABS = {'ABBVIE25', 'KLINGBEIL24', 'SCHEMATIC25', 'DU17', 'HAN17', 'PARPI25', 'RAS+', 'ChemoGenix'}


def lab_set(value, field):
    if not isinstance(value, list) or any(
            not isinstance(lab, str) or not lab or lab != lab.strip() for lab in value):
        raise ValueError(f'{field} must be a list of lab IDs')
    labs = set(value)
    if len(labs) != len(value):
        raise ValueError(f'{field} contains duplicate lab IDs')
    return labs


def check_training_provenance(data):
    if not isinstance(data, dict):
        raise ValueError('weights must be a JSON object')
    fmt = data.get('format')
    if fmt == DEFAULT_FORMAT:
        primary = 'training_labs'
    elif fmt == BASELINE_FORMAT:
        primary = 'labs'
    else:
        raise ValueError(f'unsupported weights format: {fmt!r}')

    meta = data.get('meta', {})
    if not isinstance(meta, dict):
        raise ValueError('meta must be a JSON object')
    cohorts = {field: lab_set(data[field], field) for field in ('training_labs', 'labs', 'crispri_labs') if field in data}
    if 'trained_on' in meta:
        cohorts['meta.trained_on'] = lab_set(meta['trained_on'], 'meta.trained_on')
    restricted_ids = {lab.casefold() for lab in RESTRICTED_LABS}
    for field, labs in cohorts.items():
        restricted = sorted(lab for lab in labs if lab.casefold() in restricted_ids)
        if restricted:
            raise ValueError(f'{field} lists restricted training labs: {restricted}')

    trained = cohorts.get(primary)
    if not trained:
        raise ValueError(f'{primary} must record at least one training lab')
    for field, labs in cohorts.items():
        if field == 'crispri_labs':
            if not labs or not labs <= trained:
                raise ValueError(f'{field} must be a nonempty subset of {primary}')
        elif labs != trained:
            raise ValueError(f'{field} must match {primary}')
    if 'crispri_mu' in data and 'crispri_labs' not in cohorts:
        raise ValueError('crispri_mu requires crispri_labs provenance')

    for field, value in (('excluded_labs', data.get('excluded_labs', [])), ('meta.excluded', meta.get('excluded', []))):
        overlap = trained & lab_set(value, field)
        if overlap:
            raise ValueError(f'{field} also lists training labs: {sorted(overlap)}')


def recorded_fewshot_benchmark():
    """Report the frozen manifest's score under the current benchmark track ID."""
    track = json.loads(read(FEWSHOT_TRACK))
    manifest = json.loads(read(FEWSHOT_WEIGHTS_DIR + '/manifest.json'))
    score = manifest['recorded_score'][f"{track['legacy_track_id']}_score"]
    return dict(track_id=track['track_id'], recorded_score=score)


def check_weights():
    """No shipped weights file may list a restricted lab among its training labs.

    Fitted weights are release assets, not package data. The wheel ships none, so a weights
    file inside the package would be a packaging regression and is rejected here.
    """
    stale = sorted((ROOT / 'src').rglob('weights/*.json'))
    if stale:
        raise ValueError('weights must not ship inside the package: '
                         + ', '.join(path.relative_to(ROOT).as_posix() for path in stale))
    files = sorted((ROOT / FEWSHOT_WEIGHTS_DIR).rglob('*.json'))
    if not files:
        raise ValueError(f'no weights files under {FEWSHOT_WEIGHTS_DIR}')
    frozen = ROOT / FEWSHOT_WEIGHTS
    expected_hash = one(r'^([0-9a-f]{64})  ' + re.escape(FROZEN_WEIGHTS) + r'$', 'docs/replication/recorded_results/FROZEN_C8.sha256')
    if not frozen.is_file() or hashlib.sha256(frozen.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f'{FEWSHOT_WEIGHTS} does not match FROZEN_C8.sha256')
    for path in files:
        if path.name == 'manifest.json':
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        try:
            check_training_provenance(data)
        except ValueError as exc:
            raise ValueError(f'{path.relative_to(ROOT).as_posix()}: {exc}') from exc
    return len(files)


def check_release_checkpoints():
    assets = ROOT / 'release-assets'
    found = {p.relative_to(ROOT).as_posix() for p in assets.rglob('*') if p.suffix.lower() == '.npz'}
    if found != RELEASE_CHECKPOINTS.keys():
        raise ValueError(f'Unexpected or missing release checkpoints: {sorted(found ^ RELEASE_CHECKPOINTS.keys())}')
    for name, expected in RELEASE_CHECKPOINTS.items():
        path = ROOT / name
        if not path.is_file() or path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Altered release checkpoint: {name}')
    return len(found)


def preregistration_digests():
    """Every file the preregistration locks pin, paired with the digest its lock records."""
    for name, (kind, lock, *field) in PREREGISTRATIONS.items():
        text = (ROOT / lock).read_text(encoding='utf-8')
        if kind == 'key':
            yield name, json.loads(text)[field[0]]
        elif kind == 'sum':
            digest, recorded = text.split()
            if recorded != name.rsplit('/', 1)[-1]:
                raise ValueError(f'{lock} locks {recorded}, not {name}')
            yield name, digest
        else:
            directory = name.rsplit('/', 1)[0]
            files = json.loads(text).get('files')
            if not isinstance(files, dict):
                raise ValueError(f'{lock} must record its file digests in a files mapping')
            missing = sorted(NORMAN_BENCH_INPUTS - files.keys())
            unexpected = sorted(files.keys() - NORMAN_BENCH_INPUTS)
            if missing or unexpected:
                raise ValueError(f'{lock} has missing files {missing} and unexpected files {unexpected}')
            for entry, digest in files.items():
                if entry not in UPSTREAM_DATA_NAMES:
                    yield f'{directory}/{entry}', digest


def check_preregistrations():
    """No locked preregistration, nor any file locked beside one, may drift from its digest."""
    for path in ROOT.rglob('*.[nN][pP][zZ]'):
        if path.name.casefold() in UPSTREAM_DATA_NAMES:
            name = path.relative_to(ROOT).as_posix()
            raise ValueError(f'{name} is upstream data and must stay out of the repository')
    checked = 0
    for name, expected in preregistration_digests():
        path = ROOT / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f'Locked preregistration file is missing: {name}')
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'{name} does not match its SHA-256 lock: {actual} != {expected}')
        checked += 1
    return checked


def check_asset_checksums():
    """Each released asset directory publishes checksums that agree with its files.

    A downloader verifies a checkpoint against the SHA256SUMS file beside it, without this
    checkout, so every checkpoint must be named by one and every line must still be true.
    """
    named, verified = set(), 0
    files = sorted((ROOT / 'release-assets').glob('*/SHA256SUMS*.txt'))
    if not files:
        raise ValueError('No release-asset checksum files found')
    for sums in files:
        # sha256sum --check treats a trailing CR as part of the file name, so CRLF here makes
        # the file unusable with the very tool it is published for.
        if b'\r\n' in sums.read_bytes():
            raise ValueError(f'{sums.relative_to(ROOT).as_posix()} must use LF line endings')
        for line in sums.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            digest, name = line.split()
            path = sums.parent / name
            relative = path.relative_to(ROOT).as_posix()
            checkpoint = path.suffix.lower() == '.npz'
            if checkpoint and relative not in RELEASE_CHECKPOINTS:
                raise ValueError(f'{sums.relative_to(ROOT).as_posix()} names an unknown release checkpoint: {relative}')
            named.add(relative)
            if not path.exists() and not path.is_symlink():
                # Checkpoints are published separately and a source distribution omits them.
                if checkpoint:
                    expected = RELEASE_CHECKPOINTS[relative]
                    if digest != expected:
                        raise ValueError(f'{relative} has the wrong published digest in '
                                         f'{sums.relative_to(ROOT).as_posix()}: {digest} != {expected}')
                    continue
                raise ValueError(f'{sums.name} names a file that is not here: {name}')
            if not path.is_file() or path.is_symlink():
                raise ValueError(f'{sums.name} names something that is not a regular file: {name}')
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != digest:
                raise ValueError(f'{relative} does not match {sums.name}: {actual} != {digest}')
            verified += 1
    unlisted = sorted(set(RELEASE_CHECKPOINTS) - named)
    if unlisted:
        raise ValueError('Release checkpoints no checksum file names: ' + ', '.join(unlisted))
    return verified


def check_manifest():
    """The replication manifest must match the tree and cover every shipped module."""
    listed = {}
    for line in read(MANIFEST).splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        name = name.strip().removeprefix('./')
        if name in listed:
            raise ValueError(f'{MANIFEST} lists {name} twice')
        listed[name] = digest
    # The DepMap cache ships as a separate asset, so the manifest carries its published digest.
    cache = f'src/data/{CACHE_NAME}'
    if listed.get(cache) != CACHE_SHA256:
        raise ValueError(f'{MANIFEST} does not carry the published digest for {CACHE_NAME}')
    for name, expected in listed.items():
        path = ROOT / name
        if path.is_symlink():
            raise ValueError(f'{MANIFEST} lists a symlink: {name}')
        if name == cache and not path.exists():
            continue
        if not path.is_file():
            raise ValueError(f'{MANIFEST} lists a missing or non-regular file: {name}')
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'{name} does not match {MANIFEST}: {actual} != {expected}')
    # A new module must not reach a release without entering the manifest.
    shipped = {path.relative_to(ROOT).as_posix()
               for path in (ROOT / 'src').rglob('*.py') if '__pycache__' not in path.parts}
    uncovered = sorted(shipped - set(listed))
    if uncovered:
        raise ValueError(f'{MANIFEST} does not cover shipped modules: {", ".join(uncovered)}')
    return len(listed)


def sealed_ledger_digests():
    """Yield the release paths and digests recorded by the two spent-holdout ledgers."""
    ledger = json.loads(read(SEALED_LEDGER))
    for key, name in SEALED_LEDGER_FILES.items():
        yield name, ledger[key]
    directory = Path(SEALED_LEDGER).parent
    for event in ledger['sealed_evaluations']:
        yield SEALED_LEDGER_WEIGHTS, event['weights_sha256']
        identity = event['timestamp_ist'], event['status']
        if (identity in UNAVAILABLE_EMERALDBAY_RECEIPTS
                and event.get('receipt_status') == 'Earlier receipt bytes are unavailable in this release.'
                and 'receipt_path' not in event):
            continue
        yield (directory / event['receipt_path']).as_posix(), event['receipt_sha256']
    directory = Path(NORMAN_SEALED_LEDGER).parent
    for event in json.loads(read(NORMAN_SEALED_LEDGER)):
        yield (directory / event['receipt_path']).as_posix(), event['receipt_sha256']


def check_sealed_ledger():
    """The released receipts and weights must match the digests recorded by the sealed runs."""
    checked = 0
    actual_digests = {}
    for name, expected in sealed_ledger_digests():
        path = ROOT / name
        if name not in actual_digests:
            if path.is_file() and not path.is_symlink():
                actual_digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            elif (name == SEALED_LEDGER_WEIGHTS and not path.exists() and not path.is_symlink()
                  and (ROOT / 'PKG-INFO').is_file()):
                # The sdist omits the separately published weights.
                actual_digests[name] = RELEASE_CHECKPOINTS[name]
            else:
                raise ValueError(f'File recorded in the sealed ledger is missing: {name}')
        actual = actual_digests[name]
        if actual != expected:
            raise ValueError(f'{name} does not match the sealed ledger digest: {actual} != {expected}')
        checked += 1
    return checked


def protected_inventory_digests():
    """Read the frozen evidence inventory in sha256sum format."""
    listed = {}
    for number, line in enumerate(read(PROTECTED_INVENTORY).splitlines(), start=1):
        if not line.strip() or line.startswith('#'):
            continue
        entry = re.fullmatch(r'([0-9a-f]{64})  \./(.+)', line)
        if entry is None:
            raise ValueError(f'{PROTECTED_INVENTORY} has an invalid checksum on line {number}')
        digest, name = entry.groups()
        if name in listed:
            raise ValueError(f'{PROTECTED_INVENTORY} lists {name} twice')
        listed[name] = digest
    return listed


def check_protected_inventory():
    """Check the membership and exact bytes of the frozen evidence."""
    listed = protected_inventory_digests()
    expected = {
        'LICENSE',
        SEALED_LEDGER,
        NORMAN_SEALED_LEDGER,
        'tests/fixtures/reference_robust_calibration.py',
        'tools/norman/bench/DATA_LICENSES.md',
        # Sole record of the group-count and metadata digests the EmeraldBay replay reads.
        'docs/emeraldbay/PROVENANCE_AND_LICENSES.md',
        # The locked Norman preregistration names this split file but pins only the document.
        'tools/norman/exact_5splits.json',
    }
    for pattern in ('docs/*/receipts/**/*', '**/PREREGISTRATION*', 'release-assets/**/*',
                    '**/*.sha256', '**/*.sha256.json', '**/SHA256SUMS*.txt'):
        expected.update(path.relative_to(ROOT).as_posix() for path in ROOT.glob(pattern)
                        if path.is_file() or path.is_symlink())
    # The replication manifest is refreshed as shipped code changes. The inventory cannot hash itself.
    expected.difference_update({MANIFEST, PROTECTED_INVENTORY})
    unlisted = sorted(expected - listed.keys())
    unexpected = sorted(listed.keys() - expected)
    if unlisted or unexpected:
        raise ValueError(f'{PROTECTED_INVENTORY} has unlisted evidence {unlisted} '
                         f'and unexpected entries {unexpected}')
    mismatches = []
    for name, digest in listed.items():
        path = ROOT / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f'{PROTECTED_INVENTORY} lists a missing or non-regular file: {name}')
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            mismatches.append(f'{name} does not match {PROTECTED_INVENTORY}: {actual} != {digest}')
    if mismatches:
        raise ValueError('\n'.join(mismatches))
    return len(listed)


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
    documents = [
        *ROOT.glob('*.md'),
        *(ROOT / 'docs').rglob('*.md'),
        *(ROOT / 'src').rglob('*.md'),
    ]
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


def check_paper():
    """The manuscript builds from its own sources and cites only keys the bibliography defines."""
    paper = ROOT / 'paper'
    missing = [name for name in ('main.tex', 'references.bib', 'arxiv.sty', 'main.pdf')
               if not (paper / name).exists()]
    if missing:
        raise ValueError('Missing manuscript files: ' + ', '.join(missing))
    source = (paper / 'main.tex').read_text(encoding='utf-8')
    defined = set(re.findall(r'^@\w+\{([^,]+),', (paper / 'references.bib').read_text(encoding='utf-8'), re.M))
    cited = {key.strip() for run in re.findall(r'\\cite[tp]?\{([^}]*)\}', source) for key in run.split(',')}
    unknown = sorted(cited - defined)
    if unknown:
        raise ValueError('Manuscript cites undefined references: ' + ', '.join(unknown))
    uncited = sorted(defined - cited)
    if uncited:
        raise ValueError('Bibliography entries no citation reaches: ' + ', '.join(uncited))
    labels = set(re.findall(r'\\label\{(tab:[^}]*)\}', source))
    dangling = sorted({ref for ref in re.findall(r'\\ref\{(tab:[^}]*)\}', source)} - labels)
    if dangling:
        raise ValueError('Manuscript references undefined tables: ' + ', '.join(dangling))
    if (paper / 'main.pdf').stat().st_size < 100_000:
        raise ValueError('paper/main.pdf looks truncated')
    return dict(citations=len(cited), tables=len(labels), pdf_bytes=(paper / 'main.pdf').stat().st_size)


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
    package_names = (f'opal_research-{version}-py3-none-any.whl', f'opal_research-{version}.tar.gz')
    separate_assets = {Path(name).name: digest for name, digest in RELEASE_CHECKPOINTS.items()}
    separate_assets[CACHE_NAME] = CACHE_SHA256
    allowed = {*package_names, *separate_assets}
    paths = {}
    for path in sorted(directory.iterdir()):
        if path.name not in allowed or not path.is_file() or path.is_symlink():
            raise ValueError('Unexpected release artifact: ' + path.name)
        paths[path.name] = path
    missing = [name for name in package_names if name not in paths]
    if missing:
        raise ValueError(f'Missing release artifacts in {directory}: {", ".join(missing)}')
    for name, expected in separate_assets.items():
        if name in paths and hashlib.sha256(paths[name].read_bytes()).hexdigest() != expected:
            raise ValueError('Altered data file: ' + name)
    packages = [paths[name] for name in package_names]
    return {p.name: dict(source_files=check_package(p, version), bytes=p.stat().st_size,
                         sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in packages}


def check_workflows():
    """Every CI workflow must be parseable YAML.

    A workflow GitHub cannot parse does not fail: it does not run at all, so every other check
    in this file silently stops guarding the release. That failure mode is invisible on the pull
    request, which reports only the checks that did start. PyYAML is not a release dependency, so
    when it is absent this returns None and the report says the check did not run.
    """
    try:
        import yaml
    except ImportError:
        return None
    workflows = sorted((ROOT / '.github' / 'workflows').glob('*.yml'))
    if not workflows:
        raise ValueError('no CI workflows found under .github/workflows')
    for path in workflows:
        try:
            parsed = yaml.safe_load(path.read_text(encoding='utf-8'))
        except yaml.YAMLError as exc:
            raise ValueError(f'{path.relative_to(ROOT).as_posix()} is not parseable YAML: {exc}') from exc
        if not isinstance(parsed, dict) or not parsed.get('jobs'):
            raise ValueError(f'{path.relative_to(ROOT).as_posix()} defines no jobs')
    return len(workflows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--artifacts', type=Path, help='directory with one built wheel and one sdist')
    args = parser.parse_args()
    if (ROOT / 'PKG-INFO').is_file() and not all((ROOT / name).is_file() for name in RELEASE_CHECKPOINTS):
        parser.error('The source distribution omits the release checkpoints. The full release gate requires '
                     'a complete checkout. From that checkout, verify built packages with --artifacts release-dist.')
    version = check_version()
    weights = check_weights()
    checkpoints = check_release_checkpoints()
    preregistrations = check_preregistrations()
    sealed_ledger = check_sealed_ledger()
    manifest = check_manifest()
    asset_checksums = check_asset_checksums()
    protected_inventory = check_protected_inventory()
    documents, links = check_links()
    paper = check_paper()
    workflows = check_workflows()
    report = dict(status='passed', version=version, weights_files=weights, release_checkpoints=checkpoints,
                  preregistrations=preregistrations, sealed_ledger=sealed_ledger, manifest=manifest,
                  asset_checksums=asset_checksums, protected_inventory=protected_inventory,
                  documents=documents, relative_links=links, paper=paper,
                  fewshot_benchmark=recorded_fewshot_benchmark(),
                  workflows=workflows if workflows is not None else 'not checked, PyYAML absent')
    if args.artifacts:
        report['artifacts'] = check_artifacts(args.artifacts, version)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
