from pathlib import Path

import pytest


@pytest.fixture
def release_asset():
    root = Path(__file__).resolve().parents[1]

    def require(path: Path) -> Path:
        # Setuptools writes root metadata into the sdist. GitHub source archives
        # have neither that metadata nor a .git directory, but include the assets.
        if not path.exists() and (root / "PKG-INFO").is_file():
            pytest.skip(f"source distribution omits release asset {path.name}")
        assert path.is_file(), f"missing release asset: {path}"
        return path

    return require
