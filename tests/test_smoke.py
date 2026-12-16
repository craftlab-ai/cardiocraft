"""Phase 0 smoke test ensuring core package layout is importable."""

import src


def test_package_exists() -> None:
    assert src is not None
