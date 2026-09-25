"""
pytest configuration for the storage-option equilibrium test suite.

Registers custom markers:
  slow  — tests that run very large grids (hardcoded dx=0.01 or similar) and
           may take several minutes.  Excluded from the default fast-CI run.
           Re-include with:  pytest -m slow  or  pytest -m ""
"""
import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "slow: marks tests as slow (large hardcoded grids); "
        "deselected by default — run with -m slow to include",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Auto-skip slow tests unless -m slow is explicitly requested."""
    # If the user passed an explicit -m expression, honour it as-is.
    if config.option.markexpr:
        return
    skip_slow = pytest.mark.skip(
        reason="Slow test (hardcoded large grid); pass -m slow to enable"
    )
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)
