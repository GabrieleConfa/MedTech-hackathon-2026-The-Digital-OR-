"""Smoke test: the package and all its modules import."""

import importlib

MODULES = ["cleaning", "config", "ingest", "reconstruction", "robot", "viewer"]


def test_package_imports() -> None:
    import digital_or

    assert digital_or.__version__
    for name in MODULES:
        importlib.import_module(f"digital_or.{name}")
