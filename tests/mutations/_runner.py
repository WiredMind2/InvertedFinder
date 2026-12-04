"""Shared by the mutation checks: run a test module's tests and report.

A mutation check breaks one rule of a module at a time and confirms that at
least one test fails. A rule whose break no test notices is untested,
whatever the test count says.
"""
import inspect
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))


def failures(test_module) -> list[str]:
    """The names of the test module's tests that fail or raise."""
    failed = []
    for name, test in inspect.getmembers(test_module, inspect.isfunction):
        if name.startswith("test_"):
            try:
                test()
            except Exception:  # noqa: BLE001 - any failure is what we look for
                failed.append(name)
    return failed


def load(source: str, path: Path, package: str) -> types.ModuleType:
    """A package module built from `source`, so that its relative imports resolve."""
    module = types.ModuleType(f"{package}.{path.stem}_broken")
    module.__package__ = package
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def check(test_module, attribute: str, breaks: dict[str, tuple[str, str]], path: Path, package: str) -> int:
    """Replace one line of the module behind `test_module.attribute` at a
    time and run its tests. Returns the number of breaks no test noticed."""
    original = getattr(test_module, attribute)
    source = path.read_text(encoding="utf-8")
    intact = failures(test_module)
    if intact:
        print(f"the module as it stands fails {len(intact)} test(s): {intact}")
        return len(breaks)
    unnoticed = []
    for label, (old, new) in breaks.items():
        if old not in source:
            print(f"NO MATCH  {label}: the line to break was not found")
            unnoticed.append(label)
            continue
        setattr(test_module, attribute, load(source.replace(old, new), path, package))
        failed = failures(test_module)
        setattr(test_module, attribute, original)
        if failed:
            print(f"caught    {label} ({failed[0]})")
        else:
            print(f"UNNOTICED {label}")
            unnoticed.append(label)
    print(f"{len(breaks) - len(unnoticed)} of {len(breaks)} broken rules noticed by a test")
    return len(unnoticed)
