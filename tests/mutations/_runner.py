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


def tests_of(test_module) -> tuple[list, list]:
    """The module's tests that take no argument, and those that need pytest's fixtures."""
    tests = [(name, test) for name, test in inspect.getmembers(test_module, inspect.isfunction) if name.startswith("test_")]
    plain = [test for name, test in tests if not inspect.signature(test).parameters]
    with_fixtures = [name for name, test in tests if inspect.signature(test).parameters]
    return plain, with_fixtures


def failures(plain: list) -> list[str]:
    """The names of the tests that fail or raise. A test that waited for an
    error that never came fails like any other."""
    failed = []
    for test in plain:
        try:
            test()
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:  # noqa: BLE001 - any failure is what we look for, pytest's own Fail included
            failed.append(test.__name__)
    return failed


def load(source: str, path: Path, package: str) -> types.ModuleType:
    """A package module built from `source`, so that its relative imports resolve."""
    module = types.ModuleType(f"{package}.{path.stem}_broken")
    module.__package__ = package
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def check(
    test_module,
    attribute: str,
    breaks: dict[str, tuple[str, str]],
    path: Path,
    package: str,
    only: tuple[str, ...] | None = None,
) -> int:
    """Replace one line of the module behind `test_module.attribute` at a
    time and run the test module's tests that need no fixture, or only those
    `only` names. Returns the number of breaks no test noticed."""
    original = getattr(test_module, attribute)
    source = path.read_text(encoding="utf-8")
    plain, with_fixtures = tests_of(test_module)
    plain = [test for test in plain if only is None or test.__name__ in only]
    if with_fixtures:
        print(f"{len(with_fixtures)} test(s) need pytest's fixtures and are left to it")
    if only is not None:
        print(f"{len(plain)} test(s) run: {', '.join(sorted(only))}")
    intact = failures(plain)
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
        failed = failures(plain)
        setattr(test_module, attribute, original)
        if failed:
            print(f"caught    {label} ({failed[0]})")
        else:
            print(f"UNNOTICED {label}")
            unnoticed.append(label)
    print(f"{len(breaks) - len(unnoticed)} of {len(breaks)} broken rules noticed by a test")
    return len(unnoticed)
