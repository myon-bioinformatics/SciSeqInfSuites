"""Import-direction and no-dependency guard for the protein core (ssislib/protein_*.py).

Every ssislib/protein_<name>.py must be registered by <name>: in LAYERS (or
NO_PACKAGE_IMPORTS) as a core module, or in OUTSIDE_CORE as a module that only
shares the prefix. A core module may import only the standard library and core
modules in a lower layer (plus the explicit same-layer edges in
SAME_LAYER_ALLOWED). Nothing may run I/O or print at import time.

Layering, lowest first:

    L0  residues, provenance   data and utilities, no core imports
    L1  parse                  FASTA reading and symbol classification
    L2  features               sequence-derived profiles
    L3  hints, roi             heuristics
    L4  ss                     predicted secondary structure
        ssis_render            output sink: result dict -> text; imports no core module
"""

import ast, pathlib, subprocess, sys, unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "ssislib"
PREFIX = "protein_"      # a core module <name> is PACKAGE / (PREFIX + name + ".py")

# Lower number = lower layer. Modules not written yet are listed so the
# intended structure is enforced as soon as they appear.
LAYERS = {
    "residues": 0,
    "provenance": 0,
    "parse": 1,
    "features": 2,
    "hints": 3,
    "roi": 3,
    "ss": 4,
}
SAME_LAYER_ALLOWED = {("roi", "hints")}
# Modules that may not import any core module (output sink).
NO_PACKAGE_IMPORTS = {"ssis_render"}
# Same prefix, not core: they use other ssislib modules, so no core module may import them.
OUTSIDE_CORE = {"forcefield", "ionization", "templates"}

FORBIDDEN_TOP_LEVEL_CALLS = {"print", "open", "input", "exec", "eval", "breakpoint",
                             "__import__"}
FORBIDDEN_ANY_CALLS = {"__import__", "import_module"}


def _path_for(name, package=None):
    """File of the module <name>, or None."""
    path = pathlib.Path(PACKAGE if package is None else package) / f"{PREFIX}{name}.py"
    return path if path.is_file() else None


CACHE_MODES = ("off", "suite", "reuse")


class SourceSnapshot:
    """Discover and parse protein_*.py sources, with a selectable cache policy.

    cache="off":   no caching; every call rescans and re-parses (main's behaviour).
    cache="suite": (default) reuse results inside one module suite; begin_suite()
                   and end_suite() drop them, so the next suite sees fresh sources.
    cache="reuse": never drop results while the process lives. Fastest for
                   repeated in-process runs, but RISKY: edited, added or removed
                   sources stay invisible (stale results), and parse() hands out
                   the same mutable ast tree, so a caller that mutates it leaks
                   that change into every later test and suite.

    Keys include the package path, so pointing PACKAGE elsewhere (as the cache
    tests do) never returns another directory's result. File contents/mtimes are
    deliberately not part of the key; that is what suite clearing is for.
    """

    def __init__(self, cache="suite"):
        if cache not in CACHE_MODES:
            raise ValueError(f"cache must be one of {CACHE_MODES}, got {cache!r}")
        self.cache = cache
        self._modules = {}
        self._trees = {}
        self.misses = 0

    def modules(self, package):
        if self.cache == "off":
            return _scan_modules(package)
        key = pathlib.Path(package)
        if key not in self._modules:
            self.misses += 1
            self._modules[key] = _scan_modules(package)
        return self._modules[key]

    def parse(self, package, name):
        if self.cache == "off":
            return _parse_file(package, name)
        key = (pathlib.Path(package), name)
        if key not in self._trees:
            self.misses += 1
            self._trees[key] = _parse_file(package, name)
        return self._trees[key]

    def clear(self):
        self._modules.clear()
        self._trees.clear()

    def cached_entries(self):
        return len(self._modules) + len(self._trees)

    def begin_suite(self):
        if self.cache == "suite":
            self.clear()

    end_suite = begin_suite


def _scan_modules(package):
    return tuple(sorted(path.stem[len(PREFIX):] for path in pathlib.Path(package).glob(PREFIX + "*.py")))


def _parse_file(package, name):
    path = _path_for(name, package)
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


SNAPSHOT = SourceSnapshot()


def use_cache(mode):
    """Switch the policy from Python (e.g. a runner script); returns the snapshot."""
    global SNAPSHOT
    SNAPSHOT = SourceSnapshot(mode)
    return SNAPSHOT


def package_modules():
    return SNAPSHOT.modules(PACKAGE)


def core_modules():
    return tuple(name for name in package_modules() if name not in OUTSIDE_CORE)


def parse_module(name):
    return SNAPSHOT.parse(PACKAGE, name)


def setUpModule():
    # A suite inspects one source snapshot (unless cache="reuse" was chosen).
    SNAPSHOT.begin_suite()


def tearDownModule():
    SNAPSHOT.end_suite()


def _core_name(module):
    """<name> for a sibling module spelled protein_<name>, else None."""
    return module[len(PREFIX):] if module.startswith(PREFIX) else None


def collect_imports(tree, name):
    """Return (external_top_level_names, core_module_names) for module `name`."""
    external, internal = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                dotted = alias.name.split(".")
                core = _core_name(dotted[1]) if dotted[0] == "ssislib" and len(dotted) > 1 else None
                if core is None:
                    external.add(dotted[0])
                else:
                    internal.add(core)
        elif isinstance(node, ast.ImportFrom):
            dotted = (node.module or "").split(".") if node.module else []
            if node.level > 1 or (not node.level and dotted[:1] != ["ssislib"]):
                if node.level:
                    internal.add("<outside-package>")
                else:
                    external.add(dotted[0] if dotted else "")
                continue
            rest = dotted if node.level else dotted[1:]            # relative to ssislib
            targets = [rest[0]] if rest else [a.name for a in node.names]
            for target in targets:
                core = _core_name(target)
                if core is not None:
                    internal.add(core)
                elif node.level:
                    internal.add("<outside-package>")
                else:
                    external.add("ssislib")
    return external, internal


def call_name(node):
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def top_level_calls(tree):
    """Calls executed at import time (function bodies excluded)."""
    found = []

    def visit(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return
        if isinstance(node, ast.Call):
            found.append(call_name(node))
        for child in ast.iter_child_nodes(node):
            visit(child)

    for stmt in tree.body:
        visit(stmt)
    return found


class TestLayers(unittest.TestCase):
    def test_every_module_is_registered(self):
        for name in package_modules():
            self.assertTrue(name in LAYERS or name in NO_PACKAGE_IMPORTS or name in OUTSIDE_CORE,
                            f"protein module {name!r} is not registered in LAYERS or OUTSIDE_CORE")
        self.assertFalse(OUTSIDE_CORE & (set(LAYERS) | NO_PACKAGE_IMPORTS))

    def test_only_standard_library_is_imported(self):
        for name in core_modules():
            external, _ = collect_imports(parse_module(name), name)
            third_party = {m for m in external if m not in sys.stdlib_module_names}
            self.assertEqual(third_party, set(), f"protein module {name!r} imports {third_party}")

    def test_package_imports_point_to_lower_layers_only(self):
        for name in core_modules():
            _, internal = collect_imports(parse_module(name), name)
            internal.discard(name)
            if name in NO_PACKAGE_IMPORTS:
                self.assertEqual(internal, set(), f"protein module {name!r} must not import {internal}")
                continue
            self.assertIn(name, LAYERS, f"protein module {name!r} is not registered in LAYERS")
            for target in internal:
                self.assertIn(target, LAYERS, f"protein module {name!r} imports unknown {target!r}")
                ok = (LAYERS[target] < LAYERS[name]
                      or (name, target) in SAME_LAYER_ALLOWED)
                self.assertTrue(ok, f"protein module {name!r} (L{LAYERS[name]}) imports "
                                    f"{target!r} (L{LAYERS[target]})")

    def test_no_dynamic_imports(self):
        for name in core_modules():
            calls = {call_name(n) for n in ast.walk(parse_module(name))
                     if isinstance(n, ast.Call)}
            self.assertFalse(calls & FORBIDDEN_ANY_CALLS, f"protein module {name!r}")

    def test_no_io_at_import_time(self):
        for name in core_modules():
            calls = set(top_level_calls(parse_module(name)))
            self.assertFalse(calls & FORBIDDEN_TOP_LEVEL_CALLS,
                             f"protein module {name!r} calls "
                             f"{calls & FORBIDDEN_TOP_LEVEL_CALLS} at import")


class TestCommandLineEntryPoint(unittest.TestCase):
    """ssis.py is the only place that combines package modules with I/O."""

    def test_imports_only_stdlib_and_protein(self):
        path = ROOT / "ssis.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, "ssis.py uses a relative import")
                imported.add(node.module.split(".")[0])
        project_modules = {"ssislib"}
        third_party = {m for m in imported
                       if m not in project_modules and m not in sys.stdlib_module_names}
        self.assertEqual(third_party, set())
        self.assertTrue(project_modules <= imported)

    def test_package_does_not_import_the_entry_point(self):
        for name in core_modules():
            external, _ = collect_imports(parse_module(name), name)
            self.assertNotIn("ssis", external, f"protein module {name!r}")


class TestRuntimeWithoutSitePackages(unittest.TestCase):
    def test_imports_cleanly_with_site_disabled(self):
        modules = ", ".join(f"ssislib.{PREFIX}{m}" for m in core_modules())
        code = (
            "import sys\n"
            "assert not any(p.endswith(('site-packages', 'dist-packages')) for p in sys.path), sys.path\n"
            f"import {modules}\n"
        )
        result = subprocess.run([sys.executable, "-S", "-E", "-c", code], cwd=ROOT,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "")


def parse_cli(argv):
    """Split --cache off|suite|reuse from argv; the rest goes to unittest."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", choices=CACHE_MODES, default="suite")
    known, rest = parser.parse_known_args(argv)
    return known.cache, rest


if __name__ == "__main__":
    mode, rest = parse_cli(sys.argv[1:])
    use_cache(mode)
    unittest.main(argv=[sys.argv[0], *rest])
