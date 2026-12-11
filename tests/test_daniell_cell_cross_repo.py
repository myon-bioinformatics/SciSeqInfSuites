"""Compare the staged FFSS integer model with SSIS electrochemistry."""
import base64, importlib, json, os, re, sys, unittest
from pathlib import Path
from xml.etree import ElementTree

from ssislib import load_vendored
from ssislib.daniell_cell_reference import faraday_from_charge, partition_regime, reaction_capacity
from ssislib.electrochemistry import FARADAY_C_PER_MOL, ionic_charge_c

_cli = load_vendored("ssis_cli_args", "vendor/cli_args.py")
_conditions = load_vendored("ssis_pyth_conditions", "vendor/pyth_conditions.py")
_xprobe = load_vendored("ssis_xprobe", "vendor/xprobe.py")

PACKET_MOL = 1e-6  # Explicit common scale for each atom, ion and electron packet.
REGIMES = ("none", "impermeable", "porous")


def acceptance(facts, expected):
    conditions = {name: {"col": name, "op": "==", "value": value}
                  for name, value in expected.items()}
    return all(value is True for value in _conditions.compare_conditions(facts, conditions).values())


class DaniellCrossRepoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        value = os.environ.get("SSIS_STRUCTURE_PROVIDER_ROOT")
        if not value:
            raise unittest.SkipTest("sibling providers not staged")
        root = Path(value).resolve(strict=True)
        for provider in ("FluidFullSpeedSimulation", "DRAgoWing"):
            checkout = root / provider
            result = _cli.run_command(
                _cli.Command(["git", "-C", str(checkout), "rev-parse", "HEAD"]),
                check=True, timeout=10, max_output_bytes=4096)
            sha = result.stdout.strip()
            if not re.fullmatch(r"[0-9a-f]{40}", sha):
                raise ValueError(f"missing checkout identity: {provider}")
            print(f"{provider} {sha}")
        # The accepted FFSS provider now imports its canonical ion-transport module.
        checkout = (root / "FluidFullSpeedSimulation").resolve(strict=True)
        sys.path.insert(0, str(checkout))
        try:
            cls.ffss = importlib.import_module("fluidlib.daniell_cell")
            transport = importlib.import_module("fluidlib.ion_transport")
        finally:
            sys.path.pop(0)
        for module in (cls.ffss, transport):
            if not Path(module.__file__).resolve().is_relative_to(checkout):
                raise ValueError("FFSS must be imported from the explicitly staged checkout")
        cls.dra = _cli.load_vendored("ssis_test_daniell_dra", root / "DRAgoWing/dragowing.py")
        cls.md = _cli.load_vendored("ssis_test_daniell_md", root / "DRAgoWing/vendor/markdown/markdown.py")

    def test_each_step_against_stoichiometry_and_capacity(self):
        for zn, cu, initial_zn_ion, initial_cu_metal in (
                (100, 40, 40, 20), (0, 5, 0, 0), (5, 0, 2, 3),
                (1, 7, 0, 0), (7, 3, 2, 3), (3, 3, 0, 0), (100, 100, 3, 5)):
            capacity = reaction_capacity(zn * PACKET_MOL, cu * PACKET_MOL)
            limit = min(zn, cu)
            self.assertAlmostEqual(capacity["reaction_mol"], limit * PACKET_MOL, delta=1e-15)
            for kind in REGIMES:
                with self.subTest(zn=zn, cu=cu, kind=kind):
                    result = self.ffss.simulate_daniell_cell(
                        kind, initial_zn_metal=zn, initial_cu_ion=cu,
                        initial_zn_ion=initial_zn_ion, initial_cu_metal=initial_cu_metal)
                    self.assertEqual(result["partition"], kind)
                    self.assertIs(result["conserved"], True)
                    self.assertEqual(len(result["history"]), 20)
                    previous = 0
                    for step, row in enumerate(result["history"], 1):
                        external = {"none": 0, "impermeable": min(1, limit),
                                    "porous": min(2 * step, limit)}[kind]
                        direct = min(4 * step, limit) if kind == "none" else 0
                        facts = {
                            "step": row["step"],
                            "zn": row["zn_metal"] + row["zn2_anode"] + row["zn2_cathode"],
                            "cu": row["cu_metal"] + row["cu_on_zn"] + row["cu2_anode"] + row["cu2_cathode"],
                            "sulfate": row["so4_anode"] + row["so4_cathode"],
                            "net_charge": row["anode_charge"] + row["cathode_charge"],
                            "anode_charge": row["anode_charge"],
                            "cathode_charge": row["cathode_charge"],
                            "zn_consumed": zn - row["zn_metal"],
                            "direct": row["cu_on_zn"],
                            "external": row["external_electrons"],
                            "step_electrons": row["step_electrons"],
                            "cu_deposited": row["cu_metal"] - initial_cu_metal,
                            "integer": all(type(v) is int for v in row.values()),
                            "nonnegative": all(v >= 0 for k, v in row.items()
                                               if k not in ("anode_charge", "cathode_charge")),
                        }
                        imbalance = 2 * external if not partition_regime(kind)["allows_ion_migration"] else 0
                        expected = {
                            "step": step, "zn": zn + initial_zn_ion, "cu": cu + initial_cu_metal,
                            "sulfate": initial_zn_ion + cu, "net_charge": 0,
                            "anode_charge": imbalance, "cathode_charge": -imbalance,
                            "zn_consumed": external + direct, "direct": direct,
                            "external": 2 * external, "step_electrons": 2 * (external - previous),
                            "cu_deposited": external, "integer": True, "nonnegative": True,
                        }
                        self.assertTrue(acceptance(facts, expected), (facts, expected))
                        # Charge is cumulative external electron amount, not net cell charge.
                        charge = row["external_electrons"] * PACKET_MOL * FARADAY_C_PER_MOL
                        faraday = faraday_from_charge(charge)
                        self.assertAlmostEqual(ionic_charge_c(row["anode_charge"] * PACKET_MOL / 2, 2)
                                               if row["anode_charge"] >= 0 else
                                               ionic_charge_c(-row["anode_charge"] * PACKET_MOL / 2, -2),
                                               imbalance * PACKET_MOL * FARADAY_C_PER_MOL, delta=1e-12)
                        self.assertAlmostEqual(faraday["cu_deposited_mol"],
                                               facts["cu_deposited"] * PACKET_MOL, delta=1e-15)
                        self.assertAlmostEqual(faraday["zn_dissolved_mol"] + direct * PACKET_MOL,
                                               facts["zn_consumed"] * PACKET_MOL, delta=1e-15)
                        self.assertLessEqual(charge, capacity["charge_c"] + 1e-12)
                        previous = external
                    self.assertEqual(result["external_electrons"], 2 * previous)
                    json.dumps(result, allow_nan=False)

    def test_negative_inputs_and_missing_or_mutated_evidence(self):
        cases = [
            {"name": f"{key}:{bad!r}", "value": {key: bad}, "raises": ValueError}
            for key in ("steps", "initial_zn_metal", "initial_cu_metal", "initial_zn_ion", "initial_cu_ion")
            for bad in (-1, 0.5, 1.0, True, None, "2", float("nan"), float("inf"))
        ]
        cases.append({"name": "steps:zero", "value": {"steps": 0}, "raises": ValueError})
        report = _xprobe.run_cases(lambda options: self.ffss.simulate_daniell_cell("porous", **options), cases)
        self.assertTrue(report["passed"], report)
        expected = {"charge": 0, "electrons": 80}
        mutations = [
            {"name": "valid", "value": expected, "expected": True},
            {"name": "missing", "value": {"electrons": 80}, "expected": False},
            {"name": "charge-leak", "value": {"charge": 2, "electrons": 80}, "expected": False},
            {"name": "wrong-reaction", "value": {"charge": 0, "electrons": 79}, "expected": False},
        ]
        report = _xprobe.run_cases(lambda facts: acceptance(facts, expected), mutations)
        self.assertTrue(report["passed"], report)

    def test_rich_markdown_uses_observed_electron_history(self):
        documents = []
        for kind, expected in zip(REGIMES, (0, 2, 80), strict=True):
            result = self.ffss.simulate_daniell_cell(kind)
            x = [row["step"] for row in result["history"]]
            y = [row["external_electrons"] for row in result["history"]]
            self.assertEqual(y[-1], expected)
            fence = self.dra.figure_markdown("series", x=x, y=y, title=kind,
                                             x_title="Step (dimensionless)", y_title="External electron packets")
            spec = self.dra.figure_fence_spec("\n".join(fence.splitlines()[1:-1]))
            self.assertEqual(spec["data"][0]["x"], x)
            self.assertEqual(spec["data"][0]["y"], y)
            documents.append(fence)
        html = self.md.markdown_to_html("\n\n".join(documents),
                                        fence_renderers={"dragowing-figure": self.dra.figure_fence_html})
        images = re.findall(r'data:image/svg\+xml;base64,([^"]+)"', html)
        self.assertEqual(len(images), len(REGIMES))
        for encoded in images:
            self.assertTrue(ElementTree.fromstring(base64.b64decode(encoded, validate=True)).tag.endswith("svg"))
        self.assertNotIn("<script", html)


if __name__ == "__main__":
    unittest.main()
