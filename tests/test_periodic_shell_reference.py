"""Unit tests for ssislib.periodic_shell_reference."""

from __future__ import annotations

import unittest

from ssislib.periodic_shell_reference import (
    exchange_microstate_count,
    madelung_subshell_order,
    period_length,
    periodic_electron_configuration,
    principal_shell_capacity,
    subshell_capacity,
)


class PeriodicShellReferenceTests(unittest.TestCase):
    def test_block_and_shell_degeneracies(self) -> None:
        self.assertEqual([subshell_capacity(l)["capacity"] for l in range(4)], [2, 6, 10, 14])
        self.assertEqual([subshell_capacity(l)["block"] for l in range(4)], ["s", "p", "d", "f"])
        for n in range(1, 8):
            shell = principal_shell_capacity(n)
            self.assertEqual(shell["capacity"], 2 * n * n)
            self.assertEqual(shell["subshell_sum"], 2 * n * n)
        self.assertEqual([period_length(p) for p in range(1, 8)], [2, 8, 8, 18, 18, 32, 32])

    def test_madelung_order_and_configurations(self) -> None:
        order = [row["label"] for row in madelung_subshell_order(8)]
        self.assertEqual(order[:10], ["1s", "2s", "2p", "3s", "3p", "4s", "3d", "4p", "5s", "4d"])

        closures = [z for z in range(1, 119) if periodic_electron_configuration(z)["is_noble_gas_closure"]]
        self.assertEqual(closures, [2, 10, 18, 36, 54, 86, 118])

        carbon = periodic_electron_configuration(6)
        self.assertEqual((carbon["period"], carbon["block"], carbon["unpaired_electrons"], carbon["spin_multiplicity"]), (2, "p", 2, 3))
        nitrogen = periodic_electron_configuration(7)
        self.assertEqual((nitrogen["unpaired_electrons"], nitrogen["spin_multiplicity"]), (3, 4))
        neon = periodic_electron_configuration(10)
        self.assertEqual((neon["unpaired_electrons"], neon["is_noble_gas_closure"]), (0, True))
        og = periodic_electron_configuration(118)
        self.assertEqual((og["period"], og["block"], og["is_noble_gas_closure"]), (7, "p", True))

    def test_exchange_microstate_counts(self) -> None:
        self.assertEqual(exchange_microstate_count(6, 2, statistics="fermion")["microstates"], 15)
        self.assertEqual(exchange_microstate_count(6, 2, statistics="boson")["microstates"], 21)
        self.assertEqual(exchange_microstate_count(6, 2, statistics="distinguishable")["microstates"], 36)
        blocked = exchange_microstate_count(6, 7, statistics="fermion")
        self.assertEqual(blocked["microstates"], 0)
        self.assertTrue(blocked["pauli_blocked"])
        self.assertEqual(blocked["exchange_parity"], -1)

    def test_invalid_inputs_rejected(self) -> None:
        for bad in (0, 119, True, "6"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                periodic_electron_configuration(bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            subshell_capacity(-1)
        with self.assertRaises(ValueError):
            period_length(0)
        with self.assertRaises(ValueError):
            exchange_microstate_count(4, 2, statistics="anyon")


if __name__ == "__main__":
    unittest.main()
