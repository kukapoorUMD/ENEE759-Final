import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "quantum_verification.py"
EXAMPLES = ROOT / "examples"
sys.path.insert(0, str(ROOT))

import quantum_verification as qv


def ex(name):
    return str(EXAMPLES / name)


class ParserAndStatsTests(unittest.TestCase):
    def test_parser_validates_qubit_range(self):
        with self.assertRaises(ValueError):
            qv.parse_circuit(ex("bell.qc"), nqubits=1)

    def test_32_qubit_stats_do_not_simulate_statevector(self):
        stats = qv.circuit_stats(ex("large32_cancel_A.qc"), 32)

        self.assertEqual(stats.nqubits, 32)
        self.assertEqual(stats.gates, 12)
        self.assertEqual(stats.normalized_gates, 0)
        self.assertEqual(stats.max_qubit, 31)

    def test_openqasm_subset_parses_to_same_ir(self):
        with tempfile.TemporaryDirectory() as tmp:
            qasm = Path(tmp) / "bell.qasm"
            qasm.write_text(
                "\n".join(
                    [
                        "OPENQASM 2.0;",
                        'include "qelib1.inc";',
                        "qreg q[2];",
                        "h q[0];",
                        "cx q[0], q[1];",
                    ]
                )
            )

            gates = qv.parse_circuit(qasm, 2)
            stats = qv.circuit_stats(qasm, 2)

        self.assertEqual([(g.name, g.qubits) for g in gates], [("H", (0,)), ("CNOT", (0, 1))])
        self.assertEqual(stats.source_format, "openqasm")


class ExactQMDDTests(unittest.TestCase):
    def test_bell_and_bell_alt_are_exactly_equivalent(self):
        report = qv.compare_unitary(ex("bell.qc"), ex("bell_alt.qc"), 2)

        self.assertTrue(report.exact)
        self.assertTrue(report.phase_equiv)
        self.assertEqual(report.checked, 4)

    def test_not_bell_is_rejected_as_full_unitary(self):
        report = qv.compare_unitary(ex("bell.qc"), ex("not_bell.qc"), 2)

        self.assertFalse(report.exact)
        self.assertFalse(report.phase_equiv)
        self.assertEqual(report.first_basis, "00")
        self.assertEqual(report.first_output[0], "00")

    def test_global_minus_is_accepted_up_to_phase(self):
        report = qv.compare_unitary(ex("global_minus_A.qc"), ex("global_minus_B.qc"), 1)

        self.assertFalse(report.exact)
        self.assertTrue(report.phase_equiv)
        self.assertAlmostEqual(report.global_phase.real, -1.0)
        self.assertAlmostEqual(report.global_phase.imag, 0.0)

    def test_state_comparison_finds_phase_difference(self):
        report = qv.compare_state(ex("phase_A.qc"), ex("phase_B.qc"), 1)

        self.assertFalse(report.exact)
        self.assertFalse(report.phase_equiv)


class DDBackendTests(unittest.TestCase):
    def test_qmdd_signature_is_canonical_for_same_vector(self):
        a = qv.dd_stats([1 + 0j, 0j, 0j, 1 + 0j])
        b = qv.dd_stats([1 + 0j, 0j, 0j, 1 + 0j])

        self.assertEqual(a.signature, b.signature)
        self.assertGreater(a.node_count, 0)

    def test_tdd_nodes_are_reported_for_small_unitary(self):
        report = qv.compare_unitary(ex("bell.qc"), ex("bell_alt.qc"), 2, matrix_dd=True, tdd=True)

        self.assertEqual(report.matrix_nodes_a, 9)
        self.assertEqual(report.tdd_nodes_a, 9)


class LargeStructuralTests(unittest.TestCase):
    def test_32_qubit_structural_equivalence(self):
        self.assertTrue(qv.compare_structural(ex("large32_cancel_A.qc"), ex("large32_cancel_B.qc"), 32))

    def test_64_qubit_structural_mismatch(self):
        self.assertFalse(qv.compare_structural(ex("large64_mismatch_A.qc"), ex("large64_mismatch_B.qc"), 64))

    def test_exact_engine_refuses_32_qubits_by_default(self):
        cmd = [
            sys.executable,
            str(SCRIPT),
            "compare-unitary",
            "32",
            ex("large32_cancel_A.qc"),
            ex("large32_cancel_B.qc"),
        ]
        result = subprocess.run(cmd, text=True, capture_output=True)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Exact simulation refused", result.stderr + result.stdout)

    def test_cli_structural_handles_32_qubits(self):
        cmd = [
            sys.executable,
            str(SCRIPT),
            "structural",
            "32",
            ex("large32_cancel_A.qc"),
            ex("large32_cancel_B.qc"),
        ]
        result = subprocess.run(cmd, text=True, capture_output=True, check=True)

        self.assertIn("STRUCTURALLY EQUIVALENT", result.stdout)


if __name__ == "__main__":
    unittest.main()
