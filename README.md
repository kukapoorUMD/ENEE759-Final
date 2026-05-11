# Quantum Verification

Small Python prototype for comparing quantum circuits with exact simulation,
QMDD-style decision diagrams, TDD-style tensor diagrams, a conservative
large-qubit structural check, and a frontend IR that can ingest either the
native `.qc` format or a small OpenQASM/Cirq-export-friendly subset.

## Files

```text
quantum_verification.py          # verifier and CLI
examples/                        # sample .qc circuits
tests/test_quantum_verification.py
```

## Circuit Format

Native `.qc` files use one gate per non-comment line:

```text
H 0
X 1
Z 0
S 0
T 0
CNOT 0 1
CZ 0 1
SWAP 0 1
TOF 0 1 2
```

Qubit `0` is the most significant bit.

The parser also accepts a unitary OpenQASM 2-style subset:

```qasm
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
h q[0];
cx q[0], q[1];
```

Supported OpenQASM operations are `h`, `x`, `z`, `s`, `t`, `cx`/`cnot`,
`cz`, `swap`, and `ccx`/`tof`. Barriers are ignored. Measurement and reset are
rejected because the current exact engines compare unitary/state evolution.

## Run

No third-party dependencies are required.

```bash
cd quantum-verification
python3 quantum_verification.py stats 2 examples/bell.qc
python3 quantum_verification.py compare-state 1 examples/phase_A.qc examples/phase_B.qc
python3 quantum_verification.py compare-unitary 2 examples/bell.qc examples/bell_alt.qc
python3 quantum_verification.py compare-unitary 2 examples/bell.qc examples/not_bell.qc --matrix-dd --tdd
python3 quantum_verification.py structural 32 examples/large32_cancel_A.qc examples/large32_cancel_B.qc
```

## Main Commands

- `stats`: parse a circuit and print basic gate statistics.
- `compare-state`: compare final states from `|0...0>`.
- `compare-unitary`: compare the full unitary by checking every basis input.
- `structural`: run a scalable conservative check for large qubit counts.

Useful flags for `compare-unitary`:

- `--matrix-dd`: build the QMDD-style matrix decision diagram.
- `--tdd`: build the TDD-style tensor decision diagram.
- `--exhaustive`: continue after the first mismatch.
- `--backend python-dd`: select the built-in weighted BDD/QMDD prototype.
- `--max-exact-qubits N`: raise the exact-simulation safety limit.

## Cirq / BDD-QMDD-TDD Flow

The intended integration path is:

```text
Cirq circuit -> OpenQASM/custom .qc -> CircuitIR -> verifier backend
```

In practice, export the Cirq circuit to OpenQASM when possible, or write the
same gate list in `.qc`. Both input paths are normalized into the same
frontend-neutral `CircuitIR` before state, unitary, QMDD-style, TDD-style, or
structural verification runs.

## Test

```bash
python3 -m unittest discover -s tests -p "test*.py"
```

## Notes

Exact state and unitary checks are dense and exponential, so they are intended
for small circuits. The `structural` command is conservative and scalable, but
it only proves the simple cancellations it implements.
