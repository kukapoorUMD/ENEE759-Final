#!/usr/bin/env python3
"""

Circuit format:
    H q
    X q
    Z q
    S q
    T q
    CNOT control target
    CZ control target
    SWAP q1 q2
    TOF control1 control2 target

Dev Note -- Qubit numbering is big-endian: qubit 0 is the most significant bit of a basis
index.  The exact state/unitary engines are intentionally exponential and are
used for small benchmark circuits.  The structural engine is designed for
large-qubit smoke/regression tests where exact simulation is infeasible.
"""

from __future__ import annotations

import argparse
import cmath
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

EPS = 1e-9

GATE_ARITY = {
    "H": 1,
    "X": 1,
    "Z": 1,
    "S": 1,
    "T": 1,
    "CNOT": 2,
    "CZ": 2,
    "SWAP": 2,
    "TOF": 3,
    "CCNOT": 3,
}
QASM_GATE_ALIASES = {
    "h": "H",
    "x": "X",
    "z": "Z",
    "s": "S",
    "t": "T",
    "cx": "CNOT",
    "cnot": "CNOT",
    "cz": "CZ",
    "swap": "SWAP",
    "ccx": "TOF",
    "tof": "TOF",
}
SELF_INVERSE_GATES = {"H", "X", "Z", "CNOT", "CZ", "SWAP", "TOF", "CCNOT"}
BOOLEAN_GATES = {"X", "CNOT", "SWAP", "TOF", "CCNOT"}
PHASE_GATES = {"Z", "S", "T", "CZ"}

INV_SQRT2 = 1 / math.sqrt(2)
SINGLE_QUBIT_MATRICES = {
    "H": [[INV_SQRT2 + 0j, INV_SQRT2 + 0j], [INV_SQRT2 + 0j, -INV_SQRT2 + 0j]],
    "X": [[0j, 1 + 0j], [1 + 0j, 0j]],
    "Z": [[1 + 0j, 0j], [0j, -1 + 0j]],
    "S": [[1 + 0j, 0j], [0j, 1j]],
    "T": [[1 + 0j, 0j], [0j, cmath.exp(1j * math.pi / 4)]],
}


@dataclass(frozen=True)
class Gate:
    name: str
    qubits: Tuple[int, ...]
    line: int


@dataclass(frozen=True)
class CircuitIR:
    """Frontend-neutral circuit representation used by all backends."""

    gates: Tuple[Gate, ...]
    source_format: str
    declared_qubits: Optional[int] = None


@dataclass
class CircuitStats:
    nqubits: int
    gates: int
    single_qubit: int
    multi_qubit: int
    entangling: int
    phase: int
    touched_qubits: int
    max_qubit: int
    normalized_gates: int
    source_format: str = "qc"


@dataclass
class DDStats:
    node_count: int
    root_edge: complex
    signature: Tuple


@dataclass
class ComparisonReport:
    circuit_a: str
    circuit_b: str
    nqubits: int
    mode: str
    checked: int
    total: int
    exact: bool
    phase_equiv: bool
    global_phase: Optional[complex]
    nodes_a: Optional[float] = None
    nodes_b: Optional[float] = None
    matrix_nodes_a: Optional[int] = None
    matrix_nodes_b: Optional[int] = None
    tdd_nodes_a: Optional[int] = None
    tdd_nodes_b: Optional[int] = None
    first_basis: Optional[str] = None
    first_output: Optional[Tuple[str, complex, complex]] = None
    reason: Optional[str] = None


def clean(z: complex) -> complex:
    real = 0.0 if abs(z.real) < 1e-12 else z.real
    imag = 0.0 if abs(z.imag) < 1e-12 else z.imag
    return complex(real, imag)


def fmt(z: Optional[complex]) -> str:
    if z is None:
        return "None"
    z = clean(z)
    if abs(z.imag) < 1e-12:
        return f"{z.real:.6f}"
    if abs(z.real) < 1e-12:
        return f"{z.imag:.6f}j"
    sign = "+" if z.imag >= 0 else "-"
    return f"{z.real:.6f}{sign}{abs(z.imag):.6f}j"


def strip_line_comment(line: str) -> str:
    for marker in ("//", "#"):
        if marker in line:
            line = line.split(marker, 1)[0]
    return line.strip()


def detect_circuit_format(path: Path, lines: Sequence[str]) -> str:
    suffix = path.suffix.lower()
    if suffix in {".qasm", ".openqasm"}:
        return "openqasm"
    for raw in lines[:20]:
        line = strip_line_comment(raw)
        if line.upper().startswith("OPENQASM") or line.lower().startswith(("qreg ", "include ")):
            return "openqasm"
    return "qc"


def parse_circuit_ir(path: str | Path, nqubits: Optional[int] = None) -> CircuitIR:
    path = Path(path)
    lines = path.read_text().splitlines()
    source_format = detect_circuit_format(path, lines)
    if source_format == "openqasm":
        return parse_openqasm_lines(path, lines, nqubits)
    return CircuitIR(tuple(parse_qc_lines(path, lines, nqubits)), "qc", None)


def parse_circuit(path: str | Path, nqubits: Optional[int] = None) -> List[Gate]:
    return list(parse_circuit_ir(path, nqubits).gates)


def parse_qc_lines(path: Path, lines: Iterable[str], nqubits: Optional[int] = None) -> List[Gate]:
    gates: List[Gate] = []
    for line_no, raw in enumerate(lines, start=1):
        line = strip_line_comment(raw)
        if not line:
            continue
        parts = line.split()
        name = parts[0].upper()
        if name not in GATE_ARITY:
            raise ValueError(f"{path}:{line_no}: unknown gate '{parts[0]}'")
        if len(parts) != GATE_ARITY[name] + 1:
            raise ValueError(
                f"{path}:{line_no}: gate {name} expects {GATE_ARITY[name]} operands, "
                f"got {len(parts) - 1}"
            )
        try:
            qubits = tuple(int(x) for x in parts[1:])
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: operands must be integers") from exc
        if nqubits is not None:
            validate_operands(path, line_no, name, qubits, nqubits)
        gates.append(Gate(name, qubits, line_no))
    return gates


def parse_openqasm_lines(path: Path, lines: Sequence[str], nqubits: Optional[int] = None) -> CircuitIR:
    gates: List[Gate] = []
    registers: Dict[str, Tuple[int, int]] = {}
    declared_qubits = 0

    for line_no, raw in enumerate(lines, start=1):
        line = strip_line_comment(raw).rstrip(";")
        if not line:
            continue
        lowered = line.lower()
        if lowered.startswith(("openqasm", "include", "creg ")):
            continue
        if lowered.startswith("qreg "):
            match = re.fullmatch(r"qreg\s+([A-Za-z_]\w*)\[(\d+)\]", line, re.IGNORECASE)
            if not match:
                raise ValueError(f"{path}:{line_no}: malformed qreg declaration")
            name, size_text = match.groups()
            size = int(size_text)
            registers[name] = (declared_qubits, size)
            declared_qubits += size
            continue
        if lowered.startswith("barrier "):
            # Barriers do not affect unitary semantics.
            continue
        if lowered.startswith("reset "):
            raise ValueError(f"{path}:{line_no}: reset is not supported by the unitary verifier")
        if lowered.startswith("measure "):
            raise ValueError(f"{path}:{line_no}: measurement is not supported by the unitary verifier")

        match = re.fullmatch(r"([A-Za-z_]\w*)\s+(.+)", line)
        if not match:
            raise ValueError(f"{path}:{line_no}: malformed OpenQASM operation")
        qasm_name, operand_text = match.groups()
        name = QASM_GATE_ALIASES.get(qasm_name.lower())
        if name is None:
            raise ValueError(f"{path}:{line_no}: unsupported OpenQASM gate '{qasm_name}'")
        operands = [part.strip() for part in operand_text.split(",")]
        if len(operands) != GATE_ARITY[name]:
            raise ValueError(
                f"{path}:{line_no}: gate {name} expects {GATE_ARITY[name]} operands, "
                f"got {len(operands)}"
            )
        qubits = tuple(resolve_qasm_qubit(path, line_no, operand, registers) for operand in operands)
        limit = nqubits if nqubits is not None else declared_qubits or None
        if limit is not None:
            validate_operands(path, line_no, name, qubits, limit)
        gates.append(Gate(name, qubits, line_no))

    if nqubits is not None and declared_qubits and declared_qubits > nqubits:
        raise ValueError(f"{path}: declares {declared_qubits} qubits, outside requested range 0..{nqubits - 1}")
    return CircuitIR(tuple(gates), "openqasm", declared_qubits or None)


def resolve_qasm_qubit(path: Path, line_no: int, operand: str, registers: Dict[str, Tuple[int, int]]) -> int:
    match = re.fullmatch(r"([A-Za-z_]\w*)\[(\d+)\]", operand)
    if not match:
        raise ValueError(f"{path}:{line_no}: expected indexed qubit operand, got '{operand}'")
    register, index_text = match.groups()
    if register not in registers:
        raise ValueError(f"{path}:{line_no}: unknown qreg '{register}'")
    offset, size = registers[register]
    index = int(index_text)
    if index < 0 or index >= size:
        raise ValueError(f"{path}:{line_no}: qubit {register}[{index}] outside qreg size {size}")
    return offset + index


def validate_operands(path: Path, line_no: int, name: str, qubits: Tuple[int, ...], nqubits: int) -> None:
    for q in qubits:
        if q < 0 or q >= nqubits:
            raise ValueError(f"{path}:{line_no}: qubit {q} outside valid range 0..{nqubits - 1}")
    if name in {"CNOT", "CZ", "SWAP"} and qubits[0] == qubits[1]:
        raise ValueError(f"{path}:{line_no}: gate {name} uses the same qubit twice")
    if name in {"TOF", "CCNOT"} and len(set(qubits)) != 3:
        raise ValueError(f"{path}:{line_no}: gate {name} needs three distinct qubits")


def circuit_stats(path: str | Path, nqubits: int) -> CircuitStats:
    ir = parse_circuit_ir(path, nqubits)
    gates = list(ir.gates)
    touched = {q for gate in gates for q in gate.qubits}
    normalized = normalize_structural_gates(gates)
    return CircuitStats(
        nqubits=nqubits,
        gates=len(gates),
        single_qubit=sum(1 for g in gates if len(g.qubits) == 1),
        multi_qubit=sum(1 for g in gates if len(g.qubits) > 1),
        entangling=sum(1 for g in gates if g.name in {"CNOT", "CZ", "TOF", "CCNOT"}),
        phase=sum(1 for g in gates if g.name in PHASE_GATES),
        touched_qubits=len(touched),
        max_qubit=max(touched) if touched else -1,
        normalized_gates=len(normalized),
        source_format=ir.source_format,
    )


def initial_basis_state(nqubits: int, basis: int) -> List[complex]:
    vec = [0j] * (2**nqubits)
    vec[basis] = 1 + 0j
    return vec


def apply_single(vec: Sequence[complex], matrix: Sequence[Sequence[complex]], target: int, nqubits: int) -> List[complex]:
    out = [0j] * len(vec)
    mask = 1 << (nqubits - 1 - target)
    # Work pairwise by looking at the target bit and its flipped partner.
    for i in range(len(vec)):
        partner = i ^ mask
        if i & mask:
            out[i] += matrix[1][0] * vec[partner] + matrix[1][1] * vec[i]
        else:
            out[i] += matrix[0][0] * vec[i] + matrix[0][1] * vec[partner]
    return [clean(x) for x in out]


def apply_cnot(vec: Sequence[complex], control: int, target: int, nqubits: int) -> List[complex]:
    out = [0j] * len(vec)
    cmask = 1 << (nqubits - 1 - control)
    tmask = 1 << (nqubits - 1 - target)
    for i, amp in enumerate(vec):
        out[i ^ tmask if i & cmask else i] += amp
    return [clean(x) for x in out]


def apply_cz(vec: Sequence[complex], control: int, target: int, nqubits: int) -> List[complex]:
    out = list(vec)
    cmask = 1 << (nqubits - 1 - control)
    tmask = 1 << (nqubits - 1 - target)
    for i, amp in enumerate(out):
        if (i & cmask) and (i & tmask):
            out[i] = clean(-amp)
    return out


def apply_swap(vec: Sequence[complex], q1: int, q2: int, nqubits: int) -> List[complex]:
    out = [0j] * len(vec)
    m1 = 1 << (nqubits - 1 - q1)
    m2 = 1 << (nqubits - 1 - q2)
    for i, amp in enumerate(vec):
        b1 = bool(i & m1)
        b2 = bool(i & m2)
        out[i ^ m1 ^ m2 if b1 != b2 else i] += amp
    return [clean(x) for x in out]


def apply_toffoli(vec: Sequence[complex], c1: int, c2: int, target: int, nqubits: int) -> List[complex]:
    out = [0j] * len(vec)
    m1 = 1 << (nqubits - 1 - c1)
    m2 = 1 << (nqubits - 1 - c2)
    mt = 1 << (nqubits - 1 - target)
    for i, amp in enumerate(vec):
        out[i ^ mt if (i & m1) and (i & m2) else i] += amp
    return [clean(x) for x in out]


def run_gates_from_basis(gates: Sequence[Gate], nqubits: int, basis: int) -> List[complex]:
    vec = initial_basis_state(nqubits, basis)
    for gate in gates:
        name, q = gate.name, gate.qubits
        if name in SINGLE_QUBIT_MATRICES:
            vec = apply_single(vec, SINGLE_QUBIT_MATRICES[name], q[0], nqubits)
        elif name == "CNOT":
            vec = apply_cnot(vec, q[0], q[1], nqubits)
        elif name == "CZ":
            vec = apply_cz(vec, q[0], q[1], nqubits)
        elif name == "SWAP":
            vec = apply_swap(vec, q[0], q[1], nqubits)
        elif name in {"TOF", "CCNOT"}:
            vec = apply_toffoli(vec, q[0], q[1], q[2], nqubits)
        else:
            raise ValueError(f"unknown gate {name}")
    return vec


def run_circuit(path: str | Path, nqubits: int) -> List[complex]:
    return run_gates_from_basis(parse_circuit(path, nqubits), nqubits, 0)


def vectors_equal(a: Sequence[complex], b: Sequence[complex]) -> bool:
    return len(a) == len(b) and all(abs(x - y) <= EPS for x, y in zip(a, b))


def phase_equal(a: Sequence[complex], b: Sequence[complex]) -> Tuple[bool, Optional[complex]]:
    if len(a) != len(b):
        return False, None
    phase = None
    # Pick phase from the first shared nonzero amplitude.
    for x, y in zip(a, b):
        if abs(x) > EPS and abs(y) > EPS:
            phase = y / x
            phase = phase / abs(phase)
            break
    if phase is None:
        # Disjoint support is not phase-equivalent unless both vectors are zero/equal.
        return (True, 1 + 0j) if vectors_equal(a, b) else (False, None)
    # All nonzero entries must obey the same phase.
    for x, y in zip(a, b):
        if abs(x) < EPS and abs(y) < EPS:
            continue
        if abs(x) < EPS or abs(y) < EPS or abs(phase * x - y) > EPS:
            return False, phase
    return True, phase


def first_difference(a: Sequence[complex], b: Sequence[complex], nqubits: int) -> Optional[Tuple[str, complex, complex]]:
    for i, (x, y) in enumerate(zip(a, b)):
        if abs(x - y) > EPS:
            return format(i, f"0{nqubits}b"), x, y
    return None


class Terminal:
    def __init__(self, value: complex, name: str):
        self.value = clean(value)
        self.name = name


ZERO = Terminal(0j, "ZERO")
ONE = Terminal(1 + 0j, "ONE")


class DDNode:
    def __init__(self, node_id: int, level: int, low, high, w0: complex, w1: complex):
        self.node_id = node_id
        self.level = level
        self.low = low
        self.high = high
        self.w0 = clean(w0)
        self.w1 = clean(w1)


class BinaryDecisionDiagram:
    """Canonical weighted binary DD used as the QMDD-style state representation."""

    def __init__(self):
        self.unique_table: Dict[Tuple, DDNode] = {}
        self.nodes: List[DDNode] = []
        self.next_id = 0

    def build(self, values: Sequence[complex], level: int = 0) -> Tuple[complex, object]:
        if len(values) == 1:
            amp = clean(values[0])
            return (0j, ZERO) if abs(amp) < EPS else (amp, ONE)
        # Split by the next binary variable/qubit axis.
        half = len(values) // 2
        low_edge, low_child = self.build(values[:half], level + 1)
        high_edge, high_child = self.build(values[half:], level + 1)
        return self._mk_node(level, low_child, high_child, low_edge, high_edge)

    def _mk_node(self, level: int, low_child, high_child, w0: complex, w1: complex):
        scale, low_child, high_child, nw0, nw1 = normalize_edges(low_child, high_child, w0, w1)
        if low_child is ZERO and high_child is ZERO and abs(nw0) < EPS and abs(nw1) < EPS:
            return scale, ZERO
        key = (level, child_key(low_child), child_key(high_child), rounded(nw0), rounded(nw1))
        if key in self.unique_table:
            # Reuse canonical subgraphs.
            return scale, self.unique_table[key]
        node = DDNode(self.next_id, level, low_child, high_child, nw0, nw1)
        self.next_id += 1
        self.unique_table[key] = node
        self.nodes.append(node)
        return scale, node


def normalize_edges(low_child, high_child, w0: complex, w1: complex):
    w0, w1 = clean(w0), clean(w1)
    if abs(w0) < EPS and abs(w1) < EPS:
        return 0j, ZERO, ZERO, 0j, 0j
    # The first nonzero outgoing edge carries the scale; children store ratios.
    scale = w0 if abs(w0) >= EPS else w1
    return clean(scale), low_child, high_child, clean(w0 / scale), clean(w1 / scale)


def child_key(child) -> Tuple:
    return ("T", child.name) if isinstance(child, Terminal) else ("N", child.node_id)


def rounded(z: complex) -> Tuple[float, float]:
    z = clean(z)
    return (round(z.real, 12), round(z.imag, 12))


def dd_stats(values: Sequence[complex]) -> DDStats:
    dd = BinaryDecisionDiagram()
    root_edge, root_child = dd.build(values)
    return DDStats(len(dd.nodes), clean(root_edge), dd_signature(root_edge, root_child))


def dd_signature(root_edge: complex, root_child) -> Tuple:
    memo: Dict[int, Tuple] = {}
    # Stable signature for tests and equality-style inspection.
    return ("E", rounded(root_edge), child_signature(root_child, memo))


def child_signature(child, memo: Dict[int, Tuple]) -> Tuple:
    if isinstance(child, Terminal):
        return ("T", child.name, rounded(child.value))
    key = id(child)
    if key not in memo:
        memo[key] = (
            "N",
            child.level,
            rounded(child.w0),
            child_signature(child.low, memo),
            rounded(child.w1),
            child_signature(child.high, memo),
        )
    return memo[key]


class TensorDecisionDiagram(BinaryDecisionDiagram):
    """TDD prototype for binary-axis tensors.

    The full unitary is represented as a rank-2n binary tensor.  This prototype
    canonicalizes tensor entries through the same weighted DD mechanism as the
    QMDD-style state path.  It is useful for final-project comparison and clear
    extension into true tensor contraction.
    """

    def build_tensor(self, values: Sequence[complex], shape: Sequence[int], axis: int = 0):
        if not shape:
            amp = clean(values[0])
            return (0j, ZERO) if abs(amp) < EPS else (amp, ONE)
        if shape[0] != 2:
            raise ValueError("TDD prototype supports binary tensor axes only")
        # Each unitary input/output bit is treated as one tensor axis.
        half = len(values) // 2
        low_edge, low_child = self.build_tensor(values[:half], shape[1:], axis + 1)
        high_edge, high_child = self.build_tensor(values[half:], shape[1:], axis + 1)
        return self._mk_node(axis, low_child, high_child, low_edge, high_edge)


def tdd_stats(values: Sequence[complex], shape: Sequence[int]) -> DDStats:
    tdd = TensorDecisionDiagram()
    root_edge, root_child = tdd.build_tensor(values, shape)
    return DDStats(len(tdd.nodes), clean(root_edge), dd_signature(root_edge, root_child))


def unitary_columns(path: str | Path, nqubits: int) -> List[List[complex]]:
    gates = parse_circuit(path, nqubits)
    return [run_gates_from_basis(gates, nqubits, basis) for basis in range(2**nqubits)]


def flatten_columns_as_matrix(columns: Sequence[Sequence[complex]]) -> List[complex]:
    if not columns:
        return []
    flat: List[complex] = []
    # Convert column simulation output into row-major matrix storage.
    for row in range(len(columns[0])):
        for col in range(len(columns)):
            flat.append(columns[col][row])
    return flat


def compare_state(file_a: str, file_b: str, nqubits: int, phase: bool = True) -> ComparisonReport:
    vec_a = run_circuit(file_a, nqubits)
    vec_b = run_circuit(file_b, nqubits)
    exact = vectors_equal(vec_a, vec_b)
    phase_ok, phase_factor = phase_equal(vec_a, vec_b) if phase else (False, None)
    return ComparisonReport(
        file_a,
        file_b,
        nqubits,
        "state",
        1,
        1,
        exact,
        phase_ok,
        phase_factor,
        nodes_a=dd_stats(vec_a).node_count,
        nodes_b=dd_stats(vec_b).node_count,
        first_output=first_difference(vec_a, vec_b, nqubits),
    )


def compare_unitary(
    file_a: str,
    file_b: str,
    nqubits: int,
    exhaustive: bool = False,
    matrix_dd: bool = False,
    tdd: bool = False,
) -> ComparisonReport:
    gates_a = parse_circuit(file_a, nqubits)
    gates_b = parse_circuit(file_b, nqubits)
    total = 2**nqubits
    exact = True
    phase_ok_all = True
    reference_phase: Optional[complex] = None
    checked = 0
    total_nodes_a = 0
    total_nodes_b = 0
    first_basis = None
    first_output = None
    columns_a: List[List[complex]] = []
    columns_b: List[List[complex]] = []
    reason = None

    for basis in range(total):
        # Full unitary check = compare every basis-output column.
        vec_a = run_gates_from_basis(gates_a, nqubits, basis)
        vec_b = run_gates_from_basis(gates_b, nqubits, basis)
        checked += 1
        if matrix_dd or tdd:
            columns_a.append(vec_a)
            columns_b.append(vec_b)
        total_nodes_a += dd_stats(vec_a).node_count
        total_nodes_b += dd_stats(vec_b).node_count
        if not vectors_equal(vec_a, vec_b):
            exact = False
        column_ok, phase_factor = phase_equal(vec_a, vec_b)
        if not column_ok:
            phase_ok_all = False
            reason = "at least one basis-output column is not phase-equivalent"
            if first_basis is None:
                first_basis = format(basis, f"0{nqubits}b")
                first_output = first_difference(vec_a, vec_b, nqubits)
            if not exhaustive:
                break
            continue
        if reference_phase is None:
            reference_phase = phase_factor
        elif abs(reference_phase - phase_factor) > EPS:
            phase_ok_all = False
            reason = "basis columns match only with inconsistent phase factors"
            if first_basis is None:
                first_basis = format(basis, f"0{nqubits}b")
            if not exhaustive:
                break

    flat_a = flatten_columns_as_matrix(columns_a)
    flat_b = flatten_columns_as_matrix(columns_b)
    return ComparisonReport(
        file_a,
        file_b,
        nqubits,
        "unitary",
        checked,
        total,
        exact,
        phase_ok_all,
        reference_phase,
        nodes_a=total_nodes_a / max(1, checked),
        nodes_b=total_nodes_b / max(1, checked),
        matrix_nodes_a=dd_stats(flat_a).node_count if matrix_dd else None,
        matrix_nodes_b=dd_stats(flat_b).node_count if matrix_dd else None,
        tdd_nodes_a=tdd_stats(flat_a, [2] * (2 * nqubits)).node_count if tdd else None,
        tdd_nodes_b=tdd_stats(flat_b, [2] * (2 * nqubits)).node_count if tdd else None,
        first_basis=first_basis,
        first_output=first_output,
        reason=reason,
    )


def normalize_structural_gates(gates: Sequence[Gate]) -> List[Gate]:
    reduced: List[Gate] = []
    for gate in gates:
        # Adjacent identical self-inverse gates cancel.
        if (
            reduced
            and gate.name in SELF_INVERSE_GATES
            and gate.name == reduced[-1].name
            and gate.qubits == reduced[-1].qubits
        ):
            reduced.pop()
            continue
        reduced.append(gate)
    return reduced


def structural_signature(file_path: str | Path, nqubits: int) -> Tuple:
    gates = parse_circuit(file_path, nqubits)
    reduced = normalize_structural_gates(gates)
    # Ignore source line numbers after validation.
    return tuple((g.name, g.qubits) for g in reduced)


def compare_structural(file_a: str, file_b: str, nqubits: int) -> bool:
    return structural_signature(file_a, nqubits) == structural_signature(file_b, nqubits)


def backend_note(backend: str) -> str:
    if backend == "python-dd":
        return "python-dd: built-in weighted DD prototype"
    raise ValueError(f"unknown backend '{backend}'")


def require_small_exact(nqubits: int, max_qubits: int) -> None:
    if nqubits > max_qubits:
        # Prevent accidental 2^n dense simulation on large circuits.
        raise SystemExit(
            f"Exact simulation refused for {nqubits} qubits. "
            f"Use --max-exact-qubits {nqubits} only if you intentionally want 2^{nqubits} work, "
            "or use the structural command for large circuits."
        )


def print_report(report: ComparisonReport) -> None:
    print(f"{report.mode.upper()} Equivalence Report")
    print("=" * 28)
    print("Circuit A:", report.circuit_a)
    print("Circuit B:", report.circuit_b)
    print("Qubits:", report.nqubits)
    print("Inputs checked:", report.checked, "of", report.total)
    if report.nodes_a is not None:
        print("Average QMDD nodes A:", round(report.nodes_a, 2))
        print("Average QMDD nodes B:", round(report.nodes_b or 0, 2))
    if report.matrix_nodes_a is not None:
        print("Full matrix QMDD nodes A:", report.matrix_nodes_a)
        print("Full matrix QMDD nodes B:", report.matrix_nodes_b)
    if report.tdd_nodes_a is not None:
        print("Full unitary TDD nodes A:", report.tdd_nodes_a)
        print("Full unitary TDD nodes B:", report.tdd_nodes_b)
    print()
    if report.exact:
        print("Result: EXACT EQUIVALENCE")
    elif report.phase_equiv:
        print("Result: EQUIVALENT UP TO GLOBAL PHASE")
        print("Global phase factor:", fmt(report.global_phase))
    else:
        print("Result: NOT EQUIVALENT")
        if report.reason:
            print("Reason:", report.reason)
        if report.first_basis:
            print("First failing input basis:", report.first_basis)
        if report.first_output:
            bits, a, b = report.first_output
            print(f"First differing output amplitude: output {bits}: A={fmt(a)}, B={fmt(b)}")


def cmd_stats(args) -> None:
    stats = circuit_stats(args.circuit, args.nqubits)
    print("Circuit Statistics")
    print("==================")
    for key, value in stats.__dict__.items():
        print(f"{key}: {value}")


def cmd_state(args) -> None:
    require_small_exact(args.nqubits, args.max_exact_qubits)
    vec = run_circuit(args.circuit, args.nqubits)
    stats = dd_stats(vec)
    nonzero = [(i, amp) for i, amp in enumerate(vec) if abs(amp) > EPS]
    print("State Simulation Report")
    print("=======================")
    print("Circuit:", args.circuit)
    print("Qubits:", args.nqubits)
    print("State amplitudes:", len(vec))
    print("Nonzero amplitudes:", len(nonzero))
    print("QMDD nodes:", stats.node_count)
    print("Compression amplitudes/nodes:", round(len(vec) / max(1, stats.node_count), 2))
    for i, amp in nonzero[: args.show]:
        print(f"  {format(i, f'0{args.nqubits}b')} -> {fmt(amp)}")
    if len(nonzero) > args.show:
        print(f"  ... {len(nonzero) - args.show} more not shown")


def cmd_compare_state(args) -> None:
    require_small_exact(args.nqubits, args.max_exact_qubits)
    print("Backend:", backend_note(args.backend))
    print_report(compare_state(args.circuit_a, args.circuit_b, args.nqubits, phase=not args.no_phase))


def cmd_compare_unitary(args) -> None:
    require_small_exact(args.nqubits, args.max_exact_qubits)
    start = time.time()
    print("Backend:", backend_note(args.backend))
    report = compare_unitary(
        args.circuit_a,
        args.circuit_b,
        args.nqubits,
        exhaustive=args.exhaustive,
        matrix_dd=args.matrix_dd,
        tdd=args.tdd,
    )
    print_report(report)
    print("Elapsed seconds:", round(time.time() - start, 6))


def cmd_structural(args) -> None:
    ok = compare_structural(args.circuit_a, args.circuit_b, args.nqubits)
    a = circuit_stats(args.circuit_a, args.nqubits)
    b = circuit_stats(args.circuit_b, args.nqubits)
    print("Structural Verification Report")
    print("==============================")
    print("Circuit A:", args.circuit_a)
    print("Circuit B:", args.circuit_b)
    print("Qubits:", args.nqubits)
    print("Gates A:", a.gates, "-> normalized", a.normalized_gates)
    print("Gates B:", b.gates, "-> normalized", b.normalized_gates)
    print()
    print("Result:", "STRUCTURALLY EQUIVALENT" if ok else "STRUCTURALLY DIFFERENT")
    print("Note: structural equivalence is conservative; exact QMDD/TDD checks are used for small circuits.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hybrid QMDD/TDD quantum circuit verification prototype")
    sub = parser.add_subparsers(dest="command", required=True)

    stats = sub.add_parser("stats", help="parse and summarize a circuit, scalable to large qubit counts")
    stats.add_argument("nqubits", type=int)
    stats.add_argument("circuit")
    stats.set_defaults(func=cmd_stats)

    state = sub.add_parser("state", help="simulate |0...0> and build a QMDD-style state DD")
    state.add_argument("nqubits", type=int)
    state.add_argument("circuit")
    state.add_argument("--show", type=int, default=32)
    state.add_argument("--max-exact-qubits", type=int, default=12)
    state.set_defaults(func=cmd_state)

    cs = sub.add_parser("compare-state", help="compare state-preparation circuits from |0...0>")
    cs.add_argument("nqubits", type=int)
    cs.add_argument("circuit_a")
    cs.add_argument("circuit_b")
    cs.add_argument("--no-phase", action="store_true")
    cs.add_argument("--backend", choices=["python-dd"], default="python-dd")
    cs.add_argument("--max-exact-qubits", type=int, default=12)
    cs.set_defaults(func=cmd_compare_state)

    cu = sub.add_parser("compare-unitary", help="exact full-unitary comparison over all basis inputs")
    cu.add_argument("nqubits", type=int)
    cu.add_argument("circuit_a")
    cu.add_argument("circuit_b")
    cu.add_argument("--exhaustive", action="store_true")
    cu.add_argument("--matrix-dd", action="store_true", help="also build a flattened full-matrix QMDD")
    cu.add_argument("--tdd", action="store_true", help="also build a full-unitary TDD")
    cu.add_argument("--backend", choices=["python-dd"], default="python-dd")
    cu.add_argument("--max-exact-qubits", type=int, default=10)
    cu.set_defaults(func=cmd_compare_unitary)

    structural = sub.add_parser("structural", help="large-qubit conservative structural comparison")
    structural.add_argument("nqubits", type=int)
    structural.add_argument("circuit_a")
    structural.add_argument("circuit_b")
    structural.set_defaults(func=cmd_structural)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
