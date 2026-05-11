# 32-qubit large structural fixture.
# Every adjacent self-inverse pair cancels, so the normalized circuit is empty.
H 0
H 0
X 5
X 5
CNOT 1 31
CNOT 1 31
SWAP 2 30
SWAP 2 30
TOF 3 4 29
TOF 3 4 29
CZ 7 28
CZ 7 28
