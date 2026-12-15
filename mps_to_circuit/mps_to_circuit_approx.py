# (C) Copyright IBM 2024, 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Approximate MPS to circuit mapping function."""

import numpy as np
from qiskit import QuantumCircuit

from .mps_to_circuit_exact import _mps_to_circuit_exact
from .utils import _prepare_mps


def _mps_to_circuit_approx(
    mps: list[np.ndarray],
    *,
    shape: str = "lrp",
    num_layers: int = 1,
    gate_cutoff: float | None = None,
    gate_max_bond: int | None = None,
    layer_cutoff: float | None = None,
    layer_max_bond: int | None = None,
    history: dict | None = None,
) -> QuantumCircuit:
    """Convert a matrix product state to a quantum circuit.

    Approximately convert a generic matrix product state (MPS) with arbitrary bond dimensions to a
    Qiskit quantum circuit. See Section III of "Encoding of matrix product states into quantum
    circuits of one- and two-qubit gates", S J Ran, Phys. Rev. A, 2020.

    The truncation controls below apply to the residual MPS. Each circuit layer is still constructed
    from a separate bond-dimension-two approximation, using a relative cutoff at machine precision.

    :param mps: A matrix product state (MPS) representation of a quantum state.
    :param shape: The ordering of the dimensions of each MPS tensor. 'left', 'right', 'physical' by
        default.
    :param num_layers: The number of layers to add to the circuit.
    :param gate_cutoff: Relative singular-value threshold for each inverse two-qubit gate. Retain
        singular values greater than `gate_cutoff` times the largest singular value. `None` uses
        machine epsilon for the input MPS dtype; `0.0` disables threshold truncation.
    :param gate_max_bond: Maximum bond dimension after each inverse two-qubit gate. `None` imposes
        no cap. A cap can discard additional singular values beyond those removed by the cutoff.
    :param layer_cutoff: Relative singular-value threshold for compression after each layer.
        `None` uses machine epsilon when `layer_max_bond` is set; a positive value enables layer
        compression even without a bond cap. `0.0` disables threshold truncation.
    :param layer_max_bond: Maximum residual bond dimension after each layer. `None` imposes no cap.
        Layer compression is skipped unless a cap or a positive `layer_cutoff` is supplied.
    :param history: Dictionary to store intermediate data from algorithm.

    :return: A quantum circuit consisting of `num_layers` of two-qubit isometries that approximately
        represents the input MPS.
    """
    for name, cutoff in (("gate_cutoff", gate_cutoff), ("layer_cutoff", layer_cutoff)):
        if cutoff is not None and not 0.0 <= cutoff < 1.0:
            raise ValueError(f"`{name}` must be in [0, 1), or None.")
    for name, max_bond in (
        ("gate_max_bond", gate_max_bond),
        ("layer_max_bond", layer_max_bond),
    ):
        if max_bond is not None and (
            not isinstance(max_bond, (int, np.integer)) or max_bond < 1
        ):
            raise ValueError(f"`{name}` must be a positive integer, or None.")

    compress_layer = layer_max_bond is not None or (
        layer_cutoff is not None and layer_cutoff > 0.0
    )

    # Prepare Quimb MPS and resolve numerical tolerances from the input precision.
    _mps = _prepare_mps(mps, shape)
    disentangled_mps = _mps.copy(deep=True)
    numerical_cutoff = np.finfo(_mps.dtype).eps
    if gate_cutoff is None:
        gate_cutoff = numerical_cutoff
    if layer_cutoff is None:
        layer_cutoff = numerical_cutoff

    final_circuit = None

    layer = 0
    while layer < num_layers:
        # Compress the MPS from the previous layer to a maximum bond dimension of 2,
        # |ψ_k> -> |ψ'_k>.
        compressed_mps = disentangled_mps.copy(deep=True)
        compressed_mps.compress(
            form="left", max_bond=2, cutoff=numerical_cutoff, cutoff_mode="rel"
        )
        compressed_mps.normalize()

        # Find the unitary U_k such that |ψ'_k> = U_k @ |0>.
        circuit = _mps_to_circuit_exact(list(compressed_mps.arrays), shape="lrp")

        unitaries = [instruction.operation.to_matrix() for instruction in circuit.data]

        # inv(U_k) @ ... @ inv(U_1) @ inv(U_0) @ |0>.
        final_circuit = (
            circuit.compose(final_circuit) if final_circuit is not None else circuit
        )

        if history is not None:
            history["circuits"].append(final_circuit)

        # Apply the inverse of U_k to disentangle |ψ_k>,
        # |ψ_(k+1)> = inv(U_k) @ |ψ_k>.
        for i, _ in enumerate(unitaries):
            inverse = unitaries[-(i + 1)].conj().T
            if inverse.shape[0] == 4:
                disentangled_mps.gate_split(
                    inverse,
                    (i - 1, i),
                    inplace=True,
                    cutoff=gate_cutoff,
                    max_bond=gate_max_bond,
                    cutoff_mode="rel",
                )
            else:
                disentangled_mps.gate(inverse, (i), inplace=True, contract=True)

        if compress_layer:
            # Optionally truncate the residual after a complete inverse layer.
            disentangled_mps.compress(
                form="left",
                max_bond=layer_max_bond,
                cutoff=layer_cutoff,
                cutoff_mode="rel",
            )

        layer += 1

    # Return final circuit.
    return final_circuit
