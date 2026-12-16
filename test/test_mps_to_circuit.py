# (C) Copyright IBM 2024, 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Test MPS to circuit."""

import numpy as np
import pytest
from qiskit.quantum_info import (
    DensityMatrix,
    Statevector,
    partial_trace,
    state_fidelity,
)
from quimb.tensor import MatrixProductState, MPS_rand_state
from tenpy.algorithms import dmrg
from tenpy.models.tf_ising import TFIChain
from tenpy.networks.mps import MPS

from mps_to_circuit import mps_to_circuit
from mps_to_circuit.mps_to_circuit_exact import _mps_to_circuit_exact


def _ground_state_tfi(g: float, max_D: int) -> tuple[float, MPS, TFIChain]:
    model = TFIChain({"L": 2, "J": 1.0, "g": g, "bc_MPS": "infinite", "conserve": None})
    product_state = ["up"] * model.lat.N_sites
    psi = MPS.from_product_state(
        model.lat.mps_sites(), product_state, bc=model.lat.bc_MPS
    )
    dmrg_params = {
        "mixer": True,
        "trunc_params": {"chi_max": max_D, "svd_min": 1.0e-10},
        "max_E_err": 1.0e-10,
        "combine": True,
    }
    eng = dmrg.SingleSiteDMRGEngine(psi, model, dmrg_params)
    E, psi = eng.run()
    return E, psi, model


def _convert_to_little_endian(statevector: np.ndarray) -> np.ndarray:
    """Convert a big-endian statevector to little-endian qubit ordering.

    :param statevector: The big-endian statevector to be converted.

    :returns: The converted statevector.
    """
    num_qubits = int(np.log2(len(statevector)))
    assert 2**num_qubits == len(
        statevector
    ), "The input statevector must have a length that is a power of 2."

    statevector = statevector.reshape([2] * num_qubits)
    statevector = np.transpose(statevector, axes=range(num_qubits)[::-1])
    return statevector.flatten()


def _mps_to_statevector(mps: MatrixProductState) -> np.ndarray:
    """
    Convert a Quimb MPS to a full statevector.

    If the MPS is not normalized, the resulting statevector will not be normalized either.

    :param mps: The MPS to be converted.

    :return: A NumPy array representing the full statevector.
    """
    return _convert_to_little_endian(mps.to_dense())


# Exact method tests


@pytest.mark.parametrize("chi_max", range(1, 17))
def test_mps_to_circuit_exact_method(chi_max):
    """Test exact MPS to quantum circuit conversion function."""

    mps = MPS_rand_state(L=8, bond_dim=chi_max)
    mps.compress()
    mps.normalize()

    assert chi_max <= 2 ** (
        mps._L // 2
    ), f"chi_max={chi_max} is too large for L={mps._L}."

    expected = Statevector(_mps_to_statevector(mps))

    arrays = list(mps.arrays)

    qc = mps_to_circuit(arrays, method="exact")
    result = Statevector(qc)

    fidelity = state_fidelity(expected, result)
    assert np.isclose(fidelity, 1.0)


# Approximate method tests


@pytest.mark.parametrize("chi_max", range(1, 17))
def test_mps_to_circuit_approx_method(chi_max):
    """
    Test approximate MPS to quantum circuit conversion function.
    - The circuits should have the correct number of gates
    - The intermediate circuits should be stored in the history
    """

    mps = MPS_rand_state(L=8, bond_dim=chi_max, seed=chi_max)
    mps.compress()
    mps.normalize()

    assert chi_max <= 2 ** (
        mps._L // 2
    ), f"chi_max={chi_max} is too large for L={mps._L}."

    arrays = list(mps.arrays)

    num_layers = 5
    history = {"circuits": []}
    mps_to_circuit(arrays, method="approximate", num_layers=num_layers, history=history)

    for layer, qc in enumerate(history["circuits"], start=1):
        # The circuit after num_layers layers should have num_sites * num_layers gates.
        assert len(qc.data) == mps._L * layer

    assert len(history["circuits"]) == num_layers


def test_mps_to_circuit_approx_method_is_exact_for_chi_2():
    """
    Test approximate MPS to quantum circuit conversion function.
    - The single-layer circuit should be exact for MPS of bond dimension 2
    """

    num_sites = 8
    mps = MPS_rand_state(L=num_sites, bond_dim=2)
    mps.normalize()

    expected = Statevector(_mps_to_statevector(mps))

    arrays = list(mps.arrays)
    qc = mps_to_circuit(arrays, method="approximate", num_layers=1)
    result = Statevector(qc)
    fidelity = state_fidelity(expected, result)

    assert np.isclose(fidelity, 1.0)


# Approximate method truncation tests


@pytest.fixture
def seed_unitary_completion():
    """Make the random completion of each isometry to a unitary reproducible.

    Restore NumPy's global RNG state after the test so other tests are unaffected.
    """
    state = np.random.get_state()
    np.random.seed(0)
    yield
    np.random.set_state(state)


@pytest.fixture
def mps_arrays(seed_unitary_completion):
    """Return tensors from a fixed six-site MPS with bonds larger than two."""
    return list(MPS_rand_state(6, 4, dtype="complex128", seed=42).arrays)


@pytest.fixture
def truncation_calls(monkeypatch, seed_unitary_completion):
    """Record the options and bond dimensions from Quimb's truncation routines.

    Each gate split records the updated bond between the two sites. Each full
    compression records the largest remaining bond anywhere in the MPS.
    """
    gate_calls, compression_calls = [], []
    gate_split = MatrixProductState.gate_split
    compress = MatrixProductState.compress

    def record_gate(mps, gate, where, **options):
        result = gate_split(mps, gate, where, **options)
        gate_calls.append((options, mps.bond_size(*where)))
        return result

    def record_compression(mps, **options):
        result = compress(mps, **options)
        compression_calls.append((options, mps.max_bond()))
        return result

    monkeypatch.setattr(MatrixProductState, "gate_split", record_gate)
    monkeypatch.setattr(MatrixProductState, "compress", record_compression)
    return gate_calls, compression_calls


@pytest.mark.parametrize("name", ["gate_cutoff", "layer_cutoff"])
@pytest.mark.parametrize("value", [-0.01, 1.0, np.inf, -np.inf, np.nan])
def test_rejects_invalid_cutoffs(mps_arrays, name, value):
    """Relative cutoffs must be finite and lie in the interval [0, 1)."""
    with pytest.raises(ValueError, match=f"`{name}`"):
        mps_to_circuit(mps_arrays, method="approximate", **{name: value})


@pytest.mark.parametrize("name", ["gate_max_bond", "layer_max_bond"])
@pytest.mark.parametrize("value", [0, -1, 1.5, 2.0, "2"])
def test_rejects_invalid_bond_caps(mps_arrays, name, value):
    """Bond caps must be positive integers, not integer-valued floats or strings."""
    with pytest.raises(ValueError, match=f"`{name}`"):
        mps_to_circuit(mps_arrays, method="approximate", **{name: value})


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_default_cutoffs_use_input_precision(dtype, truncation_calls, monkeypatch):
    """Check that gate splits and both compressions use the input dtype's epsilon."""

    # Single-precision unitary completion can fail its own orthogonality checks.
    # Promote only circuit synthesis, leaving cutoff selection at input precision.
    def exact_in_double_precision(arrays, **options):
        return _mps_to_circuit_exact(
            [array.astype("complex128") for array in arrays], **options
        )

    monkeypatch.setattr(
        "mps_to_circuit.mps_to_circuit_approx._mps_to_circuit_exact",
        exact_in_double_precision,
    )
    arrays = list(MPS_rand_state(4, 4, dtype=dtype, seed=42).arrays)
    # A layer cap enables residual compression without specifying its cutoff.
    mps_to_circuit(arrays, method="approximate", num_layers=2, layer_max_bond=3)

    epsilon = np.finfo(dtype).eps
    gate_calls, compression_calls = truncation_calls
    assert gate_calls
    for options, _ in gate_calls:
        assert options == dict(
            inplace=True, cutoff=epsilon, max_bond=None, cutoff_mode="rel"
        )
    assert [options for options, _ in compression_calls] == [
        dict(form="left", max_bond=2, cutoff=epsilon, cutoff_mode="rel"),
        dict(form="left", max_bond=3, cutoff=epsilon, cutoff_mode="rel"),
    ] * 2


@pytest.mark.parametrize(
    "options, expected_cutoff",
    [
        pytest.param({}, None, id="defaults-skip"),
        pytest.param({"layer_cutoff": 0.0}, None, id="zero-without-cap-skips"),
        pytest.param({"layer_cutoff": 0.1}, 0.1, id="cutoff-without-cap"),
    ],
)
def test_layer_compression_is_optional(
    mps_arrays, truncation_calls, options, expected_cutoff
):
    """Without a bond cap, only a positive layer cutoff triggers residual compression."""
    mps_to_circuit(mps_arrays, method="approximate", num_layers=2, **options)

    _, compression_calls = truncation_calls
    epsilon = np.finfo("complex128").eps
    # The first compression builds the layer from a bond-two copy, not the residual update.
    expected = [dict(form="left", max_bond=2, cutoff=epsilon, cutoff_mode="rel")]
    if expected_cutoff is not None:
        expected.append(
            dict(
                form="left",
                max_bond=None,
                cutoff=expected_cutoff,
                cutoff_mode="rel",
            )
        )
    assert [options for options, _ in compression_calls] == expected * 2


@pytest.mark.parametrize(
    "gate_cutoff, gate_cap, layer_cutoff, layer_cap",
    [
        (0.0, None, 0.0, 3),
        (0.0, 1, 0.2, 3),
        (0.1, np.int64(3), 0.2, np.int32(2)),
    ],
)
def test_gate_and_layer_controls_are_independent(
    mps_arrays, truncation_calls, gate_cutoff, gate_cap, layer_cutoff, layer_cap
):
    """Check gate and layer truncation settings and the bond sizes each produces."""
    mps_to_circuit(
        mps_arrays,
        method="approximate",
        num_layers=2,
        gate_cutoff=gate_cutoff,
        gate_max_bond=gate_cap,
        layer_cutoff=layer_cutoff,
        layer_max_bond=layer_cap,
    )

    gate_calls, compression_calls = truncation_calls
    assert gate_calls
    for options, bond_size in gate_calls:
        assert options == dict(
            inplace=True, cutoff=gate_cutoff, max_bond=gate_cap, cutoff_mode="rel"
        )
        if gate_cap is not None:
            assert bond_size <= gate_cap

    assert len(compression_calls) == 4
    # Each layer compresses twice: first to build the circuit from a bond-two
    # copy, then to truncate the residual after applying the inverse layer.
    for options, max_bond in compression_calls[::2]:
        assert options == dict(
            form="left",
            max_bond=2,
            cutoff=np.finfo("complex128").eps,
            cutoff_mode="rel",
        )
        assert max_bond <= 2
    for options, max_bond in compression_calls[1::2]:
        assert options == dict(
            form="left", max_bond=layer_cap, cutoff=layer_cutoff, cutoff_mode="rel"
        )
        assert max_bond <= layer_cap


@pytest.mark.parametrize(
    "control, value",
    [
        ("gate_max_bond", 1),
        ("layer_max_bond", 1),
        ("gate_cutoff", 0.5),
        ("layer_cutoff", 0.5),
    ],
)
def test_residual_truncation_changes_subsequent_layers(mps_arrays, control, value):
    """Truncating the residual changes the two-layer state but not the one-layer state."""
    untruncated = {"circuits": []}
    truncated = {"circuits": []}
    for history, options in [(untruncated, {}), (truncated, {control: value})]:
        # Use the same unitary completion in both runs to isolate truncation's effect.
        np.random.seed(0)
        mps_to_circuit(
            mps_arrays,
            method="approximate",
            num_layers=2,
            history=history,
            **({"gate_cutoff": 0.0, "layer_cutoff": 0.0} | options),
        )

    # Both runs build the first layer from the same input; only the second
    # layer is built from a residual affected by the chosen truncation control.
    reference = [Statevector(circuit) for circuit in untruncated["circuits"]]
    actual = [Statevector(circuit) for circuit in truncated["circuits"]]
    assert state_fidelity(reference[0], actual[0]) == pytest.approx(1.0)
    assert state_fidelity(reference[1], actual[1]) < 0.999


@pytest.mark.parametrize("chi_max", range(1, 9))
def test_imps_to_circuit_produces_circuit_with_correct_number_of_qubits(chi_max):
    """Ensure the quantum circuit has the expected number of qubits."""
    psi = _ground_state_tfi(g=1.2, max_D=chi_max)[1]
    A = psi.get_B(0, form="A").itranspose(["vL", "p", "vR"]).to_ndarray()
    for num_sites in range(1, 4):
        qc = mps_to_circuit(
            A, method="infinite_exact", shape="lpr", num_sites=num_sites
        )
        expected_num_qubits = num_sites + 2 * np.ceil(np.log2(chi_max))
        np.testing.assert_equal(qc.num_qubits, expected_num_qubits)


@pytest.mark.parametrize("chi_max", range(1, 9))
def test_imps_to_circuit_gives_correct_single_qubit_rdms(chi_max):
    """Verify that the reduced density matrices (RDMs) of the physical sites in the quantum circuit
    match those of the original MPS.
    """
    psi = _ground_state_tfi(g=1.2, max_D=chi_max)[1]
    A = psi.get_B(0, form="A").itranspose(["vL", "p", "vR"]).to_ndarray()
    mps_rdm = DensityMatrix(psi.get_rho_segment([0]).to_ndarray())
    support = int(np.ceil(np.log2(chi_max)))
    for num_sites in range(1, 4):
        qc = mps_to_circuit(
            A, method="infinite_exact", shape="lpr", num_sites=num_sites
        )
        sv = Statevector(qc)

        # For each physical (non-support) site, calculate its RDM
        for site in range(support, qc.num_qubits - support):
            qubits_to_trace = list(range(qc.num_qubits))
            qubits_to_trace.remove(site)
            circuit_rdm = partial_trace(sv, qubits_to_trace)
            fidelity = state_fidelity(mps_rdm, circuit_rdm)
            np.testing.assert_almost_equal(fidelity, 1)
