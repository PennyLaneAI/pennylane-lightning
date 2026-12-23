# Copyright 2025 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for StateVector classes in nanobind-based modules."""

import copy
import pickle

import numpy as np
import pytest
from conftest import device_name, supported_devices

if device_name not in supported_devices:
    pytest.skip(
        "Skipping tests for binaries other than one of {supported_devices}.",
        allow_module_level=True,
    )


class TestStateVectorNB:
    """Tests for StateVectorC64 and StateVectorC128 classes in nanobind-based modules."""

    @pytest.fixture
    def get_statevector_class_and_precision(self, precision, current_module):
        """Get StateVectorC64/128 class from module based on precision."""
        module = current_module

        def _get_class():
            class_name = f"StateVectorC{precision}"
            if hasattr(module, class_name):
                return getattr(module, class_name)
            pytest.skip(f"Class {class_name} not available in module")

        dtype = np.complex128 if precision == "128" else np.complex64

        return _get_class(), dtype

    def test_statevector_initialization(self, get_statevector_class_and_precision):
        """Test initialization of StateVectorC64/128 classes."""
        StateVectorClass, dtype = get_statevector_class_and_precision

        # Check if it has getState method
        if not hasattr(StateVectorClass, "getState"):
            pytest.skip("getState method not available in this backend")

        # Test initialization with number of qubits
        num_qubits = 3

        # Initialize with number of qubits - this should already be in |0⟩ state
        sv = StateVectorClass(num_qubits)

        # Check that the size is correct
        assert sv.size() == 2**num_qubits

        # Verify the state is |0⟩
        result = np.zeros(2**num_qubits, dtype=dtype)
        sv.getState(result)

        # Expected: |0⟩ state
        expected = np.zeros(2**num_qubits, dtype=dtype)
        expected[0] = 1.0

        np.testing.assert_allclose(result, expected)

    @pytest.mark.skipif(
        device_name != "lightning.gpu",
        reason="Constructing StateVector from an array is only bound for lightning.gpu.",
    )
    def test_statevector_from_array(self, get_statevector_class_and_precision):
        """Test initializing StateVectorC64/128 directly from a state array."""
        StateVectorClass, dtype = get_statevector_class_and_precision
        state = np.array([0.5, 0.5j, -0.5, -0.5j], dtype=dtype)
        result = np.zeros_like(state)

        sv = StateVectorClass(state)
        sv.getState(result)
        np.testing.assert_allclose(result, state)

    @pytest.mark.skipif(
        device_name != "lightning.qubit",
        reason="Native state-vector copying is only implemented for lightning.qubit.",
    )
    @pytest.mark.parametrize("copy_fn", [copy.copy, copy.deepcopy])
    def test_statevector_copy(self, get_statevector_class_and_precision, copy_fn):
        """Test that copied state vectors preserve state and own independent memory."""
        StateVectorClass, dtype = get_statevector_class_and_precision
        state = np.array([0.0, 1.0], dtype=dtype)
        statevector = StateVectorClass(1)
        statevector.updateData(state)

        copied_statevector = copy_fn(statevector)
        statevector.resetStateVector()

        result = np.zeros_like(state)
        copied_statevector.getState(result)
        np.testing.assert_allclose(result, state)

    @pytest.mark.skipif(
        device_name != "lightning.qubit",
        reason="Native state-vector pickling is only implemented for lightning.qubit.",
    )
    def test_statevector_pickle(self, get_statevector_class_and_precision):
        """Test that pickled state vectors preserve their state."""
        StateVectorClass, dtype = get_statevector_class_and_precision
        state = np.array([0.0, 1.0], dtype=dtype)
        statevector = StateVectorClass(1)
        statevector.updateData(state)

        serialized_state = statevector.__getstate__()
        assert isinstance(serialized_state, bytes)
        assert len(serialized_state) == state.nbytes

        restored_statevector = pickle.loads(pickle.dumps(statevector))

        result = np.zeros_like(state)
        restored_statevector.getState(result)
        np.testing.assert_allclose(result, state)

    def test_statevector_gate_operations(self, get_statevector_class_and_precision):
        """Test gate operations on StateVectorC64/128 classes."""
        StateVectorClass, _ = get_statevector_class_and_precision

        num_qubits = 2
        # Initialize with number of qubits - already in |0⟩ state
        sv = StateVectorClass(num_qubits)

        # Apply various gates - we can't check the state directly yet,
        # but we can verify the operations don't raise exceptions
        sv.PauliX([0], False, [])
        sv.Hadamard([0], True, [])
        sv.Hadamard([1], False, [])
        sv.CNOT([0, 1], True, [])

        # If we get here without exceptions, the test passes
        assert True

    def test_statevector_parametric_gates(self, get_statevector_class_and_precision):
        """Test parametric gates on StateVectorC64/128 classes."""
        StateVectorClass, _ = get_statevector_class_and_precision

        num_qubits = 1
        # Initialize with number of qubits - already in |0⟩ state
        sv = StateVectorClass(num_qubits)

        # Apply parametric gates - we can't check the state directly yet,
        # but we can verify the operations don't raise exceptions
        sv.RX([0], False, [np.pi / 2])
        sv.RY([0], False, [np.pi])
        sv.RZ([0], False, [np.pi / 2])

        # If we get here without exceptions, the test passes
        assert True

    def test_statevector_matrix_application(self, get_statevector_class_and_precision):
        """Test matrix application on StateVectorC64/128 classes."""
        StateVectorClass, dtype = get_statevector_class_and_precision

        # Check if it has getState method
        if not hasattr(StateVectorClass, "getState"):
            pytest.skip("getState method not available in this backend")

        num_qubits = 1
        # Initialize with number of qubits - already in |0⟩ state
        sv = StateVectorClass(num_qubits)

        # Get the result
        result = np.zeros(2**num_qubits, dtype=dtype)
        sv.getState(result)

        # Apply a matrix to the state vector
        matrix = np.array([[0, 1], [1, 0]], dtype=dtype)  # X gate
        sv.applyMatrix(matrix, [0], False)

        # Get the result
        result = np.zeros(2**num_qubits, dtype=dtype)
        sv.getState(result)

        # Expected: |1⟩ state
        expected = np.zeros(2**num_qubits, dtype=dtype)
        expected[1] = 1.0

        # Assert the result matches the expected state
        np.testing.assert_allclose(result, expected)

    def test_statevector_reset(self, get_statevector_class_and_precision):
        """Test resetStateVector method on StateVectorC64/128 classes."""
        StateVectorClass, dtype = get_statevector_class_and_precision

        # Check if it has getState method
        if not hasattr(StateVectorClass, "getState"):
            pytest.skip("getState method not available in this backend")

        num_qubits = 2
        # Initialize with number of qubits - already in |0⟩ state
        sv = StateVectorClass(num_qubits)

        # Apply some operations to change the state
        sv.PauliX([0], False, [])

        # Reset the state vector
        sv.resetStateVector()

        # Get the result
        result = np.zeros(2**num_qubits, dtype=dtype)
        sv.getState(result)

        # Expected: |00⟩ state
        expected = np.zeros(2**num_qubits, dtype=dtype)
        expected[0] = 1.0

        assert np.allclose(result, expected)

    def test_statevector_set_basis_state(self, get_statevector_class_and_precision):
        """Test setBasisState method on StateVectorC64/128 classes."""
        StateVectorClass, dtype = get_statevector_class_and_precision

        # Check if it has getState method
        if not hasattr(StateVectorClass, "getState"):
            pytest.skip("getState method not available in this backend")

        num_qubits = 3
        # Initialize with number of qubits
        sv = StateVectorClass(num_qubits)

        # Set to basis state |101⟩
        sv.setBasisState([1, 0, 1], [0, 1, 2])

        # Get the result
        result = np.zeros(2**num_qubits, dtype=dtype)
        sv.getState(result)

        # Expected: |101⟩ state (index 5)
        expected = np.zeros(2**num_qubits, dtype=dtype)
        expected[5] = 1.0

        assert np.allclose(result, expected)

        # Test with different wire ordering
        sv.resetStateVector()
        # Set to basis state |110⟩ using different wire order
        sv.setBasisState([1, 1, 0], [2, 1, 0])

        # Get the result
        result = np.zeros(2**num_qubits, dtype=dtype)
        sv.getState(result)

        # Expected: |011⟩ state (index 3)
        expected = np.zeros(2**num_qubits, dtype=dtype)
        expected[3] = 1.0

        assert np.allclose(result, expected)

    def test_statevector_set_state_vector(self, get_statevector_class_and_precision):
        """Test setStateVector method on StateVectorC64/128 classes."""
        StateVectorClass, dtype = get_statevector_class_and_precision

        # Check if it has the getState method.
        if not hasattr(StateVectorClass, "getState"):
            pytest.skip("getState method not available in this backend")

        num_qubits = 2
        # Initialize with number of qubits
        sv = StateVectorClass(num_qubits)

        # Create a superposition state for a single qubit
        superposition = np.array([1.0 / np.sqrt(2), 1.0 / np.sqrt(2)], dtype=dtype)

        # Set qubit 0 to the superposition state
        sv.setStateVector(superposition, [0])

        # Get the result
        result = np.zeros(2**num_qubits, dtype=dtype)
        sv.getState(result)

        # Expected: (|00⟩ + |10⟩)/√2
        expected = np.zeros(2**num_qubits, dtype=dtype)
        expected[0] = 1.0 / np.sqrt(2)
        expected[2] = 1.0 / np.sqrt(2)

        assert np.allclose(result, expected)

        # Reset and try with qubit 1
        sv.resetStateVector()

        # Set qubit 1 to the superposition state
        sv.setStateVector(superposition, [1])

        # Get the result
        result = np.zeros(2**num_qubits, dtype=dtype)
        sv.getState(result)

        # Expected: (|00⟩ + |01⟩)/√2
        expected = np.zeros(2**num_qubits, dtype=dtype)
        expected[0] = 1.0 / np.sqrt(2)
        expected[1] = 1.0 / np.sqrt(2)

        assert np.allclose(result, expected)

    def test_statevector_len_and_size(self, get_statevector_class_and_precision):
        """Test __len__ and size methods on StateVectorC64/128 classes."""
        StateVectorClass, dtype = get_statevector_class_and_precision

        # Test with different numbers of qubits
        for num_qubits in range(1, 5):
            sv = StateVectorClass(num_qubits)

            # Check that len() and size() return the correct value
            expected_size = 2**num_qubits
            assert len(sv) == expected_size
            assert sv.size() == expected_size

    @pytest.mark.skipif(
        device_name != "lightning.qubit" and device_name != "lightning.gpu",
        reason="Skipping tests for binaries other than lightning_qubit and lightning_gpu.",
    )
    def test_statevector_update_data_nontrivial(self, get_statevector_class_and_precision):
        """Test updateData method with non-trivial state vectors."""
        StateVectorClass, dtype = get_statevector_class_and_precision

        # Check if it has getState and updateData methods
        if not hasattr(StateVectorClass, "getState"):
            pytest.skip("getState method not available in this backend")
        if not hasattr(StateVectorClass, "updateData"):
            pytest.skip("updateData method not available in this backend")

        num_qubits = 2
        # Initialize with number of qubits
        sv = StateVectorClass(num_qubits)

        # Create a non-trivial state vector
        state_data = np.array([1, 2, 3, 4], dtype=dtype) / np.sqrt(30)
        sv.updateData(state_data)

        # Get the result
        result = np.zeros(2**num_qubits, dtype=dtype)
        sv.getState(result)

        assert np.allclose(result, state_data)

    def test_statevector_with_aligned_array(
        self, get_statevector_class_and_precision, current_module
    ):
        """Test StateVector with aligned array."""
        StateVectorClass, dtype = get_statevector_class_and_precision

        # Check if it has getState and updateData methods
        if not hasattr(StateVectorClass, "getState"):
            pytest.skip("getState method not available in this backend")
        if not hasattr(StateVectorClass, "updateData"):
            pytest.skip("updateData method not available in this backend")

        # Create a state vector
        num_qubits = 2
        sv = StateVectorClass(num_qubits)

        # Create an aligned array
        capsule = current_module.allocate_aligned_array(2**num_qubits, np.dtype(dtype), True)

        # Convert the capsule to a numpy array using numpy's array interface
        arr = np.asarray(capsule, dtype=dtype)

        # Set the first element to 1.0 to create a valid state
        arr[0] = 1.0

        # Update the state vector with the aligned array
        sv.updateData(arr)

        # Check that the state is correct
        result = np.zeros(2**num_qubits, dtype=dtype)
        sv.getState(result)

        expected = np.zeros(2**num_qubits, dtype=dtype)
        expected[0] = 1.0
        assert np.allclose(result, expected)
