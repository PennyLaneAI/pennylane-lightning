// Copyright 2026 Xanadu Quantum Technologies Inc.

// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at

//     http://www.apache.org/licenses/LICENSE-2.0

// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/**
 * @file NativeTableauKernels.hpp
 * Internal Kokkos kernel launches for NativeTableau.
 *
 * Keep extended lambdas in namespace-scope functions. NVCC rejects them in
 * private or protected member functions. NativeTableau owns the state and
 * handles validation, measurement decisions, and random-number generation.
 *
 * PauliRows has shallow constness. Read-only inputs are captured through
 * const-data Views or pointers; the host helpers still rely on their input
 * contract. These Views share storage and do not add synchronization.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include <Kokkos_Core.hpp>

#include "PauliKernels.hpp"
#include "PauliRows.hpp"

namespace Pennylane::LightningCliffish::Tableau::Kernels {

using Word = Pauli::Word;

template <class ExecSpace> using Rows = Pauli::PauliRows<ExecSpace>;
template <class ExecSpace>
using Flags = Kokkos::View<bool *, typename Rows<ExecSpace>::MemorySpace>;
template <class ExecSpace>
using ConstWordsView = typename Rows<ExecSpace>::WordsView::const_type;
template <class ExecSpace>
using ConstPhasesView = typename Rows<ExecSpace>::PhasesView::const_type;
template <class ExecSpace>
using ConstFlags = typename Flags<ExecSpace>::const_type;
template <class ExecSpace> using Policy = Kokkos::RangePolicy<ExecSpace>;

/// Initialize new destabilizer/stabilizer pairs to X_i/Z_i.
template <class ExecSpace>
void initializeRows(Rows<ExecSpace> &rows, std::size_t first) {
    const std::size_t num_qubits = rows.numQubits();
    auto x = rows.x();
    auto z = rows.z();
    Kokkos::parallel_for(
        "NativeTableau::initializeRows", Policy<ExecSpace>(first, num_qubits),
        KOKKOS_LAMBDA(std::size_t i) {
            const Word bit = Word{1} << (i % Pauli::word_bits);
            x(i, i / Pauli::word_bits) = bit;
            z(num_qubits + i, i / Pauli::word_bits) = bit;
        });
}

/// Flag rows that anticommute with the loaded Pauli word.
template <class ExecSpace>
[[nodiscard]] auto anticommutingWithOp(const Rows<ExecSpace> &rows,
                                       const Rows<ExecSpace> &op,
                                       std::size_t first, std::size_t count)
    -> Flags<ExecSpace> {
    const Word *x = rows.x().data();
    const Word *z = rows.z().data();
    const Word *op_x = op.x().data();
    const Word *op_z = op.z().data();
    const std::size_t stride = rows.x().stride(0);
    const std::size_t num_words = rows.numWords();

    Flags<ExecSpace> flags("tableau_flags", count);
    Kokkos::parallel_for(
        "NativeTableau::anticommutingWithOp", Policy<ExecSpace>(0, count),
        KOKKOS_LAMBDA(std::size_t i) {
            const std::size_t row = first + i;
            flags(i) = Pauli::anticommutes(x + row * stride, z + row * stride,
                                           op_x, op_z, num_words);
        });
    return flags;
}

/// Phase of the stabilizer product selected by the destabilizer flags.
template <class ExecSpace>
[[nodiscard]] auto
stabilizerProductPhaseExponent(const Rows<ExecSpace> &rows,
                               const Flags<ExecSpace> &input_flags)
    -> std::uint8_t {
    const std::size_t num_qubits = rows.numQubits();
    const ConstWordsView<ExecSpace> x = rows.x();
    const ConstWordsView<ExecSpace> z = rows.z();
    const ConstPhasesView<ExecSpace> phase_exponent = rows.phaseExponent();
    const ConstFlags<ExecSpace> flags = input_flags;

    int count = 0;
    Kokkos::parallel_reduce(
        "NativeTableau::stabilizerProductWords",
        Policy<ExecSpace>(0, rows.numWords()),
        KOKKOS_LAMBDA(std::size_t w, int &local_count) {
            Word acc_x = 0;
            Word acc_z = 0;
            for (std::size_t i = 0; i < num_qubits; i++) {
                if (flags(i)) {
                    local_count += Pauli::productPhaseWord(
                        acc_x, acc_z, x(num_qubits + i, w),
                        z(num_qubits + i, w));
                    acc_x ^= x(num_qubits + i, w);
                    acc_z ^= z(num_qubits + i, w);
                }
            }
        },
        count);

    int phases = 0;
    Kokkos::parallel_reduce(
        "NativeTableau::stabilizerProductPhases",
        Policy<ExecSpace>(0, num_qubits),
        KOKKOS_LAMBDA(std::size_t i, int &local_phases) {
            if (flags(i)) {
                local_phases += phase_exponent(num_qubits + i);
            }
        },
        phases);

    return Pauli::phaseExponentMod4(count + phases);
}

/// Apply a validated Clifford rotation to all tableau generators.
/// The tableau and loaded op must have disjoint storage.
template <class ExecSpace>
void applyRotation(Rows<ExecSpace> &rows, const Rows<ExecSpace> &op,
                   std::uint8_t quarter_turns) {
    Word *x = rows.x().data();
    Word *z = rows.z().data();
    auto phase_exponent = rows.phaseExponent();
    const Word *op_x = op.x().data();
    const Word *op_z = op.z().data();
    const ConstPhasesView<ExecSpace> op_phase_exponent = op.phaseExponent();
    const std::size_t stride = rows.x().stride(0);
    const std::size_t num_words = rows.numWords();

    // A row R that anticommutes with P maps to -R for a half turn, and to
    // -/+ i P R for one or three quarter turns.
    const int turn_phase_exponent = (quarter_turns == 1) ? 3 : 1;
    Kokkos::parallel_for(
        "NativeTableau::applyRotation", Policy<ExecSpace>(0, rows.numRows()),
        KOKKOS_LAMBDA(std::size_t row) {
            Word *row_x = x + row * stride;
            Word *row_z = z + row * stride;
            if (!Pauli::anticommutes(row_x, row_z, op_x, op_z, num_words)) {
                return;
            }
            if (quarter_turns == 2) {
                phase_exponent(row) =
                    Pauli::phaseExponentMod4(phase_exponent(row) + 2);
                return;
            }
            int count = 0;
            for (std::size_t w = 0; w < num_words; w++) {
                count += Pauli::productPhaseWord(op_x[w], op_z[w], row_x[w],
                                                 row_z[w]);
                row_x[w] ^= op_x[w];
                row_z[w] ^= op_z[w];
            }
            phase_exponent(row) = Pauli::phaseExponentMod4(
                phase_exponent(row) + op_phase_exponent(0) + count +
                turn_phase_exponent);
        });
}

/// Find the first anticommuting stabilizer, or the reduction sentinel.
template <class ExecSpace>
[[nodiscard]] auto measurementPivot(const Flags<ExecSpace> &input_flags)
    -> std::size_t {
    const std::size_t num_qubits = input_flags.extent(0);
    const ConstFlags<ExecSpace> stabilizer_flags = input_flags;
    std::size_t pivot = std::numeric_limits<std::size_t>::max();
    Kokkos::parallel_reduce(
        "NativeTableau::measurementPivot", Policy<ExecSpace>(0, num_qubits),
        KOKKOS_LAMBDA(std::size_t i, std::size_t &local_pivot) {
            if (stabilizer_flags(i) && i < local_pivot) {
                local_pivot = i;
            }
        },
        Kokkos::Min<std::size_t>(pivot));
    return pivot;
}

/// Update a random-branch measurement using the already chosen outcome.
/// The tableau and loaded op must have disjoint storage.
template <class ExecSpace>
void updateMeasurementRows(Rows<ExecSpace> &rows, const Rows<ExecSpace> &op,
                           std::size_t pivot, bool outcome) {
    const std::size_t num_qubits = rows.numQubits();
    Word *x = rows.x().data();
    Word *z = rows.z().data();
    auto phase_exponent = rows.phaseExponent();
    const Word *op_x = op.x().data();
    const Word *op_z = op.z().data();
    const ConstPhasesView<ExecSpace> op_phase_exponent = op.phaseExponent();
    const std::size_t stride = rows.x().stride(0);
    const std::size_t num_words = rows.numWords();
    const std::size_t pivot_row = num_qubits + pivot;

    // Multiply every other anticommuting row by the pivot stabilizer.
    Kokkos::parallel_for(
        "NativeTableau::measurementRows", Policy<ExecSpace>(0, rows.numRows()),
        KOKKOS_LAMBDA(std::size_t row) {
            if (row == pivot_row) {
                return;
            }
            Word *row_x = x + row * stride;
            Word *row_z = z + row * stride;
            if (!Pauli::anticommutes(row_x, row_z, op_x, op_z, num_words)) {
                return;
            }
            const int count =
                Pauli::multiplyInPlace(row_x, row_z, x + pivot_row * stride,
                                       z + pivot_row * stride, num_words);
            phase_exponent(row) = Pauli::phaseExponentMod4(
                phase_exponent(row) + phase_exponent(pivot_row) + count);
        });

    // The pivot stabilizer becomes its destabilizer, and the measured
    // word, with the outcome's sign, becomes the stabilizer.
    const int outcome_phase_exponent = outcome ? 2 : 0;
    Kokkos::parallel_for(
        "NativeTableau::measurementPivotRows", Policy<ExecSpace>(0, num_words),
        KOKKOS_LAMBDA(std::size_t w) {
            x[pivot * stride + w] = x[pivot_row * stride + w];
            z[pivot * stride + w] = z[pivot_row * stride + w];
            x[pivot_row * stride + w] = op_x[w];
            z[pivot_row * stride + w] = op_z[w];
            if (w == 0) {
                phase_exponent(pivot) = phase_exponent(pivot_row);
                phase_exponent(pivot_row) = Pauli::phaseExponentMod4(
                    op_phase_exponent(0) + outcome_phase_exponent);
            }
        });
    // A zero-word tableau has no word to carry the phase update.
    if (num_words == 0) {
        Kokkos::parallel_for(
            "NativeTableau::measurementPivotPhases", Policy<ExecSpace>(0, 1),
            KOKKOS_LAMBDA(std::size_t) {
                phase_exponent(pivot) = phase_exponent(pivot_row);
                phase_exponent(pivot_row) = Pauli::phaseExponentMod4(
                    op_phase_exponent(0) + outcome_phase_exponent);
            });
    }
}

/// Copy existing generators into an enlarged, zero-initialized tableau.
template <class ExecSpace>
void copyRowsForGrowth(const Rows<ExecSpace> &rows, Rows<ExecSpace> &next) {
    const std::size_t old_num_qubits = rows.numQubits();
    const std::size_t count = next.numQubits() - old_num_qubits;
    const ConstWordsView<ExecSpace> old_x = rows.x();
    const ConstWordsView<ExecSpace> old_z = rows.z();
    const ConstPhasesView<ExecSpace> old_phase_exponent = rows.phaseExponent();
    auto new_x = next.x();
    auto new_z = next.z();
    auto new_phase_exponent = next.phaseExponent();
    const std::size_t old_num_words = rows.numWords();
    Kokkos::parallel_for(
        "NativeTableau::addQubits", Policy<ExecSpace>(0, 2 * old_num_qubits),
        KOKKOS_LAMBDA(std::size_t row) {
            const std::size_t new_row =
                (row < old_num_qubits) ? row : row + count;
            for (std::size_t w = 0; w < old_num_words; w++) {
                new_x(new_row, w) = old_x(row, w);
                new_z(new_row, w) = old_z(row, w);
            }
            new_phase_exponent(new_row) = old_phase_exponent(row);
        });
}

/// Count anticommuting stabilizers for an expectation value.
template <class ExecSpace>
[[nodiscard]] auto countAnticommuting(const Flags<ExecSpace> &input_flags)
    -> int {
    const std::size_t num_qubits = input_flags.extent(0);
    const ConstFlags<ExecSpace> stabilizer_flags = input_flags;
    int anticommuting = 0;
    Kokkos::parallel_reduce(
        "NativeTableau::expectation", Policy<ExecSpace>(0, num_qubits),
        KOKKOS_LAMBDA(std::size_t i, int &local) {
            local += stabilizer_flags(i) ? 1 : 0;
        },
        anticommuting);
    return anticommuting;
}

/// Phase of the generator product selected when pulling a Pauli back.
template <class ExecSpace>
[[nodiscard]] auto
pullBackProductPhaseExponent(const Rows<ExecSpace> &rows,
                             const Flags<ExecSpace> &input_destabilizer_flags,
                             const Flags<ExecSpace> &input_stabilizer_flags)
    -> std::uint8_t {
    const std::size_t num_qubits = rows.numQubits();
    const ConstWordsView<ExecSpace> x = rows.x();
    const ConstWordsView<ExecSpace> z = rows.z();
    const ConstPhasesView<ExecSpace> phase_exponent = rows.phaseExponent();
    const ConstFlags<ExecSpace> destabilizer_flags = input_destabilizer_flags;
    const ConstFlags<ExecSpace> stabilizer_flags = input_stabilizer_flags;

    int count = 0;
    Kokkos::parallel_reduce(
        "NativeTableau::pullBackWords", Policy<ExecSpace>(0, rows.numWords()),
        KOKKOS_LAMBDA(std::size_t w, int &local_count) {
            Word acc_x = 0;
            Word acc_z = 0;
            for (std::size_t i = 0; i < num_qubits; i++) {
                if (stabilizer_flags(i)) {
                    local_count +=
                        Pauli::productPhaseWord(acc_x, acc_z, x(i, w), z(i, w));
                    acc_x ^= x(i, w);
                    acc_z ^= z(i, w);
                }
                if (destabilizer_flags(i)) {
                    local_count += Pauli::productPhaseWord(
                        acc_x, acc_z, x(num_qubits + i, w),
                        z(num_qubits + i, w));
                    acc_x ^= x(num_qubits + i, w);
                    acc_z ^= z(num_qubits + i, w);
                }
            }
        },
        count);

    int phases = 0;
    Kokkos::parallel_reduce(
        "NativeTableau::pullBackPhases", Policy<ExecSpace>(0, num_qubits),
        KOKKOS_LAMBDA(std::size_t i, int &local_phases) {
            local_phases += stabilizer_flags(i) ? phase_exponent(i) : 0;
            local_phases +=
                destabilizer_flags(i) ? phase_exponent(num_qubits + i) : 0;
        },
        phases);
    return Pauli::phaseExponentMod4(count + phases);
}

} // namespace Pennylane::LightningCliffish::Tableau::Kernels
