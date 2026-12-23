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
 * @file NativeTableau.hpp
 * The native tableau engine: an Aaronson-Gottesman tableau with
 * destabilizers, on Kokkos.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>

#include "AffineSubspace.hpp"
#include "Error.hpp"
#include "NativeTableauKernels.hpp"
#include "PauliKernels.hpp"
#include "PauliRows.hpp"
#include "PauliWord.hpp"
#include "TableauEngine.hpp"

namespace Pennylane::LightningCliffish::Tableau {

/**
 * @brief Aaronson-Gottesman tableau with destabilizers.
 *
 * For a state C|0...0>, row i is the destabilizer C X_i C^† and row n + i is
 * the stabilizer C Z_i C^†, each with its sign. Rows are generator-major and
 * bit-packed along qubits.
 *
 * @tparam ExecSpace Kokkos execution space that holds the tableau.
 */
template <class ExecSpace = Kokkos::DefaultExecutionSpace>
class NativeTableau final : public TableauEngine {
  private:
    using Word = Pauli::Word;
    using Rows = Pauli::PauliRows<ExecSpace>;
    using MemorySpace = typename Rows::MemorySpace;

    std::size_t num_qubits_;
    Rows rows_;
    /// One row holding the Pauli word of the op being applied.
    mutable Rows op_;

    /// Set rows [first, num_qubits_) to X_i and their stabilizers to Z_i.
    void initializeRows(std::size_t first) {
        Kernels::initializeRows<ExecSpace>(rows_, first);
    }

    void loadOp(const PauliWord &pauli) const {
        PL_ABORT_IF_NOT(pauli.numQubits() == num_qubits_,
                        "Pauli word acts on a different number of qubits "
                        "than the tableau");
        PL_ABORT_IF_NOT(pauli.isHermitian(), "Pauli word must be Hermitian");
        op_.setRow(0, pauli);
    }

    /**
     * @brief Flags, on the device, of rows [first, first + count) that
     * anticommute with the loaded op.
     */
    [[nodiscard]] auto anticommutingWithOp(std::size_t first,
                                           std::size_t count) const
        -> Kokkos::View<bool *, MemorySpace> {
        return Kernels::anticommutingWithOp<ExecSpace>(rows_, op_, first,
                                                       count);
    }

    /**
     * @brief Phase exponent of the product, in row order, of the stabilizers
     * whose destabilizers anticommute with the loaded op.
     *
     * When the op commutes with every stabilizer, this product is plus or
     * minus the op, and the two phases give its sign.
     */
    [[nodiscard]] auto stabilizerProductPhaseExponent() const -> std::uint8_t {
        const auto flags = anticommutingWithOp(0, num_qubits_);
        return Kernels::stabilizerProductPhaseExponent<ExecSpace>(rows_, flags);
    }

    /**
     * @brief Apply the loaded Clifford rotation to all tableau generators.
     *
     * Rows commuting with the loaded Pauli P are unchanged. Anticommuting
     * rows R become -i P R, -R, or +i P R for one, two, or three quarter turns.
     */
    void applyRotation(std::uint8_t quarter_turns) {
        PL_ABORT_IF_NOT(quarter_turns >= 1 && quarter_turns <= 3,
                        "A rotation must have 1, 2 or 3 quarter turns");

        Kernels::applyRotation<ExecSpace>(rows_, op_, quarter_turns);
    }

    /**
     * @brief Measure the loaded Pauli and update the tableau.
     *
     * If every stabilizer commutes with the Pauli, its outcome is determined
     * by the stabilizer-product sign. Otherwise, choose an outcome and replace
     * a pivot stabilizer with the measured Pauli carrying that outcome's sign.
     *
     * A supplied outcome postselects that branch; an impossible outcome is
     * rejected. False denotes eigenvalue +1, and true denotes eigenvalue -1.
     */
    auto applyMeasurement(std::optional<bool> forced_outcome, std::mt19937 &gen)
        -> bool {
        const std::size_t num_qubits = num_qubits_;
        const auto stabilizer_flags =
            anticommutingWithOp(num_qubits, num_qubits);

        const std::size_t pivot =
            Kernels::measurementPivot<ExecSpace>(stabilizer_flags);

        if (pivot >= num_qubits) {
            // Deterministic: the op is plus or minus a product of stabilizers.
            const std::uint8_t product_phase_exponent =
                stabilizerProductPhaseExponent();
            std::uint8_t op_phase_exponent = 0;
            Kokkos::deep_copy(op_phase_exponent,
                              Kokkos::subview(op_.phaseExponent(), 0));
            const bool outcome = product_phase_exponent != op_phase_exponent;
            PL_ABORT_IF(forced_outcome.has_value() &&
                            *forced_outcome != outcome,
                        "Cannot project onto a measurement outcome with zero "
                        "probability");
            return outcome;
        }

        const bool outcome = forced_outcome.has_value()
                                 ? *forced_outcome
                                 : ((gen() >> 31) & 1U) != 0;

        Kernels::updateMeasurementRows<ExecSpace>(rows_, op_, pivot, outcome);
        return outcome;
    }

  public:
    /**
     * @brief The state |0...0> on `num_qubits` qubits.
     */
    explicit NativeTableau(std::size_t num_qubits = 0)
        : num_qubits_{num_qubits}, rows_(2 * num_qubits, num_qubits),
          op_(1, num_qubits) {
        initializeRows(0);
    }

    // Use clone() for an independent state copy; copying Views shares storage.
    NativeTableau(const NativeTableau &) = delete;
    auto operator=(const NativeTableau &) -> NativeTableau & = delete;

    NativeTableau(NativeTableau &&) = default;
    auto operator=(NativeTableau &&) -> NativeTableau & = default;

    [[nodiscard]] auto name() const -> std::string override { return "native"; }

    [[nodiscard]] auto capabilities() const -> Capabilities override {
        return {.dense_register = true};
    }

    [[nodiscard]] auto numQubits() const -> std::size_t override {
        return num_qubits_;
    }

    /**
     * @brief Append qubits in |0>, preserving the existing state.
     *
     * Copy the existing generators into the wider tableau and initialize
     * each new destabilizer/stabilizer pair to X_i/Z_i.
     */
    void addQubits(std::size_t count) override {
        if (count == 0) {
            return;
        }
        const std::size_t old_num_qubits = num_qubits_;
        const std::size_t new_num_qubits = num_qubits_ + count;
        Rows next(2 * new_num_qubits, new_num_qubits);

        Kernels::copyRowsForGrowth<ExecSpace>(rows_, next);

        rows_ = next;
        op_ = Rows(1, new_num_qubits);
        num_qubits_ = new_num_qubits;
        initializeRows(old_num_qubits);
    }

    /**
     * @brief Apply the block in order and return its measurement outcomes.
     *
     * Rotations update the generators. Measurements also produce an outcome,
     * appended to the returned vector in measurement order.
     */
    auto applyBlock(const EngineBlock &block, std::mt19937 &gen)
        -> std::vector<bool> override {
        std::vector<bool> outcomes;
        for (const auto &op : block) {
            loadOp(op.pauli);
            if (op.kind == EngineOp::Kind::Rotation) {
                applyRotation(op.quarter_turns);
            } else {
                outcomes.push_back(applyMeasurement(op.forced_outcome, gen));
            }
        }
        return outcomes;
    }

    void applyVirtualBlock(const EngineBlock &block) override {
        for (const auto &op : block) {
            PL_ABORT_IF_NOT(op.kind == EngineOp::Kind::Rotation,
                            "A virtual block holds rotations only");
            // C R^† = (C R^† C^†) C, and C R^† C^† is the inverse rotation
            // about the pushed-forward word C Q C^†.
            loadOp(pushForward(op.pauli));
            applyRotation(static_cast<std::uint8_t>(4 - op.quarter_turns));
        }
    }

    /**
     * @brief Push a Hermitian word on the virtual qubits forward through the
     * state's Clifford: C Q C^†.
     */
    [[nodiscard]] auto pushForward(const PauliWord &pauli) const -> PauliWord {
        PL_ABORT_IF_NOT(pauli.numQubits() == num_qubits_,
                        "Pauli word acts on a different number of qubits "
                        "than the tableau");
        // Q = i^log Q prod_j X_j^x_j Z_j^z_j, with one factor of i per Y,
        // and C X_j C^† and C Z_j C^† are rows j and n + j.
        PauliWord image(num_qubits_);
        int y_count = 0;
        for (std::size_t j = 0; j < num_qubits_; j++) {
            const bool x_bit = Pauli::getBit(pauli.x(), j);
            const bool z_bit = Pauli::getBit(pauli.z(), j);
            if (x_bit) {
                image *= rows_.getRow(j);
            }
            if (z_bit) {
                image *= rows_.getRow(num_qubits_ + j);
            }
            y_count += (x_bit && z_bit) ? 1 : 0;
        }
        image.setPhaseExponent(Pauli::phaseExponentMod4(
            image.phaseExponent() + pauli.phaseExponent() + y_count));
        return image;
    }

    /**
     * @brief Compute a Hermitian Pauli expectation without changing the state.
     *
     * Anticommutation with any stabilizer gives zero expectation. Otherwise,
     * compare the Pauli's phase with the corresponding stabilizer product
     * to distinguish expectation +1 from -1.
     */
    [[nodiscard]] auto expectation(const PauliWord &pauli) const
        -> int override {
        loadOp(pauli);
        const auto stabilizer_flags =
            anticommutingWithOp(num_qubits_, num_qubits_);
        const int anticommuting =
            Kernels::countAnticommuting<ExecSpace>(stabilizer_flags);
        if (anticommuting > 0) {
            return 0;
        }
        return stabilizerProductPhaseExponent() == pauli.phaseExponent() ? 1
                                                                         : -1;
    }

    /**
     * @brief Express a Pauli in the current tableau's reference frame.
     *
     * Commutation with the stabilizers and destabilizers identifies the
     * generator factors. Replace those factors with the reference X_i/Z_i
     * operators and account for their multiplication phase to obtain
     * C^dagger P C.
     */
    [[nodiscard]] auto pullBack(const PauliWord &pauli) const
        -> PauliWord override {
        loadOp(pauli);
        const std::size_t num_qubits = num_qubits_;
        // P = +/- prod_i D_i^a_i S_i^b_i, with a_i set when P anticommutes
        // with S_i and b_i set when it anticommutes with D_i.
        const auto destabilizer_flags = anticommutingWithOp(0, num_qubits);
        const auto stabilizer_flags =
            anticommutingWithOp(num_qubits, num_qubits);
        const std::uint8_t product_phase_exponent =
            Kernels::pullBackProductPhaseExponent<ExecSpace>(
                rows_, destabilizer_flags, stabilizer_flags);

        const auto host_a = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, stabilizer_flags);
        const auto host_b = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, destabilizer_flags);

        // C^† P C = i^(log P - log Q) prod_i X_i^a_i Z_i^b_i, and X Z = -i Y.
        PauliWord pulled(num_qubits);
        int xz_pairs = 0;
        for (std::size_t i = 0; i < num_qubits; i++) {
            Pauli::setBit(pulled.x(), i, host_a(i));
            Pauli::setBit(pulled.z(), i, host_b(i));
            xz_pairs += (host_a(i) && host_b(i)) ? 1 : 0;
        }
        pulled.setPhaseExponent(Pauli::phaseExponentMod4(
            pauli.phaseExponent() - product_phase_exponent + 3 * xz_pairs));
        return pulled;
    }

    /**
     * @brief Find the allowed computational-basis outcomes on selected qubits.
     *
     * Eliminate the stabilizers' X components to obtain Z-type generators.
     * Their signs impose binary parity constraints on the outcomes. Solve
     * those constraints and project the solution space onto the selected
     * qubits. The original tableau is unchanged.
     */
    [[nodiscard]] auto
    computationalSupport(const std::vector<std::size_t> &qubits) const
        -> GF2::AffineSubspace override {
        for (auto qubit : qubits) {
            PL_ABORT_IF_NOT(qubit < num_qubits_, "Qubit index out of range");
        }
        const std::size_t num_qubits = num_qubits_;
        const auto host_x =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, rows_.x());
        const auto host_z =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, rows_.z());
        const auto host_phase_exponent = Kokkos::create_mirror_view_and_copy(
            Kokkos::HostSpace{}, rows_.phaseExponent());

        std::vector<PauliWord> stabilizers;
        stabilizers.reserve(num_qubits);
        for (std::size_t i = 0; i < num_qubits; i++) {
            PauliWord stabilizer(num_qubits);
            for (std::size_t w = 0; w < rows_.numWords(); w++) {
                stabilizer.x()[w] = host_x(num_qubits + i, w);
                stabilizer.z()[w] = host_z(num_qubits + i, w);
            }
            stabilizer.setPhaseExponent(host_phase_exponent(num_qubits + i));
            stabilizers.push_back(std::move(stabilizer));
        }

        // Row-reduce the X parts. The rows left with no X part generate the
        // Z-type stabilizers.
        std::size_t rank = 0;
        for (std::size_t q = 0; q < num_qubits && rank < num_qubits; q++) {
            std::size_t pivot = rank;
            while (pivot < num_qubits &&
                   !Pauli::getBit(stabilizers[pivot].x(), q)) {
                pivot++;
            }
            if (pivot == num_qubits) {
                continue;
            }
            std::swap(stabilizers[rank], stabilizers[pivot]);
            for (std::size_t i = 0; i < num_qubits; i++) {
                if (i != rank && Pauli::getBit(stabilizers[i].x(), q)) {
                    stabilizers[i] *= stabilizers[rank];
                }
            }
            rank++;
        }

        // A stabilizer (-1)^s Z^a allows only the outcomes x with a.x = s.
        const std::size_t bit_words = GF2::numBitWords(num_qubits);
        std::vector<GF2::Bits> constraints;
        std::vector<bool> parities;
        for (std::size_t i = rank; i < num_qubits; i++) {
            const Word *z = stabilizers[i].z();
            constraints.emplace_back(z, z + bit_words);
            parities.push_back(stabilizers[i].phaseExponent() == 2);
        }
        const auto support = GF2::AffineSubspace::solve(
            num_qubits, std::move(constraints), std::move(parities));
        PL_ABORT_IF_NOT(support.has_value(),
                        "The tableau's Z-type stabilizers are inconsistent");
        return support->project(qubits);
    }

    /**
     * @brief Create an independent copy of the state using separate storage.
     */
    [[nodiscard]] auto clone() const
        -> std::unique_ptr<TableauEngine> override {
        auto copy = std::make_unique<NativeTableau>(num_qubits_);
        Kokkos::deep_copy(copy->rows_.x(), rows_.x());
        Kokkos::deep_copy(copy->rows_.z(), rows_.z());
        Kokkos::deep_copy(copy->rows_.phaseExponent(), rows_.phaseExponent());
        return copy;
    }
};

} // namespace Pennylane::LightningCliffish::Tableau
