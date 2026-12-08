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
 * @file Core.hpp
 * The Lightning-Cliffish core: append ops, flush, and request outputs.
 */

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "AffineSubspace.hpp"
#include "Error.hpp"
#include "GadgetCollapse.hpp"
#include "HybridMethod.hpp"
#include "Observables.hpp"
#include "OpBuffer.hpp"
#include "OutcomeDistribution.hpp"
#include "PauliWord.hpp"

namespace Pennylane::LightningCliffish {

/**
 * @brief The simulator core behind the device adapter.
 *
 * Ops are buffered as received. A flush lowers the buffered window to a plan
 * and runs it. A flush is forced when the program demands a value: a
 * measurement value, or an output. Before an output, the hybrid method runs
 * its end check.
 */
class Core {
  private:
    Ops::OpBuffer ops_{};
    Planner::HybridMethod method_{};
    Planner::Results results_{};
    /// Whether the program hands its feed-forward to the device as data.
    bool delegated_{false};
    Planner::GadgetCollapser collapser_{};
    std::mt19937 default_gen_{std::random_device{}()};
    /// The device's generator, or null to use default_gen_.
    std::mt19937 *gen_{nullptr};

    auto generator() -> std::mt19937 & {
        return (gen_ != nullptr) ? *gen_ : default_gen_;
    }

    /// A 64-bit seed for one output, drawn from the core's generator.
    auto drawSeed() -> std::uint64_t {
        auto &gen = generator();
        return (static_cast<std::uint64_t>(gen()) << 32U) |
               static_cast<std::uint64_t>(gen());
    }

    /// Mean of `shots` outcomes of +1 or -1 with exact mean `exact`.
    static auto sampledMean(double exact, std::size_t shots, std::uint64_t seed)
        -> double {
        if (exact == 1.0 || exact == -1.0) {
            return exact;
        }
        const auto num_shots = static_cast<double>(shots);
        std::uint64_t state = seed;
        if (exact == 0.0) {
            // Each outcome is +1 or -1 with probability 1/2.
            std::size_t ones = 0;
            for (std::size_t done = 0; done < shots; done += 64) {
                std::uint64_t bits = GF2::splitMix64(state);
                if (shots - done < 64) {
                    bits &= (std::uint64_t{1} << (shots - done)) - 1;
                }
                ones += static_cast<std::size_t>(std::popcount(bits));
            }
            return (num_shots - 2.0 * static_cast<double>(ones)) / num_shots;
        }
        // Each outcome is +1 with probability (1 + exact) / 2.
        const double plus_probability = (1.0 + exact) / 2;
        std::size_t plus = 0;
        for (std::size_t shot = 0; shot < shots; shot++) {
            const double u =
                static_cast<double>(GF2::splitMix64(state) >> 11U) * 0x1.0p-53;
            plus += (u < plus_probability) ? 1 : 0;
        }
        return (2.0 * static_cast<double>(plus) - num_shots) / num_shots;
    }

    /**
     * @brief The device passes on a delegated window, before it is planned:
     * gadget collapse, then a check that nothing conditional is left.
     */
    auto delegatedWindow(std::vector<Ops::Op> window)
        -> std::vector<Ops::Op> {
        using Ops::OpKind;
        window = collapser_.run(std::move(window));
        std::vector<Ops::Op> planned;
        planned.reserve(window.size());
        for (auto &op : window) {
            switch (op.kind) {
            case OpKind::ResultConstant:
            case OpKind::ResultXor:
            case OpKind::ResultNot:
            case OpKind::ResultSelect:
            case OpKind::ResultRelease:
                // With nothing conditional left, no op reads them.
                continue;
            case OpKind::Measure:
            case OpKind::PauliMeasure: {
                std::string reason =
                    "a mid-circuit measurement outside a collapsed gadget";
                if (!collapser_.report().uncollapsed.empty()) {
                    reason +=
                        " (" + collapser_.report().uncollapsed.back() + ")";
                }
                PL_ABORT("lightning.cliffish cannot run this delegated program "
                         "yet: it has " +
                         reason +
                         ", which needs branch-and-merge. Run it with "
                         "mcm_method='one-shot' instead.");
            }
            default:
                PL_ABORT_IF(
                    op.predicate != Ops::result_true,
                    "lightning.cliffish cannot run this delegated "
                    "program yet: it has a conditional operation outside "
                    "a collapsed gadget, which needs branch-and-merge. "
                    "Run it with mcm_method='one-shot' instead.");
                planned.push_back(std::move(op));
            }
        }
        return planned;
    }

    /// Flush, and run the check that precedes an output.
    void flushForOutput() {
        flush();
        method_.prepareOutput();
    }

    /// Each term of `observable` as a word on the wires it uses, numbered in
    /// order of first appearance.
    static auto localWords(const Planner::Observable &observable)
        -> std::vector<Pauli::PauliWord> {
        std::vector<Ops::QubitId> wires;
        for (const auto &term : observable) {
            for (auto wire : term.wires) {
                if (std::find(wires.begin(), wires.end(), wire) ==
                    wires.end()) {
                    wires.push_back(wire);
                }
            }
        }
        std::vector<Pauli::PauliWord> words;
        words.reserve(observable.size());
        for (const auto &term : observable) {
            Pauli::PauliWord word(wires.size());
            for (std::size_t k = 0; k < term.wires.size(); k++) {
                const auto position =
                    std::find(wires.begin(), wires.end(), term.wires[k]) -
                    wires.begin();
                word.set(static_cast<std::size_t>(position), term.pauli[k]);
            }
            words.push_back(std::move(word));
        }
        return words;
    }

    /**
     * @brief lambda when observable^2 = lambda^2 I, so that every shot gives
     * +lambda or -lambda; nothing otherwise. `observable` has at least one
     * term and no identity terms.
     */
    static auto twoOutcomeScale(const Planner::Observable &observable)
        -> std::optional<double> {
        const auto words = localWords(observable);
        // observable^2 = sum_i c_i^2 + sum_{i<j, commuting} 2 c_i c_j P_i P_j.
        const Pauli::PauliWord identity(words.front().numQubits());
        double square = 0.0;
        std::vector<std::pair<Pauli::PauliWord, double>> cross;
        for (std::size_t i = 0; i < words.size(); i++) {
            const double c_i = observable[i].coefficient;
            square += c_i * c_i;
            for (std::size_t j = i + 1; j < words.size(); j++) {
                if (!words[i].commutes(words[j])) {
                    continue;
                }
                Pauli::PauliWord product = words[i] * words[j];
                double weight = 2 * c_i * observable[j].coefficient;
                if (product.phaseExponent() == 2) {
                    weight = -weight;
                }
                product.setPhaseExponent(0);
                if (product == identity) {
                    square += weight;
                    continue;
                }
                const auto it = std::find_if(
                    cross.begin(), cross.end(),
                    [&](const auto &entry) { return entry.first == product; });
                if (it == cross.end()) {
                    cross.emplace_back(std::move(product), weight);
                } else {
                    it->second += weight;
                }
            }
        }
        for (const auto &entry : cross) {
            if (std::abs(entry.second) > 1e-12) {
                return std::nullopt;
            }
        }
        return std::sqrt(square);
    }

    /// Whether every pair of terms of `observable` commutes.
    static auto termsCommute(const Planner::Observable &observable) -> bool {
        const auto words = localWords(observable);
        for (std::size_t i = 0; i < words.size(); i++) {
            for (std::size_t j = i + 1; j < words.size(); j++) {
                if (!words[i].commutes(words[j])) {
                    return false;
                }
            }
        }
        return true;
    }

  public:
    Core() = default;

    explicit Core(
        Planner::HybridOptions options,
        Planner::GadgetCollapse collapse = Planner::GadgetCollapse::Measured)
        : method_{options}, collapser_{collapse} {}

    explicit Core(Planner::HybridMethod method) : method_{std::move(method)} {}

    /// What the hybrid method did so far.
    [[nodiscard]] auto report() const -> Planner::HybridReport {
        return method_.report();
    }

    /// What gadget collapse did so far.
    [[nodiscard]] auto gadgetReport() const -> const Planner::GadgetReport & {
        return collapser_.report();
    }

    /**
     * @brief Start a delegated program: measurement values are no longer
     * demanded, conditions arrive as results, and gadgets collapse.
     */
    void beginDelegated() { delegated_ = true; }

    /// End the delegated program, if one is running.
    void endDelegated() { delegated_ = false; }

    [[nodiscard]] auto isDelegated() const -> bool { return delegated_; }

    /// Append an op that combines results; returns the result it defines.
    auto combine(Ops::Op op) -> Ops::ResultId {
        return ops_.appendResultOp(std::move(op));
    }

    /// Append a result release or a gadget bracket.
    void mark(Ops::Op op) { ops_.appendMarker(std::move(op)); }

    /**
     * @brief Draw measurement outcomes from `gen`, or from the core's own
     * generator when `gen` is null.
     */
    void setPRNG(std::mt19937 *gen) { gen_ = gen; }

    auto allocate(std::size_t count) -> std::vector<Ops::QubitId> {
        return ops_.allocate(count);
    }

    void release(Ops::QubitId qubit) { ops_.release(qubit); }

    /// Drop every qubit, buffered op and result, keeping the generator and
    /// the hybrid options.
    void reset() {
        ops_ = {};
        method_ = Planner::HybridMethod{method_.options()};
        results_ = {};
    }

    void append(Ops::Op op) { ops_.append(std::move(op)); }

    auto measure(Ops::Op op) -> Ops::ResultId {
        return ops_.appendMeasurement(std::move(op));
    }

    [[nodiscard]] auto numQubits() const -> std::size_t {
        return ops_.numQubits();
    }

    /**
     * @brief Simulate every op received so far.
     */
    void flush() {
        auto window = ops_.takeWindow();
        if (delegated_) {
            window = delegatedWindow(std::move(window));
        }
        const auto plan = method_.lower(window);
        method_.run(plan, generator(), results_);
    }

    /**
     * @brief The value of a measurement result, flushing if it is not
     * simulated yet.
     */
    auto value(Ops::ResultId result) -> bool {
        PL_ABORT_IF_NOT(ops_.isResult(result), "Unknown measurement result");
        if (!results_.contains(result)) {
            flush();
        }
        return results_.at(result);
    }

    /**
     * @brief Expectation value of the Pauli word with `pauli[k]` on
     * `wires[k]`. An output is a forced flush.
     */
    auto expectation(const std::string &pauli,
                     const std::vector<Ops::QubitId> &wires) -> double {
        flushForOutput();
        return method_.expectation(pauli, wires);
    }

    // ------------------------------------------------------------------
    // Outputs. Each one is a forced flush, and the program may continue.
    // ------------------------------------------------------------------

    /// Exact expectation value of `observable`.
    auto expval(const Planner::Observable &observable) -> double {
        flushForOutput();
        return method_.expval(observable);
    }

    /// Exact variance of `observable`.
    auto var(const Planner::Observable &observable) -> double {
        flushForOutput();
        return method_.variance(observable);
    }

    /**
     * @brief Estimate the expectation value of `observable` from `shots`
     * measurements of each of its terms.
     */
    auto expval(const Planner::Observable &observable, std::size_t shots)
        -> double {
        PL_ABORT_IF(shots == 0,
                    "A sampled expectation needs at least one shot");
        flushForOutput();
        double value = 0.0;
        for (const auto &term : observable) {
            const double exact = method_.expectation(term.pauli, term.wires);
            value += term.coefficient * sampledMean(exact, shots, drawSeed());
        }
        return value;
    }

    /**
     * @brief Estimate the variance of `observable` from `shots` measurements.
     *
     * An observable that squares to a multiple of the identity, as a Pauli
     * word, a Hadamard or their products do, gives one of two outcomes per
     * shot. A sum of commuting Pauli terms is measured term by term in every
     * shot. Other observables fail.
     */
    auto var(const Planner::Observable &observable, std::size_t shots)
        -> double {
        PL_ABORT_IF(shots == 0, "A sampled variance needs at least one shot");
        // A constant shift does not change the variance.
        Planner::Observable terms;
        for (const auto &term : observable) {
            if (!term.pauli.empty()) {
                terms.push_back(term);
            }
        }
        if (terms.empty()) {
            return 0.0;
        }
        if (const auto scale = twoOutcomeScale(terms)) {
            flushForOutput();
            const double exact =
                std::clamp(method_.expval(terms) / *scale, -1.0, 1.0);
            const double mean = sampledMean(exact, shots, drawSeed());
            // The outcomes are +scale or -scale.
            return *scale * *scale * (1.0 - mean * mean);
        }
        PL_ABORT_IF_NOT(termsCommute(terms),
                        "lightning.cliffish estimates a variance from shots "
                        "only for an observable that squares to a multiple of "
                        "the identity, such as a Pauli word or a Hadamard, or "
                        "a sum of commuting Pauli terms");
        flushForOutput();
        const auto samples =
            GF2::sampleUniform(method_.pauliSupport(terms), shots, drawSeed());
        double sum = 0.0;
        double sum_of_squares = 0.0;
        for (std::size_t shot = 0; shot < shots; shot++) {
            double value = 0.0;
            for (std::size_t k = 0; k < terms.size(); k++) {
                value += samples.bit(shot, k) ? -terms[k].coefficient
                                              : terms[k].coefficient;
            }
            sum += value;
            sum_of_squares += value * value;
        }
        const auto num_shots = static_cast<double>(shots);
        const double mean = sum / num_shots;
        return std::max(0.0, sum_of_squares / num_shots - mean * mean);
    }

    /**
     * @brief `shots` computational-basis samples of `wires`; bit k of a shot is
     * the outcome of wires[k]. The state is unchanged.
     */
    auto sample(const std::vector<Ops::QubitId> &wires, std::size_t shots)
        -> GF2::Samples {
        flushForOutput();
        return Planner::sample(method_.outcomeDistribution(wires), shots,
                               drawSeed());
    }

    /**
     * @brief Shots of each outcome index of `wires`, with wires[0] the most
     * significant bit.
     */
    auto counts(const std::vector<Ops::QubitId> &wires, std::size_t shots)
        -> std::map<std::uint64_t, std::size_t> {
        PL_ABORT_IF(wires.size() > 64, "Counts hold at most 64 wires");
        return GF2::counts(sample(wires, shots));
    }

    /**
     * @brief Exact probability of each outcome index of `wires`, with
     * wires[0] the most significant bit.
     */
    auto probabilities(const std::vector<Ops::QubitId> &wires)
        -> std::vector<double> {
        flushForOutput();
        return Planner::probabilities(method_.outcomeDistribution(wires));
    }
};

} // namespace Pennylane::LightningCliffish
