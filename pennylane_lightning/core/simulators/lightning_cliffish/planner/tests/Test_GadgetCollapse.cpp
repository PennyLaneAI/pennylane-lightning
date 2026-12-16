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

#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "CircuitHelpers.hpp"
#include "Core.hpp"
#include "GadgetCollapse.hpp"
#include "OpBuffer.hpp"

namespace {
using namespace Pennylane::LightningCliffish;
using namespace Pennylane::LightningCliffish::Testing;
using Catch::Matchers::ContainsSubstring;
using Ops::ResultId;

auto pauliMeasure(const std::string &word, std::vector<QubitId> wires,
                  bool negated = false, ResultId predicate = Ops::result_true)
    -> Op {
    return Op{.kind = OpKind::PauliMeasure,
              .wires = std::move(wires),
              .pauli_word = word,
              .negated = negated,
              .predicate = predicate};
}

void releaseResult(Core &core, ResultId result) {
    core.mark(Op{.kind = OpKind::ResultRelease, .operands = {result}});
}

void beginGadget(Core &core, const std::string &word,
                 const std::vector<QubitId> &wires, double theta,
                 double verdict = 1.0, ResultId predicate = Ops::result_true) {
    core.mark(Op{.kind = OpKind::GadgetBegin,
                 .params = {theta, verdict},
                 .wires = wires,
                 .pauli_word = word,
                 .predicate = predicate});
}

void endGadget(Core &core) { core.mark(Op{.kind = OpKind::GadgetEnd}); }

struct GadgetOptions {
    /// exp(+i pi/8 P) instead of exp(-i pi/8 P).
    bool negative{false};
    /// The final correction is a pi/4 rotation instead of a Pauli, as in
    /// Catalyst's clifford-corrected bug for negative angles.
    bool wrong_correction{false};
    /// H twice on the first data qubit, so the span no longer acts on the data
    /// as I or P only and is checked at full width.
    bool full_width{false};
    /// Nest the correction's condition inside a constant outer condition.
    std::optional<bool> outer{};
    double verdict{1.0};
    /// The condition on the whole gadget.
    ResultId predicate{Ops::result_true};
    bool release_outcome{true};
};

/**
 * @brief A pi/8 gadget for exp(-+i pi/8 P), P = `word` on `data`, as the
 * pauli-corrected method lowers it on a delegated program.
 *
 * @return The result that conditions the final correction.
 */
auto piOverEight(Core &core, const std::string &word,
                 const std::vector<QubitId> &data,
                 const GadgetOptions &options = {}) -> ResultId {
    const double theta = options.negative ? -M_PI / 4 : M_PI / 4;
    beginGadget(core, word, data, theta, options.verdict, options.predicate);
    if (options.full_width) {
        core.append(gate("Hadamard", {data.front()}));
        core.append(gate("Hadamard", {data.front()}));
    }

    // pbc.fabricate magic, lowered to H then T.
    const QubitId magic = core.allocate(1).front();
    core.append(gate("Hadamard", {magic}));
    core.append(gate("T", {magic}));
    std::vector<QubitId> wide(data);
    wide.push_back(magic);
    const ResultId m0 =
        core.measure(pauliMeasure(word + "Z", wide, options.negative));

    // select.ppm (m0 ? Y : X) on the magic qubit.
    const ResultId my = core.measure(pauliMeasure("Y", {magic}, false, m0));
    const ResultId not_m0 =
        core.combine(Op{.kind = OpKind::ResultNot, .operands = {m0}});
    const ResultId mx = core.measure(pauliMeasure("X", {magic}, false, not_m0));
    releaseResult(core, not_m0);
    const ResultId m1 = core.combine(
        Op{.kind = OpKind::ResultSelect, .operands = {m0, my, mx}});
    releaseResult(core, my);
    releaseResult(core, mx);
    releaseResult(core, m0);

    // pbc.ppr P(2) cond(m1): exp(-i pi/2 P). A nested condition is
    // outer AND m1, which is SELECT(outer, m1, false).
    ResultId condition = m1;
    if (options.outer.has_value()) {
        const ResultId outer =
            core.combine(Op{.kind = OpKind::ResultConstant,
                            .params = {*options.outer ? 1.0 : 0.0}});
        const ResultId never =
            core.combine(Op{.kind = OpKind::ResultConstant, .params = {0.0}});
        condition = core.combine(
            Op{.kind = OpKind::ResultSelect, .operands = {outer, m1, never}});
    }
    core.append(Op{.kind = OpKind::PauliRot,
                   .params = {options.wrong_correction ? M_PI / 2 : M_PI},
                   .wires = data,
                   .pauli_word = word,
                   .predicate = condition});
    if (options.release_outcome) {
        releaseResult(core, m1);
    }
    core.release(magic);
    endGadget(core);
    return m1;
}

auto modeCore(Planner::GadgetCollapse mode) -> Core {
    return Core(Planner::HybridOptions{}, mode);
}
} // namespace

TEST_CASE("A pi/8 gadget collapses to its rotation, for both signs",
          "[GadgetCollapse]") {
    Core core;
    const QubitId q = core.allocate(1).front();
    core.beginDelegated();
    core.append(gate("Hadamard", {q}));
    piOverEight(core, "Z", {q});
    piOverEight(core, "Z", {q}, {.negative = true});
    piOverEight(core, "Z", {q}, {.negative = true});

    // T, then T^dagger twice: the state is exp(+i pi/8 Z)|+>.
    CHECK(std::abs(core.expectation("X", {q}) - std::cos(M_PI / 4)) < 1e-12);
    CHECK(std::abs(core.expectation("Y", {q}) + std::sin(M_PI / 4)) < 1e-12);
    const auto &report = core.gadgetReport();
    CHECK(report.gadgets == 3);
    CHECK(report.collapsed == 3);
    // The two signs are two shapes.
    CHECK(report.shapes == 2);
}

TEST_CASE("A gadget with the wrong correction is refused", "[GadgetCollapse]") {
    Core core;
    const QubitId q = core.allocate(1).front();
    core.beginDelegated();
    piOverEight(core, "Z", {q}, {.negative = true, .wrong_correction = true});
    REQUIRE_THROWS_WITH(core.expectation("Z", {q}),
                        ContainsSubstring("do not merge") &&
                            ContainsSubstring("branch-and-merge"));
    CHECK(core.gadgetReport().collapsed == 0);
}

TEST_CASE("A gadget with an impossible branch still collapses",
          "[GadgetCollapse]") {
    // An auxiliary qubit measured with a certain outcome, then released: the
    // other outcome's branch has weight zero.
    auto gadget = [](Core &core, QubitId q, bool aux_in_one) {
        beginGadget(core, "Z", {q}, M_PI / 4);
        const QubitId aux = core.allocate(1).front();
        if (aux_in_one) {
            core.append(gate("PauliX", {aux}));
        }
        const ResultId m = core.measure(pauliMeasure("Z", {aux}));
        releaseResult(core, m);
        core.append(Op{.kind = OpKind::PauliRot,
                       .params = {M_PI / 4},
                       .wires = {q},
                       .pauli_word = "Z"});
        core.release(aux);
        endGadget(core);
    };
    const bool aux_in_one = GENERATE(false, true);
    Core core;
    const QubitId q = core.allocate(1).front();
    core.beginDelegated();
    core.append(gate("Hadamard", {q}));
    gadget(core, q, aux_in_one);
    // exp(-i pi/8 Z)|+>.
    CHECK(std::abs(core.expectation("X", {q}) - std::cos(M_PI / 4)) < 1e-12);
    CHECK(core.gadgetReport().collapsed == 1);
}

TEST_CASE("An auxiliary qubit released while entangled is refused",
          "[GadgetCollapse]") {
    Core core;
    const QubitId q = core.allocate(1).front();
    core.beginDelegated();
    beginGadget(core, "Z", {q}, M_PI / 4);
    const QubitId a = core.allocate(1).front();
    const QubitId b = core.allocate(1).front();
    core.append(gate("Hadamard", {a}));
    core.append(gate("CNOT", {a, b}));
    // b is half of a Bell pair with a.
    core.release(b);
    const ResultId m = core.measure(pauliMeasure("Z", {a}));
    releaseResult(core, m);
    core.release(a);
    endGadget(core);
    REQUIRE_THROWS_WITH(core.expectation("Z", {q}),
                        ContainsSubstring("entangled-release"));
    CHECK(core.gadgetReport().collapsed == 0);
}

TEST_CASE("A conditional gadget is not collapsed", "[GadgetCollapse]") {
    Core core;
    const QubitId q = core.allocate(1).front();
    core.beginDelegated();
    const ResultId always =
        core.combine(Op{.kind = OpKind::ResultConstant, .params = {1.0}});
    piOverEight(core, "Z", {q}, {.predicate = always});
    REQUIRE_THROWS_WITH(core.expectation("X", {q}),
                        ContainsSubstring("the gadget is conditional"));
    CHECK(core.gadgetReport().collapsed == 0);
}

TEST_CASE("A gadget whose outcome is read after it is not collapsed",
          "[GadgetCollapse]") {
    Core core;
    const QubitId q = core.allocate(1).front();
    core.beginDelegated();
    const ResultId m1 = piOverEight(core, "Z", {q}, {.release_outcome = false});
    const ResultId flipped =
        core.combine(Op{.kind = OpKind::ResultNot, .operands = {m1}});
    releaseResult(core, flipped);
    releaseResult(core, m1);
    REQUIRE_THROWS_WITH(core.expectation("X", {q}),
                        ContainsSubstring("read after"));
    CHECK(core.gadgetReport().collapsed == 0);
}

TEST_CASE("A wide gadget gets the same verdict reduced and at full width",
          "[GadgetCollapse]") {
    const bool full_width = GENERATE(false, true);
    Core core;
    const auto qubits = core.allocate(5);
    core.beginDelegated();

    SECTION("A correct gadget collapses") {
        piOverEight(core, "XYZZY", qubits, {.full_width = full_width});
        // exp(-i pi/8 P)|0...0>, and Z on qubit 0 anticommutes with P.
        CHECK(std::abs(core.expectation("Z", {qubits[0]}) -
                       std::cos(M_PI / 4)) < 1e-12);
        CHECK(core.gadgetReport().collapsed == 1);
    }
    SECTION("A wrong correction is refused") {
        piOverEight(core, "XYZZY", qubits,
                    {.wrong_correction = true, .full_width = full_width});
        REQUIRE_THROWS_WITH(core.expectation("Z", {qubits[0]}),
                            ContainsSubstring("do not merge"));
        CHECK(core.gadgetReport().collapsed == 0);
    }
}

TEST_CASE("A gadget with a nested condition is checked", "[GadgetCollapse]") {
    Core core;
    const QubitId q = core.allocate(1).front();
    core.beginDelegated();
    core.append(gate("Hadamard", {q}));

    SECTION("An outer condition that holds collapses") {
        piOverEight(core, "Z", {q}, {.outer = true});
        CHECK(std::abs(core.expectation("X", {q}) - std::cos(M_PI / 4)) <
              1e-12);
        CHECK(core.gadgetReport().collapsed == 1);
    }
    SECTION("An outer condition that fails drops the correction") {
        piOverEight(core, "Z", {q}, {.outer = false});
        REQUIRE_THROWS_WITH(core.expectation("X", {q}),
                            ContainsSubstring("do not merge"));
    }
}

TEST_CASE("Gadget collapse modes and verdicts", "[GadgetCollapse]") {
    SECTION("source applies the source rotation and records it") {
        Core core = modeCore(Planner::GadgetCollapse::Source);
        const QubitId q = core.allocate(1).front();
        core.beginDelegated();
        core.append(gate("Hadamard", {q}));
        piOverEight(core, "Z", {q},
                    {.negative = true, .wrong_correction = true});
        // exp(+i pi/8 Z)|+>.
        CHECK(std::abs(core.expectation("Y", {q}) + std::sin(M_PI / 4)) <
              1e-12);
        CHECK(core.gadgetReport().substitutions == 1);
    }
    SECTION("off leaves the gadget, so its measurements remain") {
        Core core = modeCore(Planner::GadgetCollapse::Off);
        const QubitId q = core.allocate(1).front();
        core.beginDelegated();
        piOverEight(core, "Z", {q});
        REQUIRE_THROWS_WITH(core.expectation("Z", {q}),
                            ContainsSubstring("gadget collapse is off") &&
                                ContainsSubstring("branch-and-merge"));
    }
    SECTION("a correct gadget with a 'mismatch' verdict fails") {
        Core core;
        const QubitId q = core.allocate(1).front();
        core.beginDelegated();
        piOverEight(core, "Z", {q}, {.verdict = 2.0});
        REQUIRE_THROWS_WITH(core.expectation("Z", {q}),
                            ContainsSubstring("verdict is 'mismatch'"));
    }
}

TEST_CASE("A delegated measurement outside a gadget fails",
          "[GadgetCollapse]") {
    Core core;
    const QubitId q = core.allocate(1).front();
    core.beginDelegated();
    core.append(gate("Hadamard", {q}));
    const ResultId m = core.measure(pauliMeasure("Z", {q}));
    releaseResult(core, m);
    REQUIRE_THROWS_WITH(core.expectation("Z", {q}),
                        ContainsSubstring("mcm_method='one-shot'"));
}

TEST_CASE("A gadget bracket with a bad verdict or word is refused",
          "[GadgetCollapse]") {
    Core core;
    const QubitId q = core.allocate(1).front();
    core.beginDelegated();
    SECTION("an unknown verdict") {
        REQUIRE_THROWS_WITH(beginGadget(core, "Z", {q}, M_PI / 4, 3.0),
                            ContainsSubstring("Unknown gadget verdict"));
    }
    SECTION("a letter outside IXYZ") {
        REQUIRE_THROWS_WITH(beginGadget(core, "z", {q}, M_PI / 4),
                            ContainsSubstring("only contain I, X, Y and Z"));
    }
    SECTION("a non-finite angle") {
        REQUIRE_THROWS_WITH(
            beginGadget(core, "Z", {q},
                        std::numeric_limits<double>::quiet_NaN()),
            ContainsSubstring("angle must be finite"));
    }
}

TEST_CASE("A controlled global phase inside a gadget is not dropped",
          "[GadgetCollapse]") {
    Core core;
    const QubitId q = core.allocate(1).front();
    core.beginDelegated();
    core.append(gate("Hadamard", {q}));
    beginGadget(core, "Z", {q}, M_PI / 4);
    core.append(Op{.kind = OpKind::PauliRot,
                   .params = {M_PI / 4},
                   .wires = {q},
                   .pauli_word = "Z"});
    // GlobalPhase(pi/2) controlled on q is S^dagger on q, so the span is
    // T^dagger.
    Op phase = gate("GlobalPhase", {}, {M_PI / 2});
    phase.controlled_wires = {q};
    phase.controlled_values = {true};
    core.append(phase);
    endGadget(core);
    REQUIRE_THROWS_WITH(core.expectation("Y", {q}),
                        ContainsSubstring("controlled operations"));
    CHECK(core.gadgetReport().collapsed == 0);
}

TEST_CASE("A gate or measurement with a letter outside IXYZ is refused",
          "[GadgetCollapse]") {
    Core core;
    const QubitId q = core.allocate(1).front();
    core.beginDelegated();
    beginGadget(core, "Z", {q}, M_PI / 4);
    SECTION("a rotation") {
        REQUIRE_THROWS_WITH(core.append(Op{.kind = OpKind::PauliRot,
                                           .params = {M_PI / 4},
                                           .wires = {q},
                                           .pauli_word = "W"}),
                            ContainsSubstring("only contain I, X, Y and Z"));
    }
    SECTION("a measurement") {
        REQUIRE_THROWS_WITH(core.measure(pauliMeasure("W", {q})),
                            ContainsSubstring("only contain I, X, Y and Z"));
    }
}