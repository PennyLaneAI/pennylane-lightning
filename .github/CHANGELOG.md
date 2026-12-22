# Release 0.46.0-dev (development release)

<h3>New features since last release</h3>

- A new backend, `lightning_cliffish`, adds the build, wheel packaging, CI and Catalyst device
  library for `lightning.cliffish`, a near-Clifford simulator that runs only under
  `qp.qjit(capture=True)` and has no Python simulation path. It also adds the bit-packed Pauli-word
  layer, on Kokkos, that the simulator core builds on. The device loads through Catalyst but does
  not simulate yet: every operation fails with an error.
  [(#1433)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1433)

  The `lightning.cliffish` simulator core: an Aaronson-Gottesman tableau engine on Kokkos, the
  buffered program of ops as received, and a planner that expands Clifford gates into Pauli
  rotations and runs them on the tableau. The core samples shots, counts outcomes, gives exact
  probabilities, and gives exact or shot-based expectation values and variances of Pauli sums.
  Non-Clifford operations fail with an error. The Catalyst device does not use the core yet.
  [(#1436)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1436)

  `lightning.cliffish` now runs Clifford circuits compiled with `qp.qjit(capture=True)`: the
  Catalyst device runs on the core, with Clifford gates, Pauli rotations at Clifford angles, Pauli
  measurements, observables built from Pauli words, and expectation values, variances,
  probabilities, samples and counts. With shots, expectation values are estimated from samples,
  and so are variances of observables that square to a multiple of the identity, such as Pauli
  words, `Hadamard` and their products, and of sums of commuting Pauli terms. Mid-circuit
  measurements run with `mcm_method="one-shot"`, and with single-branch statistics by default.
  [(#1437)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1437)

  `lightning.cliffish` now runs Clifford+T circuits and rotations at any angle. A non-Clifford
  rotation promotes a qubit into a small dense register next to the tableau, and the register
  shrinks again at measurements, when rotations about one axis sum to a Clifford angle, and when a
  dense check finds a stabilizer. The device options `max_dense_qubits`, `recompression` and
  `dense_checks` bound the register and pick how it shrinks; a program whose register would pass
  `max_dense_qubits` fails with an error that says how to run it instead. `recompression` defaults
  to `"t2"`; `"none"`, `"t1"` and `"auto"`, which picks a policy by a dry run of each, remain
  available.
  [(#1439)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1439)

  `lightning.cliffish` now runs PBC programs compiled with `ppm_compilation` or `ppr_to_ppm` at
  10⁶ shots, with `mcm_method="device"`. Catalyst hands the program's feed-forward to the device
  as data, and the device applies each gadget that its own check finds exact as one rotation. The
  device option `gadget_collapse` chooses what happens when a gadget is not its source rotation:
  `"measured"` fails, `"source"` applies the source rotation and records the substitution, and
  `"off"` runs gadgets as given. A program left with conditional operations after collapse fails
  loudly, since branch-and-merge is not built yet.
  [(#1445)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1445)

- The Lightning-Kokkos simulator now supports simulation of state vectors with 32 or more qubits when using GPU devices.
  [(#1382)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1382)

<h3>Improvements 🛠</h3>

- Adjoint differentiation on Lightning-Qubit and Lightning-Kokkos now decomposes operations to the device
  gate set, so the basis changes of `qp.PauliRot` are no longer applied as dense `2^n x 2^n` matrices.
  For a 12-qubit `PauliRot` gradient this reduces runtime from about 4.6 s to 0.01 s and peak memory
  from about 1.8 GB to 0.2 GB.
  [(#1416)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1416)

- The MPI send and receive buffer sizes for Lightning-Kokkos are now adjustable via the
  `comm_buffer_ratio` keyword argument.
  [(#1391)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1391)

- Lightning-Qubit state vectors now support copying and pickling, so executed devices and QNodes can
  be deep-copied while preserving their state.
  [(#1421)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1421)

- Added `PauliMeasure` to the Lightning devices TOML files.
  [(#1389)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1389)

- Lightning-Qubit now declares dynamic qubit allocation support in its TOML file.
  [(#1407)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1407)

- Lightning-Qubit, Lightning-Kokkos and Lightning-GPU now support a controlled `GlobalPhase` whose
  controls cover every qubit.
  [(#1416)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1416)

<h3>Breaking changes 💔</h3>

- The single-argument `StateVectorKokkos` constructors (`num_qubits` and `hostdata_`) are now
  `explicit`, disallowing implicit conversions from `std::size_t` or `std::vector`.
  [(#1470)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1470)

- Lightning now requires PennyLane2 and registers its devices under `pennylane2.plugins`. Use
  `import pennylane2 as qp` and `pl2-device-test`. Lightning package names and versions are
  unchanged; this release does not support PennyLane Classic.
  [(#1455)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1455)

- Python 3.11 is no longer supported. The minimum required Python version is now 3.12.
  [(#1395)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1395)

- The Lightning-Tensor device has been removed.
  [(#1410)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1410)

- The `"tree-traversal"` and `"device"` mid-circuit measurement methods have been removed from
  Lightning devices. Use `mcm_method="deferred"` or `mcm_method="one-shot"` instead.
  [(#1465)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1465)

<h3>Documentation 📝</h3>

- Added a "Multi-threading on CPUs" page explaining which Lightning workloads run in parallel,
  how to set the number of threads, and which settings suit small circuits, large circuits and
  gradients. The Lightning-Qubit device page now describes `batch_obs=True` correctly (it splits
  Hamiltonians across threads and uses more memory, rather than saving memory), and its
  `OMP_NUM_THREADS` examples no longer assign an integer to `os.environ`.
  [(#1478)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1478)

- The Lightning-Qubit kernel tuning page now lists the compile-time CMake options that affect
  performance, with their defaults and when to change them, and clarifies that `LQ_ENABLE_KERNEL_OMP`
  is a CMake flag rather than a runtime environment variable.
  [(#1413)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1413)
  [(#1409)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1409)

- Removed the documentation page and build references to `gbenchmarks`.
  [(#1412)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1412)

<h3>Bug fixes 🐛</h3>

- Fixed the `OpsData` constructor without controlled wires, which sized the controlled wires and
  values from an already moved-from vector and left them empty.
  [(#1470)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1470)

- The Linux and macOS wheels are now Release builds, and the Linux Lightning-Qubit wheels include the
  OpenMP gate and measurement kernels (`LQ_ENABLE_KERNEL_OMP`), which also makes the wheels smaller.
  The macOS wheels are built without OpenMP, since a bundled `libomp` conflicts with PyTorch's; the
  installation docs explain how to build from source with OpenMP on macOS.
  [(#1386)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1386)
  [(#1475)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1475)

- Fixed adjoint differentiation of `qp.adjoint(qp.PauliRot(...))`, including nested `Adjoint`/`Pow`
  wrappers, which silently returned a zero gradient on Lightning-Qubit and Lightning-Kokkos.
  [(#1416)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1416)

- Fixed Lightning-GPU applying a stale cached matrix to `qp.adjoint(qp.PauliRot(...))`. It now uses the
  native `PauliRot` kernel.
  [(#1416)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1416)

- Fixed Lightning-GPU (including the MPI backend) applying the first matrix to every `qp.QubitUnitary` in
  adjoint-Jacobian computations. A matrix passed with an operation is now applied directly instead of being
  looked up in the gate cache by name.
  [(#1416)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1416)

- Fixed multi-qubit `PauliMeasure` in the Lightning-Kokkos simulator, which measured every
  wire of the Pauli word and returned the logical AND of the outcomes. It now measures only the
  parity of the Pauli word, as Lightning-Qubit and Lightning-GPU do.
  [(#1432)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1432)

- `PauliMeasure` in the Lightning-Qubit, Lightning-Kokkos and Lightning-GPU simulators no longer
  includes the identity entries of the Pauli word in the measured parity.
  [(#1432)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1432)

- Fixed a `qp.PauliRot` execution bug when handling an identity Pauli word within the compilation pipeline.
  [(#1390)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1390)

- Fixed sampling in Lightning-GPU with MPI, which ignored the seed and returned the same shots, sorted
  by basis state, on every execution. Samples are now drawn from the seeded random number generator and,
  for a given seed, match those of Lightning-GPU without MPI.
  [(#1454)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1454)

- Fixed an MPI deadlock in Lightning-Kokkos by selecting the correct receive source for
  state-vector transfers in permutation cycles involving more than two ranks.
  [(#1453)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1453)

- Lightning-GPU with `mpi=True` no longer fails with "MPI communicator creation failed" when
  the extension module was loaded with `RTLD_LOCAL` (the default for Python): `MPIRuntime` now
  promotes the loaded MPI library's symbols to the global scope, which cuStateVec's communicator
  needs to resolve them.
  [(#1440)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1440)

- Fixed controlled-gate execution in Lightning devices when `control_values` is passed
  as a dynamic argument.
  [(#1408)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1408)

- Lightning now finds the scipy-openblas32 library on Windows when it is named `scipy_openblas.dll`
  (scipy-openblas32 >= 0.3.34.481.4) as well as `libscipy_openblas.dll` (older versions).
  [(#1462)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1462)

<h3>Internal changes ⚙️</h3>

- Restored the clang-tidy checks on the C++ code: the configuration was being silently ignored,
  headers were never checked, and dependencies such as Kokkos and Catch2 were being analysed.
  Lightning-Kokkos is now part of the clang-tidy workflow and the existing violations are fixed.
  [(#1470)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1470)

- Kept `main` CI, wheel tests, `latest` Docker images and documentation previews on development
  builds of `pennylane2` and, where nightly wheels are published (Linux x86_64 and macOS arm64),
  `pennylane-catalyst` even when beta and RC wheels are available.
  [(#1497)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1497)

- Fixed `test_empty_measurements` in `mpitests/test_adjoint_jacobian.py` for JAX-only `qp.grad`.
  [(#1499)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1499)

- Updated `scripts/create_lightning_rc.sh` for the `v0.46.0` release (adding `-p`/`--pennylane_version`
  to update `pennylane-version` in the Docker compat workflows automatically, reusing the built
  artifacts from `upload_wheel_to_pypi.yml` in `--release_assets`, fixing the pre-release publish
  order, cleaning up generated release notes, and enabling `upload-nightly-rc-release.yml` in
  `--create_rc`), gated `trigger-catalyst-rc` in `upload-nightly-rc-release.yml` on an active RC
  branch, removed the redundant `release: [published]` trigger from the individual `wheel_*.yml`
  workflows (and added Python 3.14 to the ROCm job name), and prevented `docker_linux_x86_64.yml`
  from updating `latest-*` tags for non-final versions.
  [(#1496)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1496)

- Merge RC v0.46.0b3 rc to main
  [(#1493)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1493)

- Test Docker images for v0.46.0b3 RC branch.
  [(#1482)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1482)

- The test workflows now use PennyLane2 when testing the release candidate branches.
  [(#1476)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1476)

- Added a singleton class that manages MPI initialization and finalization.
  [(#1397)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1397)

- Changed Lightning-Qubit and Lightning-GPU to read the `qp.PCPhase` dimension from its
  Operator2 `compilable_args` dictionary.
  [(#1420)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1420)

- Updated Lightning for PennyLane2, where `qp.GlobalPhase` no longer acts on wires and
  `qp.QuantumPhaseEstimation` has a new signature.
  [(#1416)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1416)

- Restored compatibility with the PennyLane2 operator contract for `qp.PauliRot`,
  `qp.MultiControlledX`, and `qp.DiagonalQubitUnitary`.
  [(#1415)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1415)

- Fixed controlled-gate dispatch in Lightning-Kokkos and Lightning-GPU to read gate
  parameters from the base operation instead of the `Controlled` wrapper, restoring compatibility with
  PennyLane2, where `Controlled.parameters` now includes the control values.
  [(#1405)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1405)

- Measurement basis restoration now uses symbolic adjoints, supporting PennyLane2's
  removal of the `qp.adjoint` `lazy` argument while preserving inverse gate order.
  [(#1428)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1428)

- Replaced the remaining uses of `QuantumTape` with `QuantumScript`, since `QuantumTape` is being
  removed from PennyLane2.
  [(#1456)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1456)

- Removed references to the graph decomposition toggle from the tests, since the graph-based system is now the default.
  [(#1447)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1447)

- Updated shared and MPI tests and the MPI adjoint example to use JAX inputs with
  PennyLane2's differentiation APIs and NumPy for forward data, preparing for
  PennyLane2's Autograd interface and `qp.numpy` removal.
  [(#1466)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1466)

- Updated qchem tests and CI dependencies for the removal of PennyLane2's differentiable
  Hartree-Fock solver.
  [(#1464)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1464)

- Updated tests to no longer use non-positive-integer wires.
  [(#1460)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1460)

- Updated the shared test helper to read operator wire counts from `wire_argnames` and
  `arg_specs` after PennyLane2 removed `Operator2.wire_sizes`.
  [(#1458)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1458)

- A deferred-measurement test now builds its expected controlled ops with `qp.ctrl`, so it passes
  whether or not `qp.ctrl` dispatches to `CNOT` and `CY`, which PennyLane2 no longer does.
  [(#1435)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1435)

- Removed a test that relied on `qp.qnn`, which has been removed from PennyLane2.
  [(#1430)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1430)

- Removed tests for the continuous-variable templates `qp.DisplacementEmbedding`,
  `qp.SqueezingEmbedding`, and `qp.CVNeuralNetLayers`, following their removal from PennyLane2.
  [(#1406)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1406)

- Updated a Lightning test for `qp.ctrl(qp.GlobalPhase)` now dispatching to `PhaseShift` in PennyLane2.
  [(#1427)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1427)

- Fixed a flaky mid-circuit measurement test by including all outcomes in count dictionaries
  and comparing their complete key sets.
  [(#1459)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1459)

- Updated dependencies: nanobind from v2.11.0 to v2.12.0 to match Catalyst, cibuildwheel from 3.1 to 4.3
  (Windows wheels keep skipping the repair step), and the PyTorch version used in CI tests from 2.5.1 to
  2.9.0 to match PennyLane2. Removed the unneeded `tomli` build requirement and `click` development pin.
  GPU wheels are now repaired with `auditwheel repair --exclude` instead of the `bin/auditwheel` script,
  which patched private auditwheel internals and pinned auditwheel to 5.x.
  [(#1463)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1463)

- Added `tomlkit` to the `dev`, `tests` and `base` dependency groups. It was previously
  pulled in transitively through PennyLane2, which no longer depends on it.
  [(#1422)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1422)

- Bumped `black` to 26.10.1 and `pylint` to 4.1.3.
  [(#1446)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1446)
  [(#1443)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1443)

- Updated Sphinx to version 9.0.
  [(#1393)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1393)

- The ARM CUDA wheel workflow now checks the GPU before the build and collects GPU diagnostics on failure.
  [(#1475)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1475)

- The nightly Docker images now resolve PennyLane2-compatible Catalyst nightlies from TestPyPI, since
  the PyPI nightlies still pin PennyLane Classic and an older Lightning.
  [(#1467)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1467)

- Upgraded the macOS runner to `macos-15`.
  [(#1394)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1394)

- Added a CodeQL workflow.
  [(#1419)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1419)

- The `/benchmark` GitHub comment trigger can now accept additional arguments and has been renamed to `!benchmark`.
  [(#1392)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1392)

- The dev version update workflow now runs on `pull_request` instead of `pull_request_target`, which
  GitHub now blocks by default in public repositories. Pull requests from forks are skipped and need
  their version updated manually.
  [(#1474)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1474)

- Reimplemented the automatic dev version bump as a plain regular expression increment, dropping
  the `semver` dependency. The bump produced release-candidate versions (e.g. `dev24` -> `rc.1`) after
  semver 3.1.0 changed the behaviour of `Version.next_version`.
  [(#1426)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1426)

- Changed the runners of the dev version update, external contributor check and nightly RC upload
  workflows, and removed the TestPyPI tokens from the wheel workflows.
  [(#1417)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1417)

- Updated the release scripts with changes from the v0.45.0 release process, and for the `v0.46.0b3`
  pre-release and PennyLane2. The nightly RC workflow now builds the newest `vX.Y.Z_rc` branch until its
  `vX.Y.Z_release` branch or `vX.Y.Z` tag exists.
  [(#1385)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1385)
  [(#1469)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1469)

- Updated the nightly RC builds to upload to TestPyPI from a single workflow and always trigger
  Catalyst's nightly RC builds, removed the global id-token permission, and fixed a typo in the
  ROCm wheel workflow that prevented nightly RC builds from running.
  [(#1376)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1376)
  [(#1377)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1377)
  [(#1379)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1379)
  [(#1381)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1381)

- Fixed the nightly RC version bump for versions created by the release script (`X.Y.Z-rcN`),
  which were rewritten as the same `rcN` instead of being bumped.
  [(#1486)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1486)

- Added a single workflow to upload releases to PyPI. It can be run manually on a release tag, so
  pre-releases can be uploaded to PyPI. Wheel builds started by different workflows on the same ref
  no longer cancel each other.
  [(#1452)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1452)
  [(#1480)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1480)

- Removed temporary CI patches that are no longer relevant after the v0.45.0 release.
  [(#1388)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1388)

- Bumped the version.
  [(#1374)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1374)

<h3>Contributors ✍️</h3>

This release contains contributions from (in alphabetical order):

Runor Agbaire,
Ali Asadi,
Astral Cai,
Yushao Chen,
Marcus Edwards,
Ali Farazdaghi,
David Ittah,
Jeffrey Kam,
Mehmet Niyazi Kayi,
Christina Lee,
Joseph Lee,
Anton Naim Ibrahim,
Mudit Pandey,
Andrija Paurevic,
Chen Shoval,
Kalman Szenes,
Jaume Villasante,
David Wierichs,
Jake Zaia.

---

# Release 0.45.0

<h3>New features since last release</h3>

- Added support for `qp.pauli_measure` simulation for Catalyst.
  [(#1327)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1327)

- Added support for `qp.PauliRot` simulation for Catalyst.
  [(#1322)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1322)

<h3>Improvements 🛠</h3>

- Linux and MacOS `lightning.qubit` wheels are now built with OpenMP support for all kernel types (LM, AVX2, and AVX512), enabling better performance tuning for CPU simulations.
  [(#1133)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1133)

- Added a C++ kernel for the `qp.PauliRot` simulation on `lightning.gpu`.
  [(#1329)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1329)

- Unsupported gates and templates now avoid decomposing into `QubitUnitary` when not specified in the device TOML file of Lightning simulators from Catalyst.
  [(#1348)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1348)

- Cleaned up the preprocess transforms of the Lightning devices, updating the calls to `decompose` with the correct gate set.
  [(#1341)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1341)

<h3>Documentation 📝</h3>

- The `qml` alias as in `import pennylane as qml` has been updated to `qp` in our source code and documentation.
  [(#1362)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1362)
  [(#1363)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1363)
  [(#1366)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1366)

- A new AI policy document is now applied across the PennyLaneAI organization for all AI contributions.
  [(#1364)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1364)

- Added sitemap configuration and SEO improvements to documentation, including noindex meta tags for C++ API reference pages.
  [(#1331)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1331)

<h3>Bug fixes 🐛</h3>

- Fixed an erroneous transposed result when computing the adjoint jacobian with `lightning.qubit` from Catalyst.
  [(#1337)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1337)

- Fixed erroneous entanglement check during single qubit deallocation
  [(#1380)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1380)

<h3>Internal changes ⚙️</h3>

- Merge v0.45.0 release candidate to main.
  [(#1384)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1384)

- Updated default branch from `master` to `main`.
  [(#1356)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1356)
  [(#1361)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1361)

- Upgraded Kokkos from v4.5.0 to v5.1.0.
  [(#1308)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1308)

- Test Docker images for v0.45.0 RC branch.
  [(#1373)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1373)

- Modified the code coverage options to no longer skip lines containing "pass".
  [(#1369)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1369)

- Removed `lightning_interpreter` from pennylane-lightning.
  [(#1367)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1367)

- Fixed Python MPI tests involving differentiation to use PennyLane Numpy.
  [(#1365)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1365)

- Bumped `black` version to 26.3.1 to eliminate a vulnerability reported by dependabot.
  [(#1360)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1360)

- Fixed a security issue in the triggering mechanism of one of the GH Actions scripts.
  [(#1359)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1359)

- Upgrade CIs to use CUDA 12.9.
  [(#1353)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1353)
  [(#1354)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1354)
  [(#1355)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1355)

- Updated Catch2 testing framework to v3.11.
  [(#1350)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1350)

- Updated internal dependencies versions for Nanobind (2.11), cmake (3.26), sphinxcontrib-htmlhelp (2.1.0).
  [(#1347)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1347)

- Added workflow to create and upload nightly builds of the RC branch and trigger Catalyst's nightly RC builds.
  [(#1344)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1344)
  [(#1376)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1376)

- Updated Github docker build action to use relevant lightning branch.
  [(#1346)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1346)

- Remove dependency on GCC-11 when building `lightning.amdgpu`.
  [(#1343)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1343)
  [(#1349)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1349)

- Removed MPICH checks from CI pipelines for Lightning devices with MPI distributed support.
  [(#1342)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1342)

- Temporarily updated CI for stable versions to install from `requirements-tests.txt`, and fixed tests to work with pytest 9.0 and updated `queue_category` in PennyLane.
  [(#1340)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1340)

- Cleaned up vector-matrix methods used by Lightning devices at `LinearAlgebra.hpp`.
  [(#1314)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1314)

- Fixed OpenMP toggle for the `lightning.qubit` source builds.
  [(#1313)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1313)

- Updated the helper scripts for release.
  [(#1328)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1328)

- Merged RC v0.44.0 rc to master. Updated minimum version of PennyLane to `0.44.0`.
  [(#1325)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1325)

- Bumped the version number to `0.45.0-dev`. Bumped the minimum version of PennyLane to `0.43`.
  [(#1320)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1320)

- Updated `pyproject.toml` with project dependencies to replace the requirements files. Updated workflows to use installations from `pyproject.toml`.
  [(#1334)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1334)

<h3>Contributors ✍️</h3>

This release contains contributions from (in alphabetical order):

Runor Agbaire,
Ali Asadi,
Astral Cai,
Yushao Chen,
Thomas Germain,
Jeffrey Kam,
Joseph Lee,
Anton Naim Ibrahim,
Luis Alfredo Nuñez Meneses,
Ashish Kanwar Singh,
Jake Zaia,
Hong-Sheng Zheng.

---

# Release 0.44.0

<h3>New features since last release</h3>

- Introduced a new Lightning-AMDGPU device, which uses Lightning-Kokkos specifically geared for AMD GPUs.
  [(#1300)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1300)
  [(#1305)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1305)

<h3>Improvements 🛠</h3>

- Added intermediate state cache in the adjoint-jacobian pipeline to eliminate
  a redundant forward pass computed during backward pass in `lightning.qubit`.
  [(#1312)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1312)

- Device VJP has been optimized to avoid unecessary copying of temporary statevectors.
  `lightning.qubit` also has additional optimizations when using only a single observable.
  [(#1311)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1311)

- Added handling for `qml.GlobalPhase` with zero-qubit target wires in `lightning.gpu`.
  Added support for `qml.GlobalPhase` with one controlled wire across state-vector devices.
  [(#1298)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1298)

- Added support for Python 3.14 wheel builds.
  [(#1294)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1294)

<h3>Breaking changes 💔</h3>

- MacOS x86 wheels are no longer built, and the PennyLane ecosystem will no longer support Intel MacOS platforms for v0.44. If needed, MacOS x86 wheels can be built from source. See the [PennyLane deprecations page](https://pennylane.ai/blog/2025/10/pennylane-release-0.43/#deprecations-and-breaking-changes-) for more information.
  [(#1287)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1287)

<h3>Bug fixes 🐛</h3>

- Fixed sampling with dynamically allocated and released qubits in Catalyst. The state vector is now reduced before measurements to correctly handle released qubits, ensuring `qml.sample()` and other measurement operations return correct results when using `qml.allocate()` and `qml.release()`.
  [(#1321)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1321)

- Corrected an issue in tests where a PennyLane operator was used within a QNode to compute a
  matrix, which would lead to incorrect queuing as of PennyLane
  pull request [#8131](https://github.com/PennyLaneAI/pennylane/pull/8131).
  [(#1292)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1292)

<h3>Internal changes ⚙️</h3>

- Added permissions to all GitHub Actions workflows.
  [(#1370)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1370)
  [(#1371)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1371)

- Updated references to Pennylane's `master` to reference `main`.
  [(#1351)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1351)

- Pinned NumPy to versions preceding 2.4 on CIs as `pyscf` is not compatible with the new version of NumPy yet.
  [(#1315)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1315)

- Updated references to the `transform` property of the `qml.transforms.core.Transform` and `qml.transforms.core.BoundTransform`.
  [(#1315)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1315)

- Updated references to `TransformProgram` with `CompilePipeline`
  [(#1310)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1310)

- Updated `wheel_linux_aarch64.yml` workflow to run on a Blacksmith Arm runner.
  [(#1307)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1307)

- Updated MacOS runner to use OSX 14.
  [(#1304)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1304)

- Temporarily increased GitHub action timeout limit to 90 min.
  [(#1303)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1303)
  [(#1301)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1301)

- Updated tests to accommodate new PennyLane MCM method validation.
  [(#1295)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1295)

- Pinned `black`, `pylint`, and `isort` versions in the requirement files.
  [(#1288)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1288)

- Updated Sphinx version to 8.1.
  [(#1291)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1291)

- Updated release script to use the Catalyst `rc` branch in CIs.
  [(#1285)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1285)

- Updated CIs to use GCC 13.
  [(#1249)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1249)

- Bumped the seed for pytests.
  [(#1276)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1276)

- `scipy-openblas32` dependency can be set manually when installing from source using the `ENABLE_SCIPY_OPENBLAS` cmake flag.
  [(#1220)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1220)

- Merged v0.43.0 rc branch to master.
  [(#1282)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1282)

- Removed the Catalyst version pin in stable CI tests.
  [(#1284)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1284)

- Updated `lightning.qubit` CI Python tests to use `rc` branch for testing release candidates.
  [(#1280)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1280)

- Bumped the version to 0.44.0-dev.
  [(#1272)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1272)

- Bumped release version for testing Docker.
  [(#1271)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1271)

<h3>Contributors ✍️</h3>

This release contains contributions from (in alphabetical order):

Runor Agbaire,
Ali Asadi,
Astral Cai,
Yushao Chen,
Joseph Lee,
Luis Alfredo Nuñez Meneses,
Andrija Paurevic,
David Wierichs,
Jake Zaia.

---

# Release 0.43.0

<h3>New features since last release</h3>

- Lightning devices now support executing circuits with dynamic qubit allocation with `qml.allocate`.
  [(#1255)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1255)

- Lightning devices now call the new `preprocess` method integrated with the graph decomposition system.
  [(#1251)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1251)

- Using `mcm_method="device"` on `lightning.qubit`, `lightning.kokkos` and `lightning.gpu`
  now resolves to the tree-traversal method.
  [(#1210)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1210)

<h3>Improvements 🛠</h3>

- Raise exception when calling normalize or collapse method with `lightning.qubit`, `lightning.kokkos` and `lightning.gpu` when norm is close to 0.
  [(#1257)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1257)

- Worksize preference in `cuTensorNet` can now be set and updated when using `lightning.tensor` device to reduce memory usage or improve stability.
  [(#1238)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1238)

- **Migrated to Nanobind for Python bindings**, replacing pybind11 to enhance performance, modularity, and build system efficiency.
  [(#1176)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1176)

  This migration includes comprehensive updates across all Lightning backends:

  - **Zero-copy measurement exchanges** for improved memory efficiency
    [(#1187)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1187)
  - **MPI and Adjoint Jacobian support** for distributed computing
    [(#1189)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1189)
  - **Lightning Qubit bindings** with enhanced performance
    [(#1198)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1198)
  - **Lightning Kokkos bindings** for heterogeneous computing
    [(#1213)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1213)
  - **Lightning GPU bindings** with CUDA optimization
    [(#1184)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1184)
  - **Lightning Tensor bindings** for tensor network simulations
    [(#1206)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1206)

  For compatibility with PyTorch, reference leak warnings for nanobind are disabled
  [(#1266)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1266)

- Added support for `GlobalPhase` with zero-qubit Lightning devices. Currently, only the `lightning.qubit` and `lightning.kokkos` backends support zero-qubit initialization.
  [(#1205)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1205)

- Skipped Identity operation in `lightning.qubit` and removed assert for applying Identity gate not equal to 1 wire.
  [(#1212)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1212)

- Updated `test_device.py` to no longer mutate an execution configuration for testing.
  [(#1242)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1242)

<h3>Breaking changes 💔</h3>

- `LightningBase.eval_jaxpr` no longer uses `self.shots`; instead, it takes a keyword argument `shots`.
  [(#1243)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1243)

- No longer squeezes out singleton dimensions from samples in accordance with a breaking change in
  PennyLane. See PennyLane PR [(#7944)](https://github.com/PennyLaneAI/pennylane/pull/7944) for
  more information.
  [(#1226)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1226)
  [(#1246)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1246)

- Dropped support for Python 3.10. Supported Python versions are now 3.11, 3.12 and 3.13.
  [(#1224)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1224)

- Dropped testing support for `tensorflow` interface after deprecation in Pennylane.
  [(#1225)](github.com/PennyLaneAI/pennylane-lightning/pull/1225)

<h3>Deprecations 👋</h3>

- Specifying `shots` at `qml.device` initialization is deprecated. Instead, use `qml.set_shots` to configure shots for a specific QNode.
   [(#1221)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1221)

<h3>Documentation 📝</h3>

- Updated Lightning-Kokkos installation instructions to include `Kokkos_ENABLE_COMPLEX_ALIGN=OFF`.
  [(#1256)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1256)

- Added missing `Kernel performance tuning` documentation page to the AVX2/AVX512 kernels index for improved discoverability.
  [(#1217)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1217)

<h3>Bug fixes 🐛</h3>

- Using `postselect_mode="fill-shots"` with `mcm_method="one-shot"` or `"tree-traversal"` has been disallowed, as it produces incorrect results where the correlation between measurements is not preserved.
  [(#1274)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1274)

- Setting device with seed now produces deterministic measurement for MCMC.
  [(#1252)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1252)

- **CHANGE REVERTED:** Updated stopping condition for `qml.ops.op_math.SProd` and `qml.ops.op_math.Exp`, in all devices, after breaking changes upstream.
  Was instead fixed in PennyLane and change was reverted.
  [(#1239)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1239)
  [(#1246)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1246)

- Setup the correct PL version for stable-stable test with `lightning.gpu` with MPI.
  [(#1237)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1237)

<h3>Internal changes ⚙️</h3>

- Updated test to skip MCM test for `lightning.tensor` and fix seed for deterministic test.
  [(#1281)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1281)

- Updated GitHub Actions to produce the release candidate wheels for all supported Python versions for MacOS-ARM.
  [(#1273)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1273)

- Updated GitHub Actions to produce the release candidate wheels for all supported Python versions.
  [(#1264)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1264)

- Support building `lightning.gpu` and `lightning.tensor` from source with CUDA 13.
  [(#1267)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1267)

- Removed unnecessary `std::move` in `cuGates_host`.
  [(#1263)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1263)

- Pinned GitHub CI temporarily to the stable version to use Catalyst release v0.12.0.
  [(#1259)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1259)

- Updated Catalyst's QuantumDevice interface and downstream Qubit Manager to Lightning in preparation for dynamic qubit allocation functionality.
  [(#1254)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1254)
  [(#1258)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1258)
  [(#1260)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1260)

- Updated Release script for bumping the minimum version for PennyLane.
  [(#1253)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1253)

- Updated Python to 3.12 and CIBuildWheel to 3.1.4 for CI.
  [(#1248)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1248)

- Updated decomposition stopping condition to no longer convert `C(SProd)` and `C(Exp)` to Qubit Unitary, since PennyLane can decompose these operators after [PR 8133](https://github.com/PennyLaneAI/pennylane/pull/8133).
  [(#1247)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1247)

- Removed `--no-deps` for Lightning Qubit CI tests for stable version.
  [(#1245)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1245)

- Ported Linux based GitHub Actions workflows from using the GitHub 4vcpu large runner to blacksmith 4vcpu runner.
  [(#1241)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1241)

- Added script to automate the release process.
  [(#1231)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1231)

- Stopped the wheels creation for no arch if the PR is draft.
  [(#1233)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1233)

- Adjusted where the MCMC config validation occurs, from initialization to preprocess.
  [(#1222)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1222)

- Replaced `DefaultExecutionConfig` with `ExecutionConfig()` across the Lightning Python device APIs.
  [(#1185)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1185)

- Updated tests with `circuit(..., shots=...)` to use `qml.set_shots` to ensure compatibility with the latest version of PennyLane.
  [(#1216)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1216)

- Used `pennylane.exceptions` for custom PennyLane exceptions across Lightning Python code.
  [(#1215)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1215)

- Switched off the PLxPR integration tests by removing JAX dependency from requirements files.
  [(#1214)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1214)

- Updated JAX version from 0.6.0 to 0.6.2, keeping the same version as PennyLane and Catalyst
  [(#1200)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1200)

- Removed FIXMEs for pinning jax & catalyst 0.11.0 for CI testing stable version.
  [(#1211)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1211)

- Increased minimum version of `pytest` within requirements files to `8.4.1`.
  [(#1207)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1207)

- Merged the `v0.42.0_rc_merge` branch to the `master` and bumped the version.
  [(#1209)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1209)

<h3>Contributors ✍️</h3>

This release contains contributions from (in alphabetical order):

Ali Asadi,
Astral Cai,
Yushao Chen,
Amintor Dusko,
David Ittah,
Christina Lee,
Joseph Lee,
Rashid N H M,
Anton Naim Ibrahim,
Luis Alfredo Nuñez Meneses,
Andrija Paurevic,
Justin Pickering,
Marc Vandelle,
Paul Haochen Wang,
Jake Zaia.

---

# Release 0.42.0

<h3>New features since last release</h3>

- Added distributed simulation using MPI to the `lightning.kokkos` device,
  enabling larger quantum circuits by distributing workloads across multiple CPUs or GPUs.
  [(#1114)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1114)

- Mid-circuit measurements using the tree-traversal algorithm are now supported
  in the `lightning.qubit`, `lightning.kokkos` and `lightning.gpu` devices,
  providing both significant memory savings and sampling efficiency!
  [(#1166)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1166)

<h3>Improvements 🛠</h3>

- Lightning devices can now accept a `seed` argument to enable deterministic shots measurements.
  [(#1171)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1171)

- PennyLane-Lightning is compatible with JAX version 0.5.3+.
  [(#1152)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1152)
  [(#1161)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1161)

- Refactored `MPIManager` class from `lightning.gpu` to base class.
  [(#1162)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1162)

<h3>Breaking changes 💔</h3>

- The `LightningBaseStateVector`, `LightningBaseAdjointJacobian`, `LightningBaseMeasurements`,
  `LightningInterpreter` and `QuantumScriptSerializer` base classes now can be found at `pennylane_lightning.lightning_base`.
  The new `lightning_base` module further enables the relocation of core files from `pennylane_lightning/core/src/*` to `pennylane_lightning/core/*`.
  The license classifier and `project.license` as a TOML table are deprecated in favor of a SPDX license expression and removed in `pyproject.toml`.
  To speedup the recompilation of C++ source code, `ccache` is also added to `Makefile`.
  [(#1098)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1098)

- Updated `pyproject` to adhere to PyPA binary distribution format for built wheels.
  [(#1193)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1193)

<h3>Deprecations 👋</h3>

- Added and subsequently removed native support for `MultiControlledX` gates in `lightning.tensor`.
  [(#1169)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1169)
  [(#1183)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1183)

<h3>Documentation 📝</h3>

- Converted the `README` to markdown (as in the `pennylane` and `catalyst` repositories), and added a header image.
  [(#1139)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1139)
  [(#1141)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1141)
  [(#1142)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1142)

- Edited and prepared `CHANGELOG.md` for the release `v0.42.0`.
  [(#1199)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1199)
  [(#1204)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1204)

- Fixed typo in `lightning.gpu` documentation adjoint-jacobian section.
  [(#1179)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1179)

<h3>Bug fixes 🐛</h3>

- Fixed the implementation of multi-controlled gates with a single target wire for arbitrary control values in `lightning.tensor`.
  [(#1169)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1169)

- Updated requirements to only download JAX version 0.5.3 for non-X86 MacOS.
  [(#1163)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1163)

- Fixed Docker build for `lighting.kokkos` with ROCM library for AMD GPUs. Updated ROCM from 5.7 to 6.2.4.
  [(#1158)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1158)

- Fixed use of Torch with `AmplitudeEmbedding` by applying `qml.broadcast_expand` before decomposition in the preprocessing stage.
  [(#1175)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1175)

<h3>Internal changes ⚙️</h3>

- Updated tests with `device(..., shots=...)` to use `qml.set_shots` to ensure compatibility with the latest version of PennyLane.
  [(#1173)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1173)

- Fixed `applyMultiRZ` for `lightning.kokkos` device to use Kokkos function instead of lambda.
  [(#1194)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1194)

- Enabled `AmplitudeEmbedding` Python tests for `lightning.kokkos` and `lightning.gpu` devices.
  [(#1192)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1192)

- Updated docker build CI for stable version to use v0.41.1.
  [(#1188)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1188)

- Removed flaky tests and added random seeding to measurement tests.
  [(#1172)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1172)
  [(#1196)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1196)

- Improved CI to use local catalyst repository instead of fetching on Github CI.
  [(#1164)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1164)

- Updated the Lightning build dependencies.
  [(#1168)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1168)

- Updated dev requirements to use JAX version 0.6.0 for CI tests.
  [(#1161)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1161)

- Updated stable requirements to use JAX version 0.4.28 for CI tests.
  [(#1160)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1160)

- Bumped `readthedocs` Github action runner to use Ubuntu-24.04.
  [(#1151)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1151)

- Updated the `clang-format` and `clang-tidy` versions to v20 for compatibility with Catalyst.
  [(#1153)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1153)

- Removed `max_workers` argument for `default.qubit` device in Python tests to reduce CI testing time.
  [(##1174)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1174)

- Bumped Github action runner to use `Ubuntu-24.04` or `Ubuntu-latest`.
  Fixed all `ubuntu-latest` action runners to `ubuntu-24.04`.
  [(#1167)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1167)

- Merged the `v0.41.0-rc` branch to the `master` and bumped the version.
  [(#1132)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1132)

<h3>Contributors ✍️</h3>

This release contains contributions from (in alphabetical order):

Runor Agbaire,
Ali Asadi,
Yushao Chen,
Amintor Dusko
Christina Lee,
Joseph Lee,
Mehrdad Malekmohammadi,
Anton Naim Ibrahim,
Luis Alfredo Nuñez Meneses,
Mudit Pandey,
Shuli Shu,
Marc Vandelle,
Jake Zaia

---

# Release 0.41.1

<h3>Breaking changes 💔</h3>

- Build Catalyst Lightning plugins against Catalyst Runtime v0.11.0.
  [(#1148)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1148)

<h3>Documentation 📝</h3>

- `pennylane.ai` search is enabled, so users are redirected to the PennyLane search page from the PennyLane-Lightning docs.
  [(#1135)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1135)

- Fix doxygen doc builds for `AVXCommon::FuncReturn`.
  [(#1134)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1134)

- Move the installation sections from `README.rst` to dedicated pages.
  [(#1131)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1131)

<h3>Internal changes ⚙️</h3>

- Updates for depending deprecations to `Observable`, `is_trainable`, and `AnyWires` in pennylane.
  [(#1138)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1138)
  [(#1146)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1146)

- Improve performance of computing expectation values of Pauli Sentences for `lightning.kokkos`.
  [(#1126)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1126)

- Import custom PennyLane errors from `pennylane.exceptions` rather than top-level.
  [(#1122)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1122)

- Added flags to all Codecov reports and a default carryforward flag for all flags.
  [(1144)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1144)

- All Catalyst plugins have been updated to be compatible with the next version of Catalyst (v0.12) with changes to the `QuantumDevice` interface.
  [(#1143)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1143)
  [(#1147)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1147)

<h3>Contributors ✍️</h3>

This release contains contributions from (in alphabetical order):

Ali Asadi,
Amintor Dusko,
Andrew Gardhouse,
David Ittah,
Joseph Lee,
Anton Naim Ibrahim,
Luis Alfredo Nuñez Meneses,
Andrija Paurevic,

---

# Release 0.41.0

### New features since last release

* Add native support for `qml.PCPhase` for `lightning.qubit` and `lightning.gpu`.
  [(#1107)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1107)

* Integrate sparse kernels into the Lightning-Qubit dynamic dispatcher, enhance the Python layers, and expand the testing process for dense and sparse operations.
  [(#1094)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1094)

* Add `PSWAP` gate native implementation to PennyLane-Lightning devices.
  [(#1088)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1088)

* Implement new C++ kernels for efficient in-place multiplication of sparse matrices to state vectors, supporting both controlled and non-controlled gates, and add comprehensive tests for this new functionality.
  [(#1085)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1085)

* Add support for sparse `qml.QubitUnitary` gates for Lightning state-vector simulators.
  [(#1068)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1068)

* Lightning devices support dynamically allocated wires (e.g. `qml.device("lightning.qubit")`).
  [(#1043)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1043)

* Add support for Python 3.13 Lightning wheel builds.
  [(#1001)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1001)

* Add native `SX` and `C(SX)` gates to all lightning devices.
  [(#731)](https://github.com/PennyLaneAI/pennylane-lightning/pull/731)

### Breaking changes

* Update the minimum required version of PennyLane to `v0.40.0`.
  [(#1033)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1033)

### Improvements

* Install Pytorch 2.5.1 CPU in CIs and update `make python` command.
  [[#1118]](https://github.com/PennyLaneAI/pennylane-lightning/pull/1118)

* Update TF, Keras and Torch versions in the CIs based on PennyLane's pinned versions.
  [(#1112)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1112)

* Build Lightning-GPU and Lightning-Tensor wheels against Python 3.10 and 3.13 on non-release PRs.
  [(#1112)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1112)

* Use cuQuantum API for calculating expectation value of Pauli sentences in Lightning-GPU.
  [(#1104)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1104)

* Update CIs to use `requirements-tests.txt` instead of `requirements-dev.txt`.
  [(#1105)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1105)

* Hide internal C++ APIs in Lightning docs.
  [(#1096)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1096)

* Implement the `jaxpr_jvp` method to compute the jvp of a jaxpr using `lightning.qubit`.
  This method currently only support the adjoint differentiation method.
  [(#1087)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1087)
  [(#1106)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1106)

* Modify `expval` of named operators in Lightning-Qubit for in-place computation of expectation value, to avoid creating an intermediate statevector
  [(#1079)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/1079)
  [(#565)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/565)

* Device (`"lightning.qubit"`, `"lightning.gpu"`, `"lightning.kokkos"`) pre-processing is now included in the execution pipeline when program capture is enabled.
  [(#1084)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1084)

* Add semgrep/bandit security scanning for pull requests.
  [(#1100)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1100)

* Hide anonymous namespaces in Lightning docs.
  [(#1097)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1097)

* Expand test structure to efficiently handle sparse data.
  [(#1085)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1085)

* Remove redundant `reset_state` calls for circuit execution when state vector is freshly initialized.
  [(#1076)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1076)

* Introduce a generalized sparse gate selection system via the `_observable_is_sparse` method in the base measurement class, enabling future expansion for any number of sparse observables.
  [(#1068)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1068)

* Optimize the copy of a input state-vector into Lightning-GPU.
  [(#1071)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1071)

* Add new GitHub workflow to enable benchmarking within pull request.
  [(#1073)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1073)

* Fix wheel naming in Docker builds for `setuptools v75.8.1` compatibility.
  [(#1075)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1075)

* Use native C++ kernels for controlled-adjoint and adjoint-controlled of supported operations.
  [(#1063)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1063)

* In Lightning-Tensor, allow `qml.MPSPrep` to accept an MPS with `len(MPS) = n_wires-1`.
  [(#1064)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1064)

* Capture execution via `dev.eval_jaxpr` can now be used with `jax.jit` and `jax.vmap`.
  [(#1055)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1055)

* Add an `execution_config` keyword argument to `LightningBase.eval_jaxpr` to accommodate a Device API change.
  [(#1067)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1067)

* Remove the old device API references in the Lightning repo and test suite.
  [(#1057)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1057)

* Update GPU workflow to use the new self-hosted GPU runner infrastructure.
  [(#1061)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1061)

* Optimize MPO operation in `lightning.tensor`.
  [(#1054)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1054)

* Update `qml.ControlledQubitUnitary` tests following the latest updates in PennyLane.
  [(#1047)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1047)

* Remove unnecessary adjoint pytest skip for Lightning-Kokkos.
  [(#1048)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1048)

* Add `isort` to the precommit hook.
   [(#1052)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1052)

* Update source code to use `black` formatter 25.1.0.
  [(#1059)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1059)

* Replace the type checking using the property `return_type` of `MeasurementProcess` with direct `isinstance` checks.
  [(#1044)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1044)

* Update Lightning integration tests following the `gradient_kwargs` deprecation in Pennylane.
  [(#1045)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1045)

* Update `qml.MultiControlledX` tests following the latest updates in PennyLane.
  [(#1040)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1040)

* Merge the `v0.40.0-rc` branch to the master and bump version.
  [(#1038)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1038)

* Reduce the number of shots in the PennyLane Python tests on CIs, from 20k to 10k.
  [(#1046)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1046)

* Program transformed by `qml.defer_measurements` can be executed on `lightning.qubit`. Supports `ctrl` and `adjoint` with program capture in `lightning.qubit`.
  [(#1069)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1069)

### Documentation

* Modify `CHANGELOG.md` to prepare it for release v0.41.0
  [(#1117)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1117)

* Update install instructions for `lightning.gpu`.
  [(#1037)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1037)

### Bug fixes

* Fix the issue with decomposing controlled `qml.SProd` and `qml.Exp` operations.
  [(#1120)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1120)

* Fix the validation for all wires present after adding the extra wires from apply `mid_circuit_measurements`.
  [(#1119)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1119)

* Fix the issue with pip installing PennyLane (and Lightning-Qubit) on Windows.
  [(#1116)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1116)

* Fix the stable/stable issue with missing `pytest-split`.
  [(#1112)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1112)

* Add missing GH workflow step id, python setup, and virtual environment for aarch64 cuda.
  [(#1113)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1113)

* Fix the development wheel upload step for Python 3.13 by following the same syntax as for the other Python wheels.
  [(#1111)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1111)

* Add a workflow to run `label-external-pull-request` to label pull requests from external forks.
  [(#1110)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1110)

* Fix the `test_preprocess` test skip condition for `lightning.tensor`.
  [(#1092)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1092)

* Fix measurements with empty wires and operators for statevectors with dynamically allocated wires.
  [(#1081)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1081)

* Fix unit tests that were being skipped in `testApplyControlledPhaseShift`.
  [(#1083)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1083)

* Fix Github CI for aarch64 cuda to clean up after runs.
  [(#1074)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1074)

* Increase maximum time for aarch64-CUDA Github CI action.
  [(#1072)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1072)

* Fix `SyntaxWarning` from `is` with a literal in Python tests.
  [(#1070)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1070)

* Fix CI to collect Python code coverage for Lightning-Qubit and Lightning-Kokkos CPU.
  [(#1053)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1053)

* Upgrade the version of QEMU image to fix AARCH64 wheel action.
  [(#1056)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1056)

* Patch `MultiControlledX` tests to fix stable/latest failures after the v0.40.0 release.
  [(#1046)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1046)

* Update Github CI to use Ubuntu 24 and remove `libopenblas-base` package.
  [(#1041)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1041)

* Update the `eval_jaxpr` method to handle the new signatures for the `cond`, `while`, and `for` primitives.
  [(#1051)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1051)

### Contributors

This release contains contributions from (in alphabetical order):

Runor Agbaire,
Catalina Albornoz,
Ali Asadi,
Saeed Bohloul,
Astral Cai,
Yushao Chen,
Amintor Dusko,
Pietropaolo Frisoni,
Christina Lee,
Joseph Lee,
Rashid N H M,
Luis Alfredo Nuñez Meneses,
Lee J. O'Riordan,
Mudit Pandey,
Andrija Paurevic,
Alex Preciado,
Shuli Shu,
Jake Zaia

---

# Release 0.40.0

### New features since last release

* Add Exact Tensor Network (TN) C++ backend to Lightning-Tensor.
  [(#977)](https://github.com/PennyLaneAI/pennylane-lightning/pull/977)

* Add native N-controlled generators and adjoint support to `lightning.gpu`'s single-GPU backend.
  [(#970)](https://github.com/PennyLaneAI/pennylane-lightning/pull/970)

* Add a Catalyst-specific wrapping class for Lightning-Qubit.
  [(#960)](https://github.com/PennyLaneAI/pennylane-lightning/pull/960)
  [(#999)](https://github.com/PennyLaneAI/pennylane-lightning/pull/999)

* Add native N-controlled gate/matrix operations and adjoint support to `lightning.kokkos`.
  [(#950)](https://github.com/PennyLaneAI/pennylane-lightning/pull/950)

* Add native N-controlled gates support to `lightning.gpu`'s single-GPU backend.
  [(#938)](https://github.com/PennyLaneAI/pennylane-lightning/pull/938)

### Breaking changes

* Remove all instances of the legacy operator arithmetic (the `Hamiltonian` and `Tensor` deprecated classes in PennyLane).
  [(#994)](https://github.com/PennyLaneAI/pennylane-lightning/pull/994)
  [(#997)](https://github.com/PennyLaneAI/pennylane-lightning/pull/997)

* Remove all instances of `qml.QubitStateVector` as deprecated in PennyLane.
  [(#985)](https://github.com/PennyLaneAI/pennylane-lightning/pull/985)

### Improvements

* Add CI wheels checks for `aarch64` wheels of Lightning-GPU and Lightning-Tensor.
  [(#1031)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1031)

* Replace the `dummy_tensor_update` method with the `cutensornetStateCaptureMPS` API to ensure that applying gates is allowed after the `cutensornetStateCompute` call.
  [(#1028)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1028)

* Add unit tests for measurement with shots for Lightning-Tensor (`method="tn"`).
  [(#1027)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1027)

* Add CUDA dependencies to Lightning-GPU and Lightning-Tensor Python wheels.
  [(#1025)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1025)

* Update the python layer UI of Lightning-Tensor.
  [(#1022)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1022)

* Catalyst device interfaces support dynamic shots, and no longer parses the device init op's attribute dictionary for a static shots literal.
  [(#1017)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1017)

* Update the logic for enabling `grad_on_execution` during device execution.
  [(#1016)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1016)

* Reduce flaky test and increase test shots count.
  [(#1015)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1015)

* Add Python bindings for Lightning-Tensor (Exact Tensor Network).
  [(#1014)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1014)

* Reverse Lightning-Qubit generators vector insertion order.
  [(#1009)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1009)

* Update Kokkos version support to 4.5.
  [(#1007)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1007)

* Enable N-controlled gate and matrix support to `lightning.gpu` simulator for Catalyst.
  [(#1005)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1005)

* Generalize seeding mechanism for all measurements.
  [(#1003)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1003)

* `lightning.qubit`, `lightning.gpu`, and `lightning.kokkos` now define
  the `eval_jaxpr` method for integration with the experimental
  capture project.
  [(#1002)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1002)

* Update Kokkos version support to 4.4.1 and enable Lightning-Kokkos[CUDA] C++ tests on CI.
  [(#1000)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1000)

* Add C++ unit tests for Lightning-Tensor (Exact Tensor Network).
  [(#998)](https://github.com/PennyLaneAI/pennylane-lightning/pull/998)

* Add native BLAS support to the C++ layer via dynamic `scipy-openblas32` loading.
  [(#995)](https://github.com/PennyLaneAI/pennylane-lightning/pull/995)

* Update installation instruction for Lightning-GPU-MPI to explicitly ask users to add `path/to/libmpi.so` to the `LD_LIBRARY_PATH`. Update the runtime error message to ensure users know how to fix.
  [(#993)](https://github.com/PennyLaneAI/pennylane-lightning/pull/993)

* Update the Lightning TOML files for the devices to use the new schema for declaring device capabilities.
  [(#988)](https://github.com/PennyLaneAI/pennylane-lightning/pull/988)

* Optimize lightning.tensor by adding direct MPS sites data set with `qml.MPSPrep`.
  [(#983)](https://github.com/PennyLaneAI/pennylane-lightning/pull/983)

* Unify excitation gates memory layout to row-major for both Lightning-GPU and Lightning-Tensor.
  [(#959)](https://github.com/PennyLaneAI/pennylane-lightning/pull/959)

* Update the Lightning-Kokkos CUDA backend for compatibility with Catalyst.
  [(#942)](https://github.com/PennyLaneAI/pennylane-lightning/pull/942)

### Documentation

* Update and improve `README.rst` and documentations.
  [(#1035)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1035)

* Add the exact tensor network to the `README.rst` and update link to `HIP`.
  [(#1034)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1034)

* Add the exact tensor network to the Lightning-Tensor docs.
  [(#1021)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1021)

* Update Lightning-Tensor installation docs and usage suggestions.
  [(#979)](https://github.com/PennyLaneAI/pennylane-lightning/pull/979)

### Bug fixes

* Fix Python CUDA dependencies by adding path to `nvidia/nvjitlink/lib` to RPATH.
  [(#1031)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1031)

* Add `RTLD_NODELETE` flag to `dlopen` in order to mitigate the segfault issues for arm64-macos Catalyst support.
  [(#1030)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1030)

* Set RPATH with `@loader_path` instead of `$ORIGIN` for macOS.
  [(#1029)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1029)

* Update CUDA version to 12.4 for GPU tests on CI.
  [(#1023)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1023)

* Pin `jax[cpu]==0.4.28` for compatibility with PennyLane and Catalyst.
  [(#1019)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1019)

* Fix Lightning-Kokkos `[[maybe_unused]]` and `exp2` errors with hipcc.
  [(#1018)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1018)

* Fix Lightning-Kokkos editable mode path.
  [(#1010)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1010)

* Fix the missing `ninja` in Linux AARCH64 wheels recipe.
  [(#1007)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1007)

* Fix version switch condition the GPU workflow tests for LGPU and LKokkos.
  [(#1006)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1006)

* Fix issue with `lightning.gpu` Rot operation with adjoint.
  [(#1004)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1004)

* Fix the Lightning-Kokkos[CUDA] C++ API `cudaFree` segfaults in `applyMatrix`.
  [(#1000)](https://github.com/PennyLaneAI/pennylane-lightning/pull/1000)

* Fix issue with adjoint-jacobian of adjoint ops.
  [(#996)](https://github.com/PennyLaneAI/pennylane-lightning/pull/996)

* Fix the `upload-pypi` token issues for Linux and MacOS (x86_64 & AARCH64) wheels.
  [(#989)](https://github.com/PennyLaneAI/pennylane-lightning/pull/989)

* Fix Pennylane dependency branch (`v0.39_rc0` to `master`).
  [(#984)](https://github.com/PennyLaneAI/pennylane-lightning/pull/984)

* Fix PTM stable latest. Removing FIXME patch for v0.39.
  [(#982)](https://github.com/PennyLaneAI/pennylane-lightning/pull/982)

### Contributors

This release contains contributions from (in alphabetical order):

Ali Asadi,
Astral Cai,
Amintor Dusko,
Christina Lee,
Joseph Lee,
Anton Naim Ibrahim,
Luis Alfredo Nuñez Meneses,
Mudit Pandey,
Andrija Paurevic,
Shuli Shu,
Raul Torres,
Haochen Paul Wang

---

# Release 0.39.0

### New features since last release

* Add support for out-of-order `qml.probs` in `lightning.gpu`.
  [(#941)](https://github.com/PennyLaneAI/pennylane-lightning/pull/941)

* Add mid-circuit measurements support to `lightning.gpu`'s single-GPU backend.
  [(#931)](https://github.com/PennyLaneAI/pennylane-lightning/pull/931)

* Integrate Lightning-GPU with Catalyst so that hybrid programs can be seamlessly QJIT-compiled and executed on this device following `pip install pennylane-lightning-gpu`.
  [(#928)](https://github.com/PennyLaneAI/pennylane-lightning/pull/928)

* Add `qml.Projector` observable support via diagonalization to Lightning-GPU.
  [(#894)](https://github.com/PennyLaneAI/pennylane-lightning/pull/894)

* Add 1-target wire controlled gate support to `lightning.tensor`. Note that `cutensornet` only supports 1-target wire controlled gate as of `v24.08`. A controlled gate with more than 1 target wire should be converted to dense matrix.
  [(#880)](https://github.com/PennyLaneAI/pennylane-lightning/pull/880)

* Build and upload Lightning-Tensor wheels (x86_64, AARCH64) to PyPI.
  [(#862)](https://github.com/PennyLaneAI/pennylane-lightning/pull/862)
  [(#905)](https://github.com/PennyLaneAI/pennylane-lightning/pull/905)

* Add Matrix Product Operator (MPO) for all gates support to `lightning.tensor`. Note current C++ implementation only works for MPO sites data provided by users.
  [(#859)](https://github.com/PennyLaneAI/pennylane-lightning/pull/859)

* Add shots measurement support to `lightning.tensor`.
  [(#852)](https://github.com/PennyLaneAI/pennylane-lightning/pull/852)

* Lightning-GPU and Lightning-Kokkos migrated to the new device API.
  [(#853)](https://github.com/PennyLaneAI/pennylane-lightning/pull/853)
  [(#810)](https://github.com/PennyLaneAI/pennylane-lightning/pull/810)

### Breaking changes

* Update MacOS wheel build to 13.0 for X86_64 and ARM due to the deprecation of MacOS-12 CI runners.
  [(#969)](https://github.com/PennyLaneAI/pennylane-lightning/pull/969)

* Deprecate `initSV()` and add `resetStateVector()` from the C++ API Lightning-GPU. This is to remove the `reset_state` additional call in the Python layer.
  [(#933)](https://github.com/PennyLaneAI/pennylane-lightning/pull/933)

* Deprecate PI gates implementation in Lightning-Qubit. The PI gates were the first implementation of gate kernels in `lightning.qubit` using pre-computed indices, prior to the development of LM (less memory) and AVX kernels. This deprecation is in favour of reducing compilation time and ensuring that Lightning-Qubit only relies on LM kernels in the dynamic dispatcher across all platforms.
  [(#925)](https://github.com/PennyLaneAI/pennylane-lightning/pull/925)

* Remove PowerPC wheel build recipe for Lightning-Qubit.
  [(#902)](https://github.com/PennyLaneAI/pennylane-lightning/pull/902)

* Update MacOS wheel builds to require Monterey (12.0) or greater for x86_64 and ARM. This was required to update Pybind11 to the latest release (2.13.5) for enabling Numpy 2.0 support in Lightning.
  [(#901)](https://github.com/PennyLaneAI/pennylane-lightning/pull/901)

* Remove support for Python 3.9 for all Lightning simulators.
  [(#891)](https://github.com/PennyLaneAI/pennylane-lightning/pull/891)

### Improvements

* Update the `lightning.tensor` Python layer unit tests, as `lightning.tensor` cannot be cleaned up like other state-vector devices because the data is attached to the graph. It is recommended to use one device per circuit for `lightning.tensor`.
  [(#971)](https://github.com/PennyLaneAI/pennylane-lightning/pull/971)

* Add joint check for the N-controlled wires support in `lightning.qubit`.
  [(#949)](https://github.com/PennyLaneAI/pennylane-lightning/pull/949)

* Optimize `GlobalPhase` and `C(GlobalPhase)` gate implementation in `lightning.gpu`.
  [(#946)](https://github.com/PennyLaneAI/pennylane-lightning/pull/946)

* Add missing `liblightning_kokkos_catalyst.so` when building Lightning-Kokkos in editable installation.
  [(#945)](https://github.com/PennyLaneAI/pennylane-lightning/pull/945)

* Optimize the cartesian product to reduce the amount of memory necessary to set the `StatePrep` in Lightning-Tensor.
  [(#943)](https://github.com/PennyLaneAI/pennylane-lightning/pull/943)

* Update the `qml.probs` data-return in Lightning-GPU C++ API to align with other state-vector devices.
  [(#941)](https://github.com/PennyLaneAI/pennylane-lightning/pull/941)

* Add zero-state initialization to both `StateVectorCudaManaged` and `StateVectorCudaMPI` constructors to remove the `reset_state` in the Python layer ctor and refactor `setBasisState(state, wires)` in the C++ API.
  [(#933)](https://github.com/PennyLaneAI/pennylane-lightning/pull/933)

* Add `setStateVector(state, wire)` support to the Lightning-GPU C++ API.
  [(#930)](https://github.com/PennyLaneAI/pennylane-lightning/pull/930)

* The `generate_samples` methods of `lightning.qubit` and `lightning.kokkos` can now take in a seed number to make the generated samples deterministic. This can be useful when, among other things, fixing flaky tests in CI.
  [(#927)](https://github.com/PennyLaneAI/pennylane-lightning/pull/927)

* Remove dynamic decomposition rules for all Lightning devices.
  [(#926)](https://github.com/PennyLaneAI/pennylane-lightning/pull/926)

* Always decompose `qml.QFT` in all Lightning devices.
  [(#924)](https://github.com/PennyLaneAI/pennylane-lightning/pull/924)

* Uniform Python format to adhere PennyLane style.
  [(#924)](https://github.com/PennyLaneAI/pennylane-lightning/pull/924)

* Add the `ci:use-gpu-runner` GitHub label to `lightning.kokkos` GPU Testing CIs.
  [(#916)](https://github.com/PennyLaneAI/pennylane-lightning/pull/916)

* Update the test suite to remove deprecated code.
  [(#912)](https://github.com/PennyLaneAI/pennylane-lightning/pull/912)

* Merge `lightning.gpu` and `lightning.tensor` GPU tests in single Python and C++ CIs controlled by the `ci:use-gpu-runner` label.
  [(#911)](https://github.com/PennyLaneAI/pennylane-lightning/pull/911)

* Skip the compilation of Lightning simulators and development requirements to boost the build of public docs up to 5x.
  [(#904)](https://github.com/PennyLaneAI/pennylane-lightning/pull/904)

* Build Lightning wheels in `Release` mode to reduce the binary sizes.
  [(#903)](https://github.com/PennyLaneAI/pennylane-lightning/pull/903)

* Update Pybind11 to 2.13.5.
  [(#901)](https://github.com/PennyLaneAI/pennylane-lightning/pull/901)

* Migrate wheels artifacts to v4.
  [(#893)](https://github.com/PennyLaneAI/pennylane-lightning/pull/893)

* Update GitHub actions in response to a high-severity vulnerability.
  [(#887)](https://github.com/PennyLaneAI/pennylane-lightning/pull/887)

* Optimize and simplify controlled kernels in Lightning-Qubit.
  [(#882)](https://github.com/PennyLaneAI/pennylane-lightning/pull/882)

* Optimize gate cache recording for Lightning-Tensor C++ API.
  [(#879)](https://github.com/PennyLaneAI/pennylane-lightning/pull/879)

* Unify Lightning-Kokkos and Lightning-Qubit devices under a Lightning-Base abstracted class.
  [(#876)](https://github.com/PennyLaneAI/pennylane-lightning/pull/876)

* Smarter defaults for the `split_obs` argument in the serializer. The serializer splits linear combinations into chunks instead of all their terms.
  [(#873)](https://github.com/PennyLaneAI/pennylane-lightning/pull/873/)

* Prefer `tomlkit` over `toml` for building Lightning wheels, and choose `tomli` and `tomllib` over `toml` when installing the package.
  [(#857)](https://github.com/PennyLaneAI/pennylane-lightning/pull/857)

* Lightning-Kokkos gains native support for the `PauliRot` gate.
  [(#855)](https://github.com/PennyLaneAI/pennylane-lightning/pull/855)

### Documentation

* Update Lightning-Tensor installation docs and usage suggestions.
  [(#971)](https://github.com/PennyLaneAI/pennylane-lightning/pull/971)
  [(#972)](https://github.com/PennyLaneAI/pennylane-lightning/pull/971)

* Update `README.rst` installation instructions for `lightning.gpu` and `lightning.tensor`.
  [(#957)](https://github.com/PennyLaneAI/pennylane-lightning/pull/957)

* Update `lightning.tensor` documentation to include all the new features added since pull request #756. The new features are: 1. Finite-shot measurements; 2. Expval-base quantities; 3. Support for `qml.state()` and `qml.stateprep()`; 4. Support for all gates support via Matrix Product Operator (MPO).
  [(#909)](https://github.com/PennyLaneAI/pennylane-lightning/pull/909)

### Bug fixes

*  Fix Lightning Kokkos test_device for `kokkos_args` fail for MacOS due to `np.complex256`
  [(#974)](https://github.com/PennyLaneAI/pennylane-lightning/pull/974)

*  Fix PTM stable-latest related to `default.qubit.legacy` and the `latest` flag usage.
  [(#961)](https://github.com/PennyLaneAI/pennylane-lightning/pull/961)
  [(#966)](https://github.com/PennyLaneAI/pennylane-lightning/pull/966)

* Fix build failure for Lightning-Kokkos editable installation on MacOS due to `liblightning_kokkos_catalyst.so` copy and `liblightning_kokkos_catalyst.so` not copied to correct build path for editable installation.
  [(#947)](https://github.com/PennyLaneAI/pennylane-lightning/pull/947)
  [(#968)](https://github.com/PennyLaneAI/pennylane-lightning/pull/968)

* Add concept restriction to ensure `ConstMult` inline function only hit with arithmetic-values times complex values. Fixes build failures with the test suite when enabling OpenMP, and disabling BLAS and Python under clang.
  [(#936)](https://github.com/PennyLaneAI/pennylane-lightning/pull/936)

* Bug fix for `applyMatrix` in Lightning-Tensor. Matrix operator data is not stored in the `cuGateCache` object to support `TensorProd` obs with multiple `Hermitian` obs.
  [(#932)](https://github.com/PennyLaneAI/pennylane-lightning/pull/932)

* Bug fix for `_pauli_word` of `QuantumScriptSerializer`. `_pauli_word` can process `PauliWord` object: `I`.
  [(#919)](https://github.com/PennyLaneAI/pennylane-lightning/pull/919)

* Bug fix for analytic `qml.probs` in the Lightning-Tensor C++ API.
  [(#906)](https://github.com/PennyLaneAI/pennylane-lightning/pull/906)

### Contributors

This release contains contributions from (in alphabetical order):

Runor Agbaire, Ali Asadi, Amintor Dusko, Diego Guala, Joseph Lee, Luis Alfredo Nuñez Meneses, Vincent Michaud-Rioux, Lee J. O'Riordan, Mudit Pandey, Shuli Shu, Haochen Paul Wang

---

# Release 0.38.0

### New features since last release

* Add `qml.StatePrep()` and `qml.QubitStateVector()` support to `lightning.tensor`.
  [(#849)](https://github.com/PennyLaneAI/pennylane-lightning/pull/849)

* Add analytic `qml.probs()` measurement support to `lightning.tensor`.
  [(#830)](https://github.com/PennyLaneAI/pennylane-lightning/pull/830)

* Add `qml.state()` measurement support to `lightning.tensor`.
  [(#827)](https://github.com/PennyLaneAI/pennylane-lightning/pull/827)

* Add Lightning-GPU Linux (AArch64 + GraceHopper) wheels to PyPI.
  [(#815)](https://github.com/PennyLaneAI/pennylane-lightning/pull/815)

* Add `var` support to `lightning.tensor`. Note that `var` support is added via `obs**2` and this implementation scales as `O(num_obs**2)`.
  [(#804)](https://github.com/PennyLaneAI/pennylane-lightning/pull/804)

### Breaking changes

* Update python packaging to follow PEP 517/518/621/660 standards.
  [(#832)](https://github.com/PennyLaneAI/pennylane-lightning/pull/832)

* Add `getData()` in the `lightning.tensor` C++ backend. Users are responsible for ensuring sufficient host memory is allocated for the full state vector.
  [(#827)](https://github.com/PennyLaneAI/pennylane-lightning/pull/827)

* Remove `NDpermuter.hpp` which is no longer required.
  [(#795)](https://github.com/PennyLaneAI/pennylane-lightning/pull/795)

* Remove temporary steps from the CI, such as downgrading Scipy to <1.14 and installing Kokkos v4.2 for `lightning-version == 'stable'`.
  [(#792)](https://github.com/PennyLaneAI/pennylane-lightning/pull/792)

* Do not run GPU tests and Docker workflows on release.
  [(#788)](https://github.com/PennyLaneAI/pennylane-lightning/pull/788)

* Update python packaging to follow PEP 517/518/621/660 standards.
  [(#832)](https://github.com/PennyLaneAI/pennylane-lightning/pull/832)

### Improvements

* Updated calls of ``size_t`` to ``std::size_t`` everywhere.
  [(#816)](https://github.com/PennyLaneAI/pennylane-lightning/pull/816)

* Update Lightning tests to support the generalization of basis state preparation.
  [(#864)](https://github.com/PennyLaneAI/pennylane-lightning/pull/864)

* Add `SetState` and `SetBasisState` to `Lightning-KokkosSimulator`.
  [(#861)](https://github.com/PennyLaneAI/pennylane-lightning/pull/861)

* Remove use of the deprecated `Operator.expand` in favour of `Operator.decomposition`.
  [(#846)](https://github.com/PennyLaneAI/pennylane-lightning/pull/846)

* The `setBasisState` and `setStateVector` methods of `StateVectorLQubit` and `StateVectorKokkos` are overloaded to support PennyLane-like parameters.
  [(#843)](https://github.com/PennyLaneAI/pennylane-lightning/pull/843)

* Move `setBasisState`, `setStateVector` and `resetStateVector` from `StateVectorLQubitManaged` to `StateVectorLQubit`.
  [(#841)](https://github.com/PennyLaneAI/pennylane-lightning/pull/841)

* Update `generate_samples` in Lightning-Kokkos and Lightning-GPU to support `qml.measurements.Shots` type instances.
  [(#839)](https://github.com/PennyLaneAI/pennylane-lightning/pull/839)

* Add a Catalyst-specific wrapping class for Lightning Kokkos.
  [(#837)](https://github.com/PennyLaneAI/pennylane-lightning/pull/837)
  [(#770)](https://github.com/PennyLaneAI/pennylane-lightning/pull/770)

* Lightning-Qubit natively supports the `PauliRot` gate.
  [(#834)](https://github.com/PennyLaneAI/pennylane-lightning/pull/834)

* Multiple calls to the `append_mps_final_state()` API is allowed in `lightning.tensor`.
  [(#830)](https://github.com/PennyLaneAI/pennylane-lightning/pull/830)

* Add `initial_state_prep` option to Catalyst TOML file.
  [(#826)](https://github.com/PennyLaneAI/pennylane-lightning/pull/826)

* `ENABLE_LAPACK` is `OFF` by default for all Lightning backends.
  [(#825)](https://github.com/PennyLaneAI/pennylane-lightning/pull/825)

* Update `ctrl_decomp_zyz` tests with `len(control_wires) > 1`.
  [(#821)](https://github.com/PennyLaneAI/pennylane-lightning/pull/821)

* Update the Catalyst-specific wrapping class for Lightning Kokkos to track Catalyst's new support for MCM seeding.
  [(#819)](https://github.com/PennyLaneAI/pennylane-lightning/pull/819)

* Replace ``size_t`` by ``std::size_t`` everywhere.
  [(#816)](https://github.com/PennyLaneAI/pennylane-lightning/pull/816/)

* Shot batching is made more efficient by executing all the shots in one go on Lightning-Qubit.
  [(#814)](https://github.com/PennyLaneAI/pennylane-lightning/pull/814)

* Lightning-Qubit calls `generate_samples(wires)` on a minimal subset of wires when executing in finite-shot mode.
  [(#813)](https://github.com/PennyLaneAI/pennylane-lightning/pull/813)

* Update `LightingQubit.preprocess` to work with changes to preprocessing for mid-circuit measurements.
  [(#812)](https://github.com/PennyLaneAI/pennylane-lightning/pull/812)

* Avoid unnecessary memory reset in Lightning-Qubit's state vector class constructor.
  [(#811)](https://github.com/PennyLaneAI/pennylane-lightning/pull/811)

* Add `generate_samples(wires)` support in Lightning-Qubit, which samples faster for a subset of wires.
  [(#809)](https://github.com/PennyLaneAI/pennylane-lightning/pull/809)

* Optimize the OpenMP parallelization of Lightning-Qubit's `probs` for all number of targets.
  [(#807)](https://github.com/PennyLaneAI/pennylane-lightning/pull/807)

* Optimize `probs(wires)` of Lightning-Kokkos using various kernels. Which kernel is to be used depends on the device, number of qubits and number of target wires.
  [(#802)](https://github.com/PennyLaneAI/pennylane-lightning/pull/802)

* Add GPU device compute capability check for Lightning-Tensor.
  [(#803)](https://github.com/PennyLaneAI/pennylane-lightning/pull/803)

* Refactor CUDA utils Python bindings to a separate module.
  [(#801)](https://github.com/PennyLaneAI/pennylane-lightning/pull/801)

* Parallelize Lightning-Qubit `probs` with OpenMP when using the `-DLQ_ENABLE_KERNEL_OMP=1` CMake argument.
  [(#800)](https://github.com/PennyLaneAI/pennylane-lightning/pull/800)

* Implement `probs(wires)` using a bit-shift implementation akin to the gate kernels in Lightning-Qubit.
  [(#795)](https://github.com/PennyLaneAI/pennylane-lightning/pull/795)

* Enable setting the PennyLane version when invoking, for example, `make docker-build version=master pl_version=master`.
  [(#791)](https://github.com/PennyLaneAI/pennylane-lightning/pull/791)

### Documentation

* The installation instructions for all lightning plugins have been improved.
  [(#858)](https://github.com/PennyLaneAI/pennylane-lightning/pull/858)
  [(#851)](https://github.com/PennyLaneAI/pennylane-lightning/pull/851)

* Updated the README and added citation format for Lightning arXiv preprint.
  [(#818)](https://github.com/PennyLaneAI/pennylane-lightning/pull/818)

### Bug fixes

* Point to the right Lightning root folder independently from the invocation location, when configuring the project.
  [(#874)](https://github.com/PennyLaneAI/pennylane-lightning/pull/874)

* Update dependencies and `build` command options following changes in the build system.
  [(#863)](https://github.com/PennyLaneAI/pennylane-lightning/pull/863)

* Replace structured bindings by variables in `GateImplementationsLM.hpp`.
  [(#856)](https://github.com/PennyLaneAI/pennylane-lightning/pull/856)

* Remove wrong `-m` when calling `setup.py`.
  [(#854)](https://github.com/PennyLaneAI/pennylane-lightning/pull/854)

* Fix plugin-test-matrix CI/CD workflows.
  [(#850)](https://github.com/PennyLaneAI/pennylane-lightning/pull/850)

* Set the `immutable` parameter value as `false` for the `cutensornetStateApplyTensorOperator` to allow the following `cutensornetStateUpdateTensorOperator` call.
  [(#845)](https://github.com/PennyLaneAI/pennylane-lightning/pull/845)

* Fix cuQuantum SDK path pass-though in CMake.
  [(#831)](https://github.com/PennyLaneAI/pennylane-lightning/pull/831)

* Fix CUDA sync issues on AArch64 + GraceHopper.
  [(#823)](https://github.com/PennyLaneAI/pennylane-lightning/pull/823)

* Check for the number of wires for Hermitian observables in Lightning-Tensor. Only 1-wire Hermitian observables are supported as of `cuTensorNet-v24.03.0`.
  [(#806)](https://github.com/PennyLaneAI/pennylane-lightning/pull/806)

* Set `PL_BACKEND` for the entire `build-wheel-lightning-gpu` Docker-build stage to properly build the Lightning-GPU wheel.
  [(#791)](https://github.com/PennyLaneAI/pennylane-lightning/pull/791)

* Fix conditions for skipping build & push steps in the Docker build workflows.
  [(#790)](https://github.com/PennyLaneAI/pennylane-lightning/pull/790)

* Downgrade Scipy on Lightning stable version tests.
  [(#783)](https://github.com/PennyLaneAI/pennylane-lightning/pull/783)

* Fix checkout command in test workflows for rc branches.
  [(#777)](https://github.com/PennyLaneAI/pennylane-lightning/pull/777)

* Point to the right Lightning root folder independently from the invocation location, when configuring the project.
  [(#874)](https://github.com/PennyLaneAI/pennylane-lightning/pull/874)

### Contributors

This release contains contributions from (in alphabetical order):

Ali Asadi, Astral Cai, Ahmed Darwish, Amintor Dusko, Vincent Michaud-Rioux, Luis Alfredo Nuñez Meneses, Erick Ochoa Lopez, Lee J. O'Riordan, Mudit Pandey, Shuli Shu, Raul Torres, Paul Haochen Wang

---

# Release 0.37.0

### New features since last release

* Implement Python interface to the `lightning.tensor` device.
  [(#748)](https://github.com/PennyLaneAI/pennylane-lightning/pull/748)

* Add `inverse` support for gate operations in `lightning.tensor` in the C++ layer.
  [(#753)](https://github.com/PennyLaneAI/pennylane-lightning/pull/753)

* Add `observable` and `expval` support to the `cutensornet`-backed `lightning.tensor` C++ layer.
  [(#728)](https://github.com/PennyLaneAI/pennylane-lightning/pull/728)

* Add gate support to `cutensornet`-backed `lightning.tensor` C++ layer.
  [(#718)](https://github.com/PennyLaneAI/pennylane-lightning/pull/718)

* Add `cutensornet`-backed `MPS` C++ layer to `lightning.tensor`.
  [(#704)](https://github.com/PennyLaneAI/pennylane-lightning/pull/704)

* Add support for `C(BlockEncode)` to Lightning devices.
  [(#743)](https://github.com/PennyLaneAI/pennylane-lightning/pull/743)

### Breaking changes

* Removed the `QuimbMPS` class and the corresponding backend from `lightning.tensor`.
  [(#737)](https://github.com/PennyLaneAI/pennylane-lightning/pull/737)

* Changed the name of `default.tensor` to `lightning.tensor` with the `quimb` backend.
  [(#730)](https://github.com/PennyLaneAI/pennylane-lightning/pull/730)

* `dynamic_one_shot` uses shot-vectors in the auxiliary tape to tell the device how many times to repeat the tape. Lightning-Qubit is updated accordingly.
  [(#724)](https://github.com/PennyLaneAI/pennylane-lightning/pull/724)

* `dynamic_one_shot` deals with post-selection during the post-processing phase, so Lightning-Qubit does not return `None`-valued measurements for mismatching samples anymore.
  [(#720)](https://github.com/PennyLaneAI/pennylane-lightning/pull/720)

### Improvements

* Release candidate branches automatically use the new large GitHub runner pool.
  [(#769)](https://github.com/PennyLaneAI/pennylane-lightning/pull/769)

* Lightning-Kokkos dev wheels for MacOS (x86_64, ARM64) and Linux (AArch64) are uploaded to TestPyPI upon merging a pull request.
  [(#765)](https://github.com/PennyLaneAI/pennylane-lightning/pull/765)

* Lightning-Kokkos Linux (x86_64) dev wheels are pushed to [Test PyPI](https://test.pypi.org/project/PennyLane-Lightning-Kokkos/) upon merging a pull request.
  [(#763)](https://github.com/PennyLaneAI/pennylane-lightning/pull/763)

* Change the type of tensor network objects passed to `ObservablesTNCuda` and `MeasurementsTNCuda` classes from `StateTensorT` to `TensorNetT`.
  [(#759)](https://github.com/PennyLaneAI/pennylane-lightning/pull/759)

* Silence `NDPermuter` linting warnings.
  [(#750)](https://github.com/PennyLaneAI/pennylane-lightning/pull/750)

* Rationalize MCM tests, removing most end-to-end tests from the native MCM test file, but keeping one that validates multiple mid-circuit measurements with any allowed return.
  [(#754)](https://github.com/PennyLaneAI/pennylane-lightning/pull/754)

* Rename `lightning.tensor` C++ libraries.
  [(#755)](https://github.com/PennyLaneAI/pennylane-lightning/pull/755)

* Set `state_tensor` as `const` for the `MeasurementTNCuda` class.
  [(#753)](https://github.com/PennyLaneAI/pennylane-lightning/pull/753)

* Updated Kokkos version and support to 4.3.01.
  [(#725)](https://github.com/PennyLaneAI/pennylane-lightning/pull/725)

* Lightning-Kokkos' functors are rewritten as functions wrapping around generic gate and generator functors templated over a coefficient interaction function. This reduces boilerplate while clarifying how the various kernels differ from one another.
  [(#640)](https://github.com/PennyLaneAI/pennylane-lightning/pull/640)

* Update C++ and Python GitHub actions names to include the matrix info.
  [(#717)](https://github.com/PennyLaneAI/pennylane-lightning/pull/717)

* Remove `CPhase` in favour of `CPhaseShift` in Lightning devices.
  [(#717)](https://github.com/PennyLaneAI/pennylane-lightning/pull/717)

* The various OpenMP configurations of Lightning-Qubit are tested in parallel on different Github Actions runners.
  [(#712)](https://github.com/PennyLaneAI/pennylane-lightning/pull/712)

* Update Linux wheels to use `manylinux_2_28` images.
  [(#667)](https://github.com/PennyLaneAI/pennylane-lightning/pull/667)

* Add support for `qml.expval` and `qml.var` in the `lightning.tensor` device for the `quimb` interface and the MPS method.
  [(#686)](https://github.com/PennyLaneAI/pennylane-lightning/pull/686)

* Changed the name of `lightning.tensor` to `default.tensor` with the `quimb` backend.
  [(#719)](https://github.com/PennyLaneAI/pennylane-lightning/pull/719)

* `lightning.qubit` and `lightning.kokkos` adhere to user-specified mid-circuit measurement configuration options.
  [(#736)](https://github.com/PennyLaneAI/pennylane-lightning/pull/736)

* Patch the C++ `Measurements.probs(wires)` method in Lightning-Qubit and Lightning-Kokkos to `Measurements.probs()` when called with all wires.
  This will trigger a more optimized implementation for calculating the probabilities of the entire system.
  [(#744)](https://github.com/PennyLaneAI/pennylane-lightning/pull/744)

* Remove the daily schedule from the "Compat Check w/PL - release/release" GitHub action.
  [(#746)](https://github.com/PennyLaneAI/pennylane-lightning/pull/746)

* Remove the required `scipy` config file for Lightning-Qubit. The support is now maintained by passing `SCIPY_LIBS_PATH` to the compiler.
  [(#775)](https://github.com/PennyLaneAI/pennylane-lightning/pull/775)

### Documentation

* Add installation instructions and documentation for `lightning.tensor`.
  [(#756)](https://github.com/PennyLaneAI/pennylane-lightning/pull/756)

### Bug fixes

* Don't route `probs(wires=[])` to `probs(all_wires)` in Lightning-Kokkos.
  [(#762)](https://github.com/PennyLaneAI/pennylane-lightning/pull/762)

* `ControlledQubitUnitary` is present in the Python device but not the TOML files. It is added to the decomposition gates since it can be implemented in its alternate form of `C(QubitUnitary)`.
  [(#767)](https://github.com/PennyLaneAI/pennylane-lightning/pull/767)

* Update the Lightning TOML files to indicate that non-commuting observables are supported.
  [(#764)](https://github.com/PennyLaneAI/pennylane-lightning/pull/764)

* Fix regex matching issue with auto on-boarding of release candidate branch to using the large runner queue.
  [(#774)](https://github.com/PennyLaneAI/pennylane-lightning/pull/774)

* Fix random CI failures for `lightning.tensor` Python unit tests and ignore `lightning_tensor` paths.
  [(#761)](https://github.com/PennyLaneAI/pennylane-lightning/pull/761)

* `lightning.qubit` and `lightning.kokkos` use `qml.ops.Conditional.base` instead of `qml.ops.Conditional.then_op`.
  [(#752)](https://github.com/PennyLaneAI/pennylane-lightning/pull/752)

* The preprocessing step in `lightning.qubit` now uses interface information to properly support the hardware-like postselection for mid-circuit measurements.
  [(#760)](https://github.com/PennyLaneAI/pennylane-lightning/pull/760)

* Fix AVX streaming operation support with newer GCC.
  [(#729)](https://github.com/PennyLaneAI/pennylane-lightning/pull/729)

* Revert changes calling the templated `IMAG`, `ONE`, `ZERO` functions in Kokkos kernels since they are incompatible with device execution.
  [(#733)](https://github.com/PennyLaneAI/pennylane-lightning/pull/733)

* The `tests_lkcpu_python.yml` workflow properly checks out the release or stable version of Lightning-Qubit during the test job.
  [(#723)](https://github.com/PennyLaneAI/pennylane-lightning/pull/723)

* Fix PennyLane Lightning-Kokkos and Lightning-Qubit tests for stable/stable configuration.
  [(#734)](https://github.com/PennyLaneAI/pennylane-lightning/pull/734)

* Remove the Autoray dependency from requirement files.
  [(#736)](https://github.com/PennyLaneAI/pennylane-lightning/pull/736)

* Fix the `cuda-runtime-12-0` dependency issue on RHEL8.
  [(#739)](https://github.com/PennyLaneAI/pennylane-lightning/pull/739)

* Fix the memory segmentation fault when initializing zero-wire Lightning-Kokkos.
  [(#757)](https://github.com/PennyLaneAI/pennylane-lightning/pull/757)

* Remove `pennylane.ops.op_math.controlled_decompositions.ctrl_decomp_zyz` tests with `len(control_wires) > 1`.
  [(#757)](https://github.com/PennyLaneAI/pennylane-lightning/pull/757)

* Add support for Scipy v1.14.
  [(#776)](https://github.com/PennyLaneAI/pennylane-lightning/pull/776)

* Add pickle support for the `DevPool` object in `lightning.gpu`.
  [(#772)](https://github.com/PennyLaneAI/pennylane-lightning/pull/772)

### Contributors

This release contains contributions from (in alphabetical order):

Ali Asadi, Amintor Dusko, Lillian Frederiksen, Pietropaolo Frisoni, David Ittah, Vincent Michaud-Rioux, Lee James O'Riordan, Mudit Pandey, Shuli Shu, Jay Soni

---

# Release 0.36.0

### New features since last release

* Add `cutensornet`-backed `MPS` C++ layer to `lightning.tensor`.
  [(#704)](https://github.com/PennyLaneAI/pennylane-lightning/pull/704)

* Add Python class for the `lightning.tensor` device which uses the new device API and the interface for `quimb` based on the MPS method.
  [(#671)](https://github.com/PennyLaneAI/pennylane-lightning/pull/671)

* Add compile-time support for AVX2/512 streaming operations in `lightning.qubit`.
  [(#664)](https://github.com/PennyLaneAI/pennylane-lightning/pull/664)

* `lightning.kokkos` supports mid-circuit measurements.
  [(#672)](https://github.com/PennyLaneAI/pennylane-lightning/pull/672)

* Add dynamic linking to LAPACK/OpenBlas shared objects in `scipy.libs` for both C++ and Python layer.
  [(#653)](https://github.com/PennyLaneAI/pennylane-lightning/pull/653)

* `lightning.qubit` supports mid-circuit measurements.
  [(#650)](https://github.com/PennyLaneAI/pennylane-lightning/pull/650)

* Add finite shots support in `lightning.qubit2`.
  [(#630)](https://github.com/PennyLaneAI/pennylane-lightning/pull/630)

* Add `collapse` and `normalize` methods to the `StateVectorLQubit` classes, enabling "branching" of the wavefunction. Add methods to create and seed an RNG in the `Measurements` modules.
  [(#645)](https://github.com/PennyLaneAI/pennylane-lightning/pull/645)

* Add two new Python classes (LightningStateVector and LightningMeasurements) to support `lightning.qubit2`.
  [(#613)](https://github.com/PennyLaneAI/pennylane-lightning/pull/613)

* Add analytic-mode `qml.probs` and `qml.var` support in `lightning.qubit2`.
  [(#627)](https://github.com/PennyLaneAI/pennylane-lightning/pull/627)

* Add `LightningAdjointJacobian` to support `lightning.qubit2`.
  [(#631)](https://github.com/PennyLaneAI/pennylane-lightning/pull/631)

* Add `lightning.qubit2` device which uses the new device API.
  [(#607)](https://github.com/PennyLaneAI/pennylane-lightning/pull/607)
  [(#628)](https://github.com/PennyLaneAI/pennylane-lightning/pull/628)

* Add Vector-Jacobian Product calculation support to `lightning.qubit`.
  [(#644)](https://github.com/PennyLaneAI/pennylane-lightning/pull/644)

* Add support for using new operator arithmetic as the default.
  [(#649)](https://github.com/PennyLaneAI/pennylane-lightning/pull/649)

### Breaking changes

* Split Lightning-Qubit and Lightning-Kokkos CPU Python tests with `pytest-split`. Remove `SERIAL` from Kokkos' `exec_model` matrix. Remove `all` from Lightning-Kokkos' `pl_backend` matrix. Move `clang-tidy` checks to `tidy.yml`. Avoid editable `pip` installations.
  [(#696)](https://github.com/PennyLaneAI/pennylane-lightning/pull/696)
* Update `lightning.gpu` and `lightning.kokkos` to raise an error instead of falling back to `default.qubit`.
  [(#689)](https://github.com/PennyLaneAI/pennylane-lightning/pull/689)

* Add `paths` directives to test workflows to avoid running tests that cannot be impacted by changes.
  [(#699)](https://github.com/PennyLaneAI/pennylane-lightning/pull/699)
  [(#695)](https://github.com/PennyLaneAI/pennylane-lightning/pull/695)

* Move common components of `/src/simulator/lightning_gpu/utils/` to `/src/utils/cuda_utils/`.
  [(#676)](https://github.com/PennyLaneAI/pennylane-lightning/pull/676)

* Deprecate static LAPACK linking support.
  [(#653)](https://github.com/PennyLaneAI/pennylane-lightning/pull/653)

* Migrate `lightning.qubit` to the new device API.
  [(#646)](https://github.com/PennyLaneAI/pennylane-lightning/pull/646)

* Introduce `ci:build_wheels` label, which controls wheel building on `pull_request` and other triggers.
  [(#648)](https://github.com/PennyLaneAI/pennylane-lightning/pull/648)

* Remove building wheels for Lightning Kokkos on Windows.
  [(#693)](https://github.com/PennyLaneAI/pennylane-lightning/pull/693)

### Improvements

* Add tests for Windows Wheels, fix ill-defined caching, and set the proper backend for `lightning.kokkos` wheels.
  [(#693)](https://github.com/PennyLaneAI/pennylane-lightning/pull/693)

* Replace string comparisons by `isinstance` checks where possible.
  [(#691)](https://github.com/PennyLaneAI/pennylane-lightning/pull/691)

* Refactor `cuda_utils` to remove its dependency on `custatevec.h`.
  [(#681)](https://github.com/PennyLaneAI/pennylane-lightning/pull/681)

* Add `test_templates.py` module where Grover and QSVT are tested.
  [(#684)](https://github.com/PennyLaneAI/pennylane-lightning/pull/684)

* Create `cuda_utils` for common usage of CUDA related backends.
  [(#676)](https://github.com/PennyLaneAI/pennylane-lightning/pull/676)

* Refactor `lightning_gpu_utils` unit tests to remove the dependency on statevector class.
  [(#675)](https://github.com/PennyLaneAI/pennylane-lightning/pull/675)

* Upgrade GitHub actions versions from v3 to v4.
  [(#669)](https://github.com/PennyLaneAI/pennylane-lightning/pull/669)

* Initialize the private attributes `gates_indices_` and `generators_indices_` of `StateVectorKokkos` using the definitions of the `Pennylane::Gates::Constant` namespace.
  [(#641)](https://github.com/PennyLaneAI/pennylane-lightning/pull/641)

* Add `isort` to `requirements-dev.txt` and run before `black` upon `make format` to sort Python imports.
  [(#623)](https://github.com/PennyLaneAI/pennylane-lightning/pull/623)

* Improve support for new operator arithmetic with `QuantumScriptSerializer.serialize_observables`.
  [(#670)](https://github.com/PennyLaneAI/pennylane-lightning/pull/670)

* Add `workflow_dispatch` to wheels recipes; allowing developers to build wheels manually on a branch instead of temporarily changing the headers.
  [(#679)](https://github.com/PennyLaneAI/pennylane-lightning/pull/679)

* Add the `ENABLE_LAPACK` compilation flag to toggle dynamic linking to LAPACK library.
  [(#678)](https://github.com/PennyLaneAI/pennylane-lightning/pull/678)

### Documentation

### Bug fixes

* Fix wire order permutations when using `qml.probs` with out-of-order wires in Lightning-Qubit.
  [(#707)](https://github.com/PennyLaneAI/pennylane-lightning/pull/707)

* Lightning-Qubit once again respects the wire order specified on device instantiation.
  [(#705)](https://github.com/PennyLaneAI/pennylane-lightning/pull/705)

* `dynamic_one_shot` was refactored to use `SampleMP` measurements as a way to return the mid-circuit measurement samples. `LightningQubit's `simulate` is modified accordingly.
  [(#694)](https://github.com/PennyLaneAI/pennylane-lightning/pull/694)

* Lightning-Qubit correctly decomposes state prep operations when used in the middle of a circuit.
  [(#687)](https://github.com/PennyLaneAI/pennylane-lightning/pull/687)

* Lightning-Qubit correctly decomposes `qml.QFT` and `qml.GroverOperator` if `len(wires)` is greater than 9 and 12 respectively.
  [(#687)](https://github.com/PennyLaneAI/pennylane-lightning/pull/687)

* Specify `isort` `--py` (Python version) and `-l` (max line length) to stabilize `isort` across Python versions and environments.
  [(#647)](https://github.com/PennyLaneAI/pennylane-lightning/pull/647)

* Fix random `coverage xml` CI issues.
  [(#635)](https://github.com/PennyLaneAI/pennylane-lightning/pull/635)

* `lightning.qubit` correctly decomposed state preparation operations with adjoint differentiation.
  [(#661)](https://github.com/PennyLaneAI/pennylane-lightning/pull/661)

* Fix the failed observable serialization unit tests.
  [(#683)](https://github.com/PennyLaneAI/pennylane-lightning/pull/683)

* Update the Lightning-Qubit new device API to work with Catalyst.
  [(#665)](https://github.com/PennyLaneAI/pennylane-lightning/pull/665)

* Update the version of `codecov-action` to v4 and fix the CodeCov issue with the PL-Lightning check-compatibility actions.
  [(#682)](https://github.com/PennyLaneAI/pennylane-lightning/pull/682)

* Refactor of dev prerelease auto-update-version workflow.
  [(#685)](https://github.com/PennyLaneAI/pennylane-lightning/pull/685)

* Remove gates unsupported by catalyst from TOML file.
  [(#698)](https://github.com/PennyLaneAI/pennylane-lightning/pull/698)

* Increase tolerance for a flaky test.
  [(#703)](https://github.com/PennyLaneAI/pennylane-lightning/pull/703)

* Remove `ControlledQubitUnitary` in favour of `C(QubitUnitary)` from the list of supported operations and the device TOML file. The `stopping_condition` method guarantees the consistency of decompositions.
  [(#758)](https://github.com/PennyLaneAI/pennylane-lightning/pull/758)

* Raise a clear error message with initialization of `lightning.kokkos` with zero-qubit on Windows.
  [(#758)](https://github.com/PennyLaneAI/pennylane-lightning/pull/758)


### Contributors

This release contains contributions from (in alphabetical order):

Ali Asadi, Amintor Dusko, Pietropaolo Frisoni, Thomas Germain, Christina Lee, Erick Ochoa Lopez, Vincent Michaud-Rioux, Rashid N H M, Lee James O'Riordan, Mudit Pandey, Shuli Shu

---

# Release 0.35.1

### Improvements

* Use the `adjoint` gate parameter to apply `qml.Adjoint` operations instead of matrix methods in `lightning.qubit`.
  [(#632)](https://github.com/PennyLaneAI/pennylane-lightning/pull/632)

### Bug fixes

* Fix `qml.Adjoint` support in `lightning.gpu` and `lightning.kokkos`.
  [(#632)](https://github.com/PennyLaneAI/pennylane-lightning/pull/632)

* Fix finite shots support in `lightning.qubit`, `lightning.gpu` and `lightning.kokkos`. The bug would impact calculations with measurements on observables with non-trivial diagonalizing gates and calculations with shot vectors.
  [(#632)](https://github.com/PennyLaneAI/pennylane-lightning/pull/632)

### Contributors

This release contains contributions from (in alphabetical order):

Vincent Michaud-Rioux

---

# Release 0.35.0

### New features since last release

* All backends now support `GlobalPhase` and `C(GlobalPhase)` in forward pass.
  [(#579)](https://github.com/PennyLaneAI/pennylane-lightning/pull/579)

* Add Hermitian observable support for shot-noise measurement and Lapack support.
  [(#569)](https://github.com/PennyLaneAI/pennylane-lightning/pull/569)

### Breaking changes

* Migrate `lightning.gpu` to CUDA 12.
  [(#606)](https://github.com/PennyLaneAI/pennylane-lightning/pull/606)

### Improvements

* Expand error values and strings returned from CUDA libraries.
  [(#617)](https://github.com/PennyLaneAI/pennylane-lightning/pull/617)

* `C(MultiRZ)` and `C(Rot)` gates are natively supported (with `LM` kernels).
  [(#614)](https://github.com/PennyLaneAI/pennylane-lightning/pull/614)

* Add adjoint support for `GlobalPhase` in Lightning-GPU and Lightning-Kokkos.
  [(#615)](https://github.com/PennyLaneAI/pennylane-lightning/pull/615)

* Lower the overheads of Windows CI tests.
  [(#610)](https://github.com/PennyLaneAI/pennylane-lightning/pull/610)

* Decouple LightningQubit memory ownership from numpy and migrate it to Lightning-Qubit managed state-vector class.
  [(#601)](https://github.com/PennyLaneAI/pennylane-lightning/pull/601)

* Expand support for Projector observables on Lightning-Kokkos.
  [(#601)](https://github.com/PennyLaneAI/pennylane-lightning/pull/601)

* Split Docker build cron job into two jobs: master and latest. This is mainly for reporting in the `plugin-test-matrix` repo.
  [(#600)](https://github.com/PennyLaneAI/pennylane-lightning/pull/600)

* The `BlockEncode` operation from PennyLane is now supported on all Lightning devices.
  [(#599)](https://github.com/PennyLaneAI/pennylane-lightning/pull/599)

* OpenMP acceleration can now be enabled at compile time for all `lightning.qubit` gate kernels using the `-DLQ_ENABLE_KERNEL_OMP=1` CMake argument.
  [(#510)](https://github.com/PennyLaneAI/pennylane-lightning/pull/510)

* Enable building Docker images for any branch or tag. Set the Docker build cron job to build images for the latest release and `master`.
  [(#598)](https://github.com/PennyLaneAI/pennylane-lightning/pull/598)

* Enable choosing the PennyLane-Lightning version and disabling push to Docker Hub in the Docker build workflow. Add a cron job calling the Docker build workflow.
  [(#597)](https://github.com/PennyLaneAI/pennylane-lightning/pull/597)

* Pull Kokkos v4.2.00 from the official Kokkos repository to test Lightning-Kokkos with the CUDA backend.
  [(#596)](https://github.com/PennyLaneAI/pennylane-lightning/pull/596)

* Remove deprecated MeasurementProcess.name.
  [(#605)](https://github.com/PennyLaneAI/pennylane-lightning/pull/605)

### Documentation

* Update requirements to build the documentation.
  [(#594)](https://github.com/PennyLaneAI/pennylane-lightning/pull/594)

### Bug fixes

* Downgrade auditwheel due to changes with library exclusion list.
  [(#620)](https://github.com/PennyLaneAI/pennylane-lightning/pull/620)

* List `GlobalPhase` gate in each device's TOML file.
  [(#615)](https://github.com/PennyLaneAI/pennylane-lightning/pull/615)

* Lightning-GPU's gate cache failed to distinguish between certain gates.
  For example, `MultiControlledX([0, 1, 2], "111")` and `MultiControlledX([0, 2], "00")` were applied as the same operation.
  This could happen with (at least) the following gates: `QubitUnitary`,`ControlledQubitUnitary`,`MultiControlledX`,`DiagonalQubitUnitary`,`PSWAP`,`OrbitalRotation`.
  [(#579)](https://github.com/PennyLaneAI/pennylane-lightning/pull/579)

* Ensure the stopping condition decompositions are respected for larger templated QFT and Grover operators.
  [(#609)](https://github.com/PennyLaneAI/pennylane-lightning/pull/609)

* Move concurrency group specifications from reusable Docker build workflow to the root workflows.
  [(#604)](https://github.com/PennyLaneAI/pennylane-lightning/pull/604)

* Fix `lightning-kokkos-cuda` Docker build and add CI workflow to build images and push to Docker Hub.
  [(#593)](https://github.com/PennyLaneAI/pennylane-lightning/pull/593)

* Update jax.config imports.
  [(#619)](https://github.com/PennyLaneAI/pennylane-lightning/pull/619)

* Fix apply state vector when using a Lightning handle.
  [(#622)](https://github.com/PennyLaneAI/pennylane-lightning/pull/622)

* Pinning Pytest to a version compatible with Flaky.
  [(#624)](https://github.com/PennyLaneAI/pennylane-lightning/pull/624)

### Contributors

This release contains contributions from (in alphabetical order):

Amintor Dusko, David Ittah, Vincent Michaud-Rioux, Lee J. O'Riordan, Shuli Shu, Matthew Silverman

---

# Release 0.34.0

### New features since last release

* Support added for Python 3.12 wheel builds.
  [(#541)](https://github.com/PennyLaneAI/pennylane-lightning/pull/541)

* Lightning-Qubit support arbitrary controlled gates (any wires and any control values). The kernels are implemented in the `LM` module.
  [(#576)](https://github.com/PennyLaneAI/pennylane-lightning/pull/576)

* Shot-noise related methods now accommodate observable objects with arbitrary eigenvalues. Add a Kronecker product method for two diagonal matrices.
  [(#570)](https://github.com/PennyLaneAI/pennylane-lightning/pull/570)

* Add shot-noise support for probs in the C++ layer. Probabilities are calculated from generated samples. All Lightning backends support this feature. Please note that target wires should be sorted in ascending manner.
  [(#568)](https://github.com/PennyLaneAI/pennylane-lightning/pull/568)

* Add `LM` kernels to apply arbitrary controlled operations efficiently.
  [(#516)](https://github.com/PennyLaneAI/pennylane-lightning/pull/516)

* Add shots support for variance value, probs, sample, counts calculation for given observables (`NamedObs`, `TensorProd` and `Hamiltonian`) based on Pauli words, `Identity` and `Hadamard` in the C++ layer. All Lightning backends support this support feature.
  [(#561)](https://github.com/PennyLaneAI/pennylane-lightning/pull/561)

* Add shots support for expectation value calculation for given observables (`NamedObs`, `TensorProd` and `Hamiltonian`) based on Pauli words, `Identity` and `Hadamard` in the C++ layer by adding `measure_with_samples` to the measurement interface. All Lightning backends support this support feature.
  [(#556)](https://github.com/PennyLaneAI/pennylane-lightning/pull/556)

* `qml.QubitUnitary` operators can be included in a circuit differentiated with the adjoint method. Lightning handles circuits with arbitrary non-differentiable `qml.QubitUnitary` operators. 1,2-qubit `qml.QubitUnitary` operators with differentiable parameters can be differentiated using decomposition.
  [(#540)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/540)

### Breaking changes

* Set the default version of Kokkos to 4.2.00 throughout the project (CMake, CI, etc.)
  [(#578)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/578)

* Overload `applyOperation` with a fifth `matrix` argument to all state vector classes to support arbitrary operations in `AdjointJacobianBase`.
  [(#540)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/540)

### Improvements

* Ensure aligned memory used for numpy arrays with state-vector without reallocations.
  [(#572)](https://github.com/PennyLaneAI/pennylane-lightning/pull/572)

* Unify error messages of shot measurement related unsupported observables to better Catalyst.
  [(#577)](https://github.com/PennyLaneAI/pennylane-lightning/pull/577)

* Add configuration files to improve compatibility with Catalyst.
  [(#566)](https://github.com/PennyLaneAI/pennylane-lightning/pull/566)

* Refactor shot-noise related methods of MeasurementsBase class in the C++ layer and eigenvalues are not limited to `1` and `-1`. Add `getObs()` method to Observables class. Refactor `applyInPlaceShots` to allow users to get eigenvalues of Observables object. Deprecated `_preprocess_state` method in `MeasurementsBase` class for safer use of the `LightningQubitRaw` backend.
[(#570)](https://github.com/PennyLaneAI/pennylane-lightning/pull/570)

* Modify `setup.py` to use backend-specific build directory (`f"build_{backend}"`) to accelerate rebuilding backends in alternance.
  [(#540)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/540)

* Update Dockerfile and rewrite the `build-wheel-lightning-gpu` stage to build Lightning-GPU from the `pennylane-lightning` monorepo.
  [(#539)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/539)

* Add the MPI test CI workflows of Lightning-GPU in compatibility cron jobs.
  [(#536)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/536)

* Add MPI synchronization in places to safely handle communicated data.
  [(#538)](https://github.com/PennyLaneAI/pennylane-lightning/pull/538)

* Add release option in compatibility cron jobs to test the release candidates of PennyLane and the Lightning plugins against one another.
  [(#531)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/531)

* Add GPU workflows in compatibility cron jobs to test Lightning-GPU and Lightning-Kokkos with the Kokkos CUDA backend.
  [(#528)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/528)

### Documentation

* Fixed a small typo in the documentation page for the PennyLane-Lightning GPU device.
  [(#563)](https://github.com/PennyLaneAI/pennylane-lightning/pull/563)

* Add OpenGraph social preview for Lightning docs.
  [(#574)](https://github.com/PennyLaneAI/pennylane-lightning/pull/574)

### Bug fixes

* Fix CodeCov file contention issue when uploading data from many workloads.
  [(#584)](https://github.com/PennyLaneAI/pennylane-lightning/pull/584)

* Ensure the `lightning.gpu` intermediate wheel builds are uploaded to TestPyPI.
  [(#575)](https://github.com/PennyLaneAI/pennylane-lightning/pull/575)

* Allow support for newer clang-tidy versions on non-x86_64 platforms.
  [(#567)](https://github.com/PennyLaneAI/pennylane-lightning/pull/567)

* Do not run C++ tests when testing for compatibility with PennyLane, hence fixing plugin-matrix failures. Fix Lightning-GPU workflow trigger.
  [(#571)](https://github.com/PennyLaneAI/pennylane-lightning/pull/571)

* Revert single-node multi-GPU batching behaviour to match https://github.com/PennyLaneAI/pennylane-lightning-gpu/pull/27.
  [(#564)](https://github.com/PennyLaneAI/pennylane-lightning/pull/564)

* Move deprecated `stateprep` `QuantumScript` argument into the operation list in `mpitests/test_adjoint_jacobian.py`.
  [(#540)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/540)

* Fix MPI Python unit tests for the adjoint method.
  [(#538)](https://github.com/PennyLaneAI/pennylane-lightning/pull/538)

* Fix the issue with assigning kernels to ops before registering kernels on macOS
  [(#582)](https://github.com/PennyLaneAI/pennylane-lightning/pull/582)

* Update `MANIFEST.in` to include device config files and `CHANGELOG.md`
  [(#585)](https://github.com/PennyLaneAI/pennylane-lightning/pull/585)

### Contributors

This release contains contributions from (in alphabetical order):

Ali Asadi, Isaac De Vlugt, Amintor Dusko, Vincent Michaud-Rioux, Erick Ochoa Lopez, Lee James O'Riordan, Shuli Shu

---

# Release 0.33.1

* pip-installed CUDA runtime libraries can now be accessed from a virtualenv.
  [(#543)](https://github.com/PennyLaneAI/pennylane-lightning/pull/543)

### Bug fixes

* The pybind11 compiled module RPATH linkage has been restored to pre-0.33 behaviour.
  [(#543)](https://github.com/PennyLaneAI/pennylane-lightning/pull/543)

### Contributors

This release contains contributions from (in alphabetical order):

Lee J. O'Riordan

---

# Release 0.33.0

### New features since last release

* Add documentation updates for the `lightning.gpu` backend.
  [(#525)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/525)

* Add `SparseHamiltonian` support for Lightning-Qubit and Lightning-GPU.
  [(#526)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/526)

* Add `SparseHamiltonian` support for Lightning-Kokkos.
  [(#527)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/527)

* Integrate python/pybind layer of distributed Lightning-GPU into the Lightning monorepo with Python unit tests.
  [(#518)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/518)

* Integrate the distributed C++ backend of Lightning-GPU into the Lightning monorepo.
  [(#514)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/514)

* Integrate Lightning-GPU into the Lightning monorepo. The new backend is named `lightning.gpu` and includes all single-GPU features.
  [(#499)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/499)

* Build Linux wheels for Lightning-GPU (CUDA-11).
  [(#517)](https://github.com/PennyLaneAI/pennylane-lightning/pull/517)

* Add `Dockerfile` in `docker` and `make docker` workflow in `Makefile`. The Docker images and documentation are available on [DockerHub](https://hub.docker.com/repository/docker/pennylaneai/pennylane).
  [(#496)](https://github.com/PennyLaneAI/pennylane-lightning/pull/496)

* Add mid-circuit state preparation operation tests.
  [(#495)](https://github.com/PennyLaneAI/pennylane-lightning/pull/495)

### Breaking changes

* Add `tests_gpu.yml` workflow to test the Lightning-Kokkos backend with CUDA-12.
  [(#494)](https://github.com/PennyLaneAI/pennylane-lightning/pull/494)

* Implement `LM::GeneratorDoubleExcitation`, `LM::GeneratorDoubleExcitationMinus`, `LM::GeneratorDoubleExcitationPlus` kernels. Lightning-Qubit default kernels are now strictly from the `LM` implementation, which requires less memory and is faster for large state vectors.
  [(#512)](https://github.com/PennyLaneAI/pennylane-lightning/pull/512)

* Add workflows validating compatibility between PennyLane and Lightning's most recent stable releases and development (latest) versions.
  [(#507)](https://github.com/PennyLaneAI/pennylane-lightning/pull/507)
  [(#498)](https://github.com/PennyLaneAI/pennylane-lightning/pull/498)

* Introduce `timeout-minutes` in various workflows, mainly to avoid Windows builds hanging for several hours.
  [(#503)](https://github.com/PennyLaneAI/pennylane-lightning/pull/503)

* Cast integral-valued arrays to the device's complex type on entry in `_preprocess_state_vector` to ensure the state is correctly represented with floating-point numbers.
  [(#501)](https://github.com/PennyLaneAI/pennylane-lightning/pull/501)

* Update `DefaultQubit` to `DefaultQubitLegacy` on Lightning fallback.
  [(#500)](https://github.com/PennyLaneAI/pennylane-lightning/pull/500)

* Enums defined in `GateOperation.hpp` start at `1` (previously `0`). `::BEGIN` is introduced in a few places where it was assumed `0` accordingly.
  [(#485)](https://github.com/PennyLaneAI/pennylane-lightning/pull/485)

* Enable pre-commit hooks to format all Python files and linting of all Python source files.
  [(#485)](https://github.com/PennyLaneAI/pennylane-lightning/pull/485)

### Improvements

* Improve Python testing for Lightning-GPU (+MPI) by adding jobs in Actions files and adding Python tests to increase code coverage.
  [(#522)](https://github.com/PennyLaneAI/pennylane-lightning/pull/522)

* Add support for `pip install pennylane-lightning[kokkos]` for the OpenMP backend.
  [(#515)](https://github.com/PennyLaneAI/pennylane-lightning/pull/515)

* Update `setup.py` to allow for multi-package co-existence. The `PennyLane_Lightning` package now is the responsible for the core functionality, and will be depended upon by all other extensions.
  [(#504)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/504)

* Redesign Lightning-Kokkos `StateVectorKokkos` class to use Kokkos `RangePolicy` together with special functors in `applyMultiQubitOp` to apply 1- to 4-wire generic unitary gates. For more than 4 wires, the general implementation using Kokkos `TeamPolicy` is employed to yield the best all-around performance.
  [(#490)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/490)

* Redesign Lightning-Kokkos `Measurements` class to use Kokkos `RangePolicy` together with special functors to obtain the expectation value of 1- to 4-wire generic unitary gates. For more than 4 wires, the general implementation using Kokkos `TeamPolicy` is employed to yield the best all-around performance.
  [(#489)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/489)

* Add tests to increase Lightning-Kokkos coverage.
  [(#485)](https://github.com/PennyLaneAI/pennylane-lightning/pull/485)

* Add memory locality tag reporting and adjoint diff dispatch for `lightning.qubit` statevector classes.
  [(#492)](https://github.com/PennyLaneAI/pennylane-lightning/pull/492)

* Add support for dependent external packages to C++ core.
  [(#482)](https://github.com/PennyLaneAI/pennylane-lightning/pull/482)

* Add support for building multiple backend simulators.
  [(#497)](https://github.com/PennyLaneAI/pennylane-lightning/pull/497)

### Documentation

### Bug fixes

* Fix CI issues running python-cov with MPI.
  [(#535)](https://github.com/PennyLaneAI/pennylane-lightning/pull/535)

* Re-add support for `pip install pennylane-lightning[gpu]`.
  [(#515)](https://github.com/PennyLaneAI/pennylane-lightning/pull/515)

* Switch most Lightning-Qubit default kernels to `LM`. Add `LM::multiQubitOp` tests, failing when targeting out-of-order wires clustered close to `num_qubits-1`. Fix the `LM::multiQubitOp` kernel implementation by introducing a generic `revWireParity` routine and replacing the `bitswap`-based implementation. Mimic the changes fixing the corresponding `multiQubitOp` and `expval` functors in Lightning-Kokkos.
  [(#511)](https://github.com/PennyLaneAI/pennylane-lightning/pull/511)

* Fix RTD builds by removing unsupported `system_packages` configuration option.
  [(#491)](https://github.com/PennyLaneAI/pennylane-lightning/pull/491)

### Contributors

This release contains contributions from (in alphabetical order):

Ali Asadi, Amintor Dusko, Vincent Michaud-Rioux, Lee J. O'Riordan, Shuli Shu

---

# Release 0.32.0

### New features since last release

* The `lightning.kokkos` backend supports Nvidia GPU execution (with Kokkos v4 and CUDA v12).
  [(#477)](https://github.com/PennyLaneAI/pennylane-lightning/pull/477)

* Complete overhaul of repository structure to facilitates integration of multiple backends. Refactoring efforts we directed to improve development performance, code reuse and decrease overall overhead to propagate changes through backends. New C++ modular build strategy allows for faster test builds restricted to a module. Update CI/CD actions concurrency strategy. Change minimal Python version to 3.9.
  [(#472)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/472)

* Wheels are built with native support for sparse Hamiltonians.
  [(#470)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/470)

* Add native support to sparse Hamiltonians in the absence of Kokkos & Kokkos-kernels.
  [(#465)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/465)

### Breaking changes

* Rename `QubitStateVector` to `StatePrep` in the Lightning-Qubit and `Lightning-Kokkos` classes.
  [(#486)](https://github.com/PennyLaneAI/pennylane-lightning/pull/486)

* Modify `adjointJacobian` methods to accept a (maybe unused) reference `StateVectorT`, allowing device-backed simulators to directly access state vector data for adjoint differentiation instead of copying it back-and-forth into `JacobianData` (host memory).
  [(#477)](https://github.com/PennyLaneAI/pennylane-lightning/pull/477)

### Improvements

* Refactor LKokkos `Measurements` class to use (fast) specialized functors whenever possible.
  [(#481)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/481)

* Merge Lightning Qubit and Lightning Kokkos backends in the new repository.
  [(#472)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/472)

* Integrated new unified docs for Lightning Kokkos and Lightning Qubit packages.
  [(#473)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/473)

### Documentation

### Bug fixes

* Ensure PennyLane has an `active_return` attribute before calling it.
 [(#483)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/483)

* Do no import `sqrt2_v` from `<numbers>` in `Util.hpp` to resolve issue with Lightning-GPU builds.
  [(#479)](https://github.com/PennyLaneAI/pennylane-lightning/pull/479)

* Update the CMake internal references to enable sub-project compilation with affecting the parent package.
  [(#478)](https://github.com/PennyLaneAI/pennylane-lightning/pull/478)

* `apply` no longer mutates the inputted list of operations.
  [(#474)](https://github.com/PennyLaneAI/pennylane-lightning/pull/474)

### Contributors

This release contains contributions from (in alphabetical order):

Amintor Dusko, Christina Lee, Vincent Michaud-Rioux, Lee J. O'Riordan

---

# Release 0.31.0

### New features since last release

* Update Kokkos support to 4.0.01.
  [(#439)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/439)

### Breaking changes

* Update tests to be compliant with PennyLane v0.31.0 development changes and deprecations.
  [(#448)](https://github.com/PennyLaneAI/pennylane-lightning/pull/448)

### Improvements

* Remove logic from `setup.py` and transfer paths and env variable definitions into workflow files.
  [(#450)](https://github.com/PennyLaneAI/pennylane-lightning/pull/450)

* Detect MKL or CBLAS if `ENABLE_BLAS=ON` making sure that BLAS is linked as expected.
  [(#449)](https://github.com/PennyLaneAI/pennylane-lightning/pull/449)

### Documentation

* Fix LightningQubit class parameter documentation.
  [(#456)](https://github.com/PennyLaneAI/pennylane-lightning/pull/456)

### Bug fixes

* Ensure cross-platform wheels continue to build with updates in git safety checks.
  [(#452)](https://github.com/PennyLaneAI/pennylane-lightning/pull/452)

* Fixing Python version bug introduce in [(#450)](https://github.com/PennyLaneAI/pennylane-lightning/pull/450)
  when `Python_EXECUTABLE` was removed from `setup.py`.
  [(#461)](https://github.com/PennyLaneAI/pennylane-lightning/pull/461)

* Ensure aligned allocator definition works with C++20 compilers.
  [(#438)](https://github.com/PennyLaneAI/pennylane-lightning/pull/438)

* Prevent multiple threads from calling `Kokkos::initialize` or `Kokkos::finalize`.
  [(#439)](https://github.com/PennyLaneAI/pennylane-lightning/pull/439)

### Contributors

This release contains contributions from (in alphabetical order):

Vincent Michaud-Rioux, Lee J. O'Riordan, Chae-Yeun Park

---

# Release 0.30.0

### New features since last release

* Add MCMC sampler.
  [(#384)] (https://github.com/PennyLaneAI/pennylane-lightning/pull/384)

* Serialize PennyLane's arithmetic operators when they are used as observables
  that are expressed in the Pauli basis.
  [(#424)](https://github.com/PennyLaneAI/pennylane-lightning/pull/424)

### Breaking changes

* Lightning now works with the new return types specification that is now default in PennyLane.
  See [the PennyLane `qml.enable_return`](https://docs.pennylane.ai/en/stable/code/api/pennylane.enable_return.html?highlight=enable_return) documentation for more information on this change.
  [(#427)](https://github.com/PennyLaneAI/pennylane-lightning/pull/427)

Instead of creating potentially ragged numpy array, devices and `QNode`'s now return an object of the same type as that
returned by the quantum function.

```
>>> dev = qml.device('lightning.qubit', wires=1)
>>> @qml.qnode(dev, diff_method="adjoint")
... def circuit(x):
...     qml.RX(x, wires=0)
...     return qml.expval(qml.PauliY(0)), qml.expval(qml.PauliZ(0))
>>> x = qml.numpy.array(0.5)
>>> circuit(qml.numpy.array(0.5))
(array(-0.47942554), array(0.87758256))
```

Interfaces like Jax or Torch handle tuple outputs without issues:

```
>>> jax.jacobian(circuit)(jax.numpy.array(0.5))
(Array(-0.87758255, dtype=float32, weak_type=True),
Array(-0.47942555, dtype=float32, weak_type=True))
```

Autograd cannot differentiate an output tuple, so results must be converted to an array before
use with `qml.jacobian`:

```
>>> qml.jacobian(lambda y: qml.numpy.array(circuit(y)))(x)
array([-0.87758256, -0.47942554])
```

Alternatively, the quantum function itself can return a numpy array of measurements:

```
>>> dev = qml.device('lightning.qubit', wires=1)
>>> @qml.qnode(dev, diff_method="adjoint")
>>> def circuit2(x):
...     qml.RX(x, wires=0)
...     return np.array([qml.expval(qml.PauliY(0)), qml.expval(qml.PauliZ(0))])
>>> qml.jacobian(circuit2)(np.array(0.5))
array([-0.87758256, -0.47942554])
```

### Improvements

* Remove deprecated `set-output` commands from workflow files.
  [(#437)](https://github.com/PennyLaneAI/pennylane-lightning/pull/437)

* Lightning wheels are now checked with `twine check` post-creation for PyPI compatibility.
  [(#430)](https://github.com/PennyLaneAI/pennylane-lightning/pull/430)

* Lightning has been made compatible with the change in return types specification.
  [(#427)](https://github.com/PennyLaneAI/pennylane-lightning/pull/427)

* Lightning is compatible with clang-tidy version 16.
  [(#429)](https://github.com/PennyLaneAI/pennylane-lightning/pull/429)

### Contributors

This release contains contributions from (in alphabetical order):

Christina Lee, Vincent Michaud-Rioux, Lee James O'Riordan, Chae-Yeun Park, Matthew Silverman

---

# Release 0.29.0

### Improvements

* Remove runtime dependency on ninja build system.
  [(#414)](https://github.com/PennyLaneAI/pennylane-lightning/pull/414)

* Allow better integration and installation support with CMake targeted binary builds.
  [(#403)](https://github.com/PennyLaneAI/pennylane-lightning/pull/403)

* Remove explicit Numpy and Scipy requirements.
  [(#412)](https://github.com/PennyLaneAI/pennylane-lightning/pull/412)

* Get `llvm` installation root from the environment variable `LLVM_ROOT_DIR` (or fallback to `brew`).
  [(#413)](https://github.com/PennyLaneAI/pennylane-lightning/pull/413)

* Update AVX2/512 kernel infrastructure for additional gate/generator operations.
  [(#404)](https://github.com/PennyLaneAI/pennylane-lightning/pull/404)

* Remove unnecessary lines for resolving CodeCov issue.
  [(#415)](https://github.com/PennyLaneAI/pennylane-lightning/pull/415)

* Add more AVX2/512 gate operations.
  [(#393)](https://github.com/PennyLaneAI/pennylane-lightning/pull/393)

### Documentation

### Bug fixes

* Ensure error raised when asking for out of order marginal probabilities. Prevents the return of incorrect results.
  [(#416)](https://github.com/PennyLaneAI/pennylane-lightning/pull/416)

* Fix Github shields in README.
  [(#402)](https://github.com/PennyLaneAI/pennylane-lightning/pull/402)

### Contributors

Amintor Dusko, Vincent Michaud-Rioux, Lee James O'Riordan, Chae-Yeun Park

---

# Release 0.28.2

### Bug fixes

* Fix Python module versioning for Linux wheels.
  [(#408)](https://github.com/PennyLaneAI/pennylane-lightning/pull/408)

### Contributors

This release contains contributions from (in alphabetical order):

Amintor Dusko, Shuli Shu, Trevor Vincent

---

# Release 0.28.1

### Bug fixes

* Fix Pybind11 module versioning and locations for Windows wheels.
  [(#400)](https://github.com/PennyLaneAI/pennylane-lightning/pull/400)

### Contributors

This release contains contributions from (in alphabetical order):

Lee J. O'Riordan

---

# Release 0.28.0

### Breaking changes

* Deprecate support for Python 3.7.
  [(#391)](https://github.com/PennyLaneAI/pennylane-lightning/pull/391)

### Improvements

* Improve Lightning package structure for external use as a C++ library.
  [(#369)](https://github.com/PennyLaneAI/pennylane-lightning/pull/369)

* Improve the stopping condition method.
  [(#386)](https://github.com/PennyLaneAI/pennylane-lightning/pull/386)

### Bug fixes

- Pin CMake to 3.24.x in wheel-builder to avoid Python not found error in CMake 3.25, when building wheels for PennyLane-Lightning-GPU.
  [(#387)](https://github.com/PennyLaneAI/pennylane-lightning/pull/387)

### Contributors

This release contains contributions from (in alphabetical order):

Amintor Dusko, Lee J. O'Riordan

---

# Release 0.27.0

### New features since last release

* Enable building of Python 3.11 wheels and upgrade Python on CI/CD workflows to 3.8.
  [(#381)](https://github.com/PennyLaneAI/pennylane-lightning/pull/381)

### Breaking changes

### Improvements

* Update clang-tools version in Github workflows.
  [(#351)](https://github.com/PennyLaneAI/pennylane-lightning/pull/351)

* Improve tests and checks CI/CD pipelines.
  [(#353)](https://github.com/PennyLaneAI/pennylane-lightning/pull/353)

* Implement 3 Qubits gates (CSWAP & Toffoli) & 4 Qubits gates (DoubleExcitation, DoubleExcitationMinus, DoubleExcitationPlus) in LM manner.
  [(#362)](https://github.com/PennyLaneAI/pennylane-lightning/pull/362)

* Upgrade Kokkos and Kokkos Kernels to 3.7.00, and improve sparse matrix-vector multiplication performance and memory usage.
  [(#361)](https://github.com/PennyLaneAI/pennylane-lightning/pull/361)

* Update Linux (ubuntu-latest) architecture x86_64 wheel-builder from GCC 10.x to GCC 11.x.
  [(#373)](https://github.com/PennyLaneAI/pennylane-lightning/pull/373)

* Update gcc and g++ 10.x to 11.x in CI tests. This update brings improved support for newer C++ features.
  [(#370)](https://github.com/PennyLaneAI/pennylane-lightning/pull/370)

* Change Lightning to inherit from QubitDevice instead of DefaultQubit.
  [(#365)](https://github.com/PennyLaneAI/pennylane-lightning/pull/365)

### Documentation

### Bug fixes

* Use mutex when accessing cache in KernelMap.
  [(#382)](https://github.com/PennyLaneAI/pennylane-lightning/pull/382)

### Contributors

This release contains contributions from (in alphabetical order):

Amintor Dusko, Chae-Yeun Park, Monit Sharma, Shuli Shu

---

# Release 0.26.1

### Bug fixes

* Fixes the transposition method used in the probability calculation.
  [(#377)](https://github.com/PennyLaneAI/pennylane-lightning/pull/377)

### Contributor

Amintor Dusko

---
# Release 0.26.0

### Improvements

* Introduces requirements-dev.txt and improves dockerfile.
  [(#330)](https://github.com/PennyLaneAI/pennylane-lightning/pull/330)

* Support `expval` for a Hamiltonian.
  [(#333)](https://github.com/PennyLaneAI/pennylane-lightning/pull/333)

* Implements caching for Kokkos installation.
  [(#316)](https://github.com/PennyLaneAI/pennylane-lightning/pull/316)

* Supports measurements of operator arithmetic classes such as `Sum`, `Prod`,
  and `SProd` by deferring handling of them to `DefaultQubit`.
  [(#349)](https://github.com/PennyLaneAI/pennylane-lightning/pull/349)

```
@qml.qnode(qml.device('lightning.qubit', wires=2))
def circuit():
    obs = qml.s_prod(2.1, qml.PauliZ(0)) + qml.op_sum(qml.PauliX(0), qml.PauliZ(1))
    return qml.expval(obs)
```

### Bug fixes

* Test updates to reflect new measurement error messages.
  [(#334)](https://github.com/PennyLaneAI/pennylane-lightning/pull/334)

* Updates to the release tagger to fix incompatibilities with RTD.
  [(#344)](https://github.com/PennyLaneAI/pennylane-lightning/pull/344)

* Update cancel-workflow-action and bot credentials.
  [(#345)](https://github.com/PennyLaneAI/pennylane-lightning/pull/345)

### Contributors

This release contains contributions from (in alphabetical order):

Amintor Dusko, Christina Lee, Lee J. O'Riordan, Chae-Yeun Park

---

# Release 0.25.0

### New features since last release

### Breaking changes

* We explicitly disable support for PennyLane's parameter broadcasting.
[#317](https://github.com/PennyLaneAI/pennylane-lightning/pull/317)

* We explicitly remove support for PennyLane's `Sum`, `SProd` and `Prod`
  as observables.
  [(#326)](https://github.com/PennyLaneAI/pennylane-lightning/pull/326)

### Improvements

* CI builders use a reduced set of resources and redundant tests for PRs.
  [(#319)](https://github.com/PennyLaneAI/pennylane-lightning/pull/319)

* Parallelize wheel-builds where applicable.
  [(#314)](https://github.com/PennyLaneAI/pennylane-lightning/pull/314)

* AVX2/512 kernels are now available on Linux/MacOS with x86-64 architecture.
  [(#313)](https://github.com/PennyLaneAI/pennylane-lightning/pull/313)

### Documentation

* Updated ReadTheDocs runner version from Ubuntu 20.04 to 22.04
  [(#327)](https://github.com/PennyLaneAI/pennylane-lightning/pull/327)

### Bug fixes

* Test updates to reflect new additions to PennyLane.
  [(#318)](https://github.com/PennyLaneAI/pennylane-lightning/pull/318)

### Contributors

This release contains contributions from (in alphabetical order):

Amintor Dusko, Christina Lee, Rashid N H M, Lee J. O'Riordan, Chae-Yeun Park

---

# Release 0.24.0

### New features since last release

* Add `SingleExcitation` and `DoubleExcitation` qchem gates and generators.
  [(#289)](https://github.com/PennyLaneAI/pennylane-lightning/pull/289)

* Add a new dispatch mechanism for future kernels.
  [(#291)](https://github.com/PennyLaneAI/pennylane-lightning/pull/291)

* Add `IsingXY` gate operation.
  [(#303)](https://github.com/PennyLaneAI/pennylane-lightning/pull/303)

* Support `qml.state()` in vjp and Hamiltonian in adjoint jacobian.
  [(#294)](https://github.com/PennyLaneAI/pennylane-lightning/pull/294)

### Breaking changes

* Codebase is now moving to C++20. The default compiler for Linux is now GCC10.
  [(#295)](https://github.com/PennyLaneAI/pennylane-lightning/pull/295)

* Minimum macOS version is changed to 10.15 (Catalina).
  [(#295)](https://github.com/PennyLaneAI/pennylane-lightning/pull/295)

### Improvements

* Split matrix operations, refactor dispatch mechanisms, and add a benchmark suits.
  [(#274)](https://github.com/PennyLaneAI/pennylane-lightning/pull/274)

* Add native support for the calculation of sparse Hamiltonians' expectation values.
Sparse operations are offloaded to [Kokkos](https://github.com/kokkos/kokkos) and
[Kokkos-Kernels](https://github.com/kokkos/kokkos-kernels).
  [(#283)](https://github.com/PennyLaneAI/pennylane-lightning/pull/283)

* Device `lightning.qubit` now accepts a datatype for a statevector.
  [(#290)](https://github.com/PennyLaneAI/pennylane-lightning/pull/290)

```python
dev1 = qml.device('lightning.qubit', wires=4, c_dtype=np.complex64) # for single precision
dev2 = qml.device('lightning.qubit', wires=4, c_dtype=np.complex128) # for double precision
```

### Documentation

* Use the centralized [Xanadu Sphinx Theme](https://github.com/XanaduAI/xanadu-sphinx-theme)
  to style the Sphinx documentation.
  [(#287)](https://github.com/PennyLaneAI/pennylane-lightning/pull/287)

### Bug fixes

* Fix the issue with using available `clang-format` version in format.
  [(#288)](https://github.com/PennyLaneAI/pennylane-lightning/pull/288)

* Fix a bug in the generator of `DoubleExcitationPlus`.
  [(#298)](https://github.com/PennyLaneAI/pennylane-lightning/pull/298)

### Contributors

This release contains contributions from (in alphabetical order):

Mikhail Andrenkov, Ali Asadi, Amintor Dusko, Lee James O'Riordan, Chae-Yeun Park, and Shuli Shu

---

# Release 0.23.0

### New features since last release

* Add `generate_samples()` to lightning.
  [(#247)](https://github.com/PennyLaneAI/pennylane-lightning/pull/247)

* Add Lightning GBenchmark Suite.
  [(#249)](https://github.com/PennyLaneAI/pennylane-lightning/pull/249)

* Support runtime and compile information.
  [(#253)](https://github.com/PennyLaneAI/pennylane-lightning/pull/253)

### Improvements

* Add `ENABLE_BLAS` build to CI checks.
  [(#249)](https://github.com/PennyLaneAI/pennylane-lightning/pull/249)

* Add more `clang-tidy` checks and kernel tests.
  [(#253)](https://github.com/PennyLaneAI/pennylane-lightning/pull/253)

* Add C++ code coverage to CI.
  [(#265)](https://github.com/PennyLaneAI/pennylane-lightning/pull/265)

* Skip over identity operations in `"lightning.qubit"`.
  [(#268)](https://github.com/PennyLaneAI/pennylane-lightning/pull/268)

### Bug fixes

* Update tests to remove `JacobianTape`.
  [(#260)](https://github.com/PennyLaneAI/pennylane-lightning/pull/260)

* Fix tests for MSVC.
  [(#264)](https://github.com/PennyLaneAI/pennylane-lightning/pull/264)

* Fix `#include <cpuid.h>` for PPC and AArch64 in Linux.
  [(#266)](https://github.com/PennyLaneAI/pennylane-lightning/pull/266)

* Remove deprecated tape execution methods.
  [(#270)](https://github.com/PennyLaneAI/pennylane-lightning/pull/270)

* Update `qml.probs` in `test_measures.py`.
  [(#280)](https://github.com/PennyLaneAI/pennylane-lightning/pull/280)

### Contributors

This release contains contributions from (in alphabetical order):

Ali Asadi, Chae-Yeun Park, Lee James O'Riordan, and Trevor Vincent

---

# Release 0.22.1

### Bug fixes

* Ensure `Identity ` kernel is registered to C++ dispatcher.
  [(#275)](https://github.com/PennyLaneAI/pennylane-lightning/pull/275)

---

# Release 0.22.0

### New features since last release

* Add Docker support.
  [(#234)](https://github.com/PennyLaneAI/pennylane-lightning/pull/234)

### Improvements

* Update quantum tapes serialization and Python tests.
  [(#239)](https://github.com/PennyLaneAI/pennylane-lightning/pull/239)

* Clang-tidy is now enabled for both tests and examples builds under Github Actions.
  [(#237)](https://github.com/PennyLaneAI/pennylane-lightning/pull/237)

* The return type of `StateVectorBase` data is now derived-class defined.
  [(#237)](https://github.com/PennyLaneAI/pennylane-lightning/pull/237)

* Update adjointJacobian and VJP methods.
  [(#222)](https://github.com/PennyLaneAI/pennylane-lightning/pull/222)

* Set GitHub workflow to upload wheels to Test PyPI.
  [(#220)](https://github.com/PennyLaneAI/pennylane-lightning/pull/220)

* Finalize the new kernel implementation.
  [(#212)](https://github.com/PennyLaneAI/pennylane-lightning/pull/212)

### Documentation

* Use of batching with OpenMP threads is documented.
  [(#221)](https://github.com/PennyLaneAI/pennylane-lightning/pull/221)

### Bug fixes

* Fix for OOM errors when using adjoint with large numbers of observables.
  [(#221)](https://github.com/PennyLaneAI/pennylane-lightning/pull/221)

* Add virtual destructor to C++ state-vector classes.
  [(#200)](https://github.com/PennyLaneAI/pennylane-lightning/pull/200)

* Fix a bug in Python tests with operations' `matrix` calls.
  [(#238)](https://github.com/PennyLaneAI/pennylane-lightning/pull/238)

* Refactor utility header and fix a bug in linear algebra function with CBLAS.
  [(#228)](https://github.com/PennyLaneAI/pennylane-lightning/pull/228)

### Contributors

This release contains contributions from (in alphabetical order):

Ali Asadi, Chae-Yeun Park, Lee James O'Riordan

---

# Release 0.21.0

### New features since last release

* Add C++ only benchmark for a given list of gates.
  [(#199)](https://github.com/PennyLaneAI/pennylane-lightning/pull/199)

* Wheel-build support for Python 3.10.
  [(#186)](https://github.com/PennyLaneAI/pennylane-lightning/pull/186)

* C++ support for probability, expectation value and variance calculations.
  [(#185)](https://github.com/PennyLaneAI/pennylane-lightning/pull/185)

* Add bindings to C++ expval, var, probs.
  [(#214)](https://github.com/PennyLaneAI/pennylane-lightning/pull/214)

### Improvements

* `setup.py` adds debug only when --debug is given
  [(#208)](https://github.com/PennyLaneAI/pennylane-lightning/pull/208)

* Add new highly-performant C++ kernels for quantum gates.
  [(#202)](https://github.com/PennyLaneAI/pennylane-lightning/pull/202)

The new kernels significantly improve the runtime performance of PennyLane-Lightning
for both differentiable and non-differentiable workflows. Here is an example workflow
using the adjoint differentiation method with a circuit of 5 strongly entangling layers:

```python
import pennylane as qml
from pennylane import numpy as np
from pennylane.templates.layers import StronglyEntanglingLayers
from numpy.random import random
np.random.seed(42)
n_layers = 5
n_wires = 6
dev = qml.device("lightning.qubit", wires=n_wires)

@qml.qnode(dev, diff_method="adjoint")
def circuit(weights):
    StronglyEntanglingLayers(weights, wires=list(range(n_wires)))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_wires)]

init_weights = np.random.random(StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_wires))
params = np.array(init_weights,requires_grad=True)
jac = qml.jacobian(circuit)(params)
```
The latest release shows improved performance on both single and multi-threaded evaluations!

<img src="https://raw.githubusercontent.com/PennyLaneAI/pennylane-lightning/v0.21.0-rc0/doc/_static/lightning_v20_v21_bm.png" width=50%/>

* Ensure debug info is built into dynamic libraries.
  [(#201)](https://github.com/PennyLaneAI/pennylane-lightning/pull/201)

### Documentation

* New guidelines on adding and benchmarking C++ kernels.
  [(#202)](https://github.com/PennyLaneAI/pennylane-lightning/pull/202)

### Bug fixes

* Update clang-format version
  [(#219)](https://github.com/PennyLaneAI/pennylane-lightning/pull/219)

* Fix failed tests on Windows.
  [(#218)](https://github.com/PennyLaneAI/pennylane-lightning/pull/218)

* Update clang-format version
  [(#219)](https://github.com/PennyLaneAI/pennylane-lightning/pull/219)

* Add virtual destructor to C++ state-vector classes.
  [(#200)](https://github.com/PennyLaneAI/pennylane-lightning/pull/200)

* Fix failed tests for the non-binary wheel.
  [(#213)](https://github.com/PennyLaneAI/pennylane-lightning/pull/213)

* Add virtual destructor to C++ state-vector classes.
  [(#200)](https://github.com/PennyLaneAI/pennylane-lightning/pull/200)

### Contributors

This release contains contributions from (in alphabetical order):

Ali Asadi, Amintor Dusko, Chae-Yeun Park, Lee James O'Riordan

---

# Release 0.20.1

### Bug fixes

* Fix missing header-files causing build errors in algorithms module.
  [(#193)](https://github.com/PennyLaneAI/pennylane-lightning/pull/193)

* Fix failed tests for the non-binary wheel.
  [(#191)](https://github.com/PennyLaneAI/pennylane-lightning/pull/191)

---
# Release 0.20.2

### Bug fixes

* Introduce CY kernel to Lightning to avoid issues with decomposition.
  [(#203)](https://github.com/PennyLaneAI/pennylane-lightning/pull/203)

### Contributors

This release contains contributions from (in alphabetical order):

Lee J. O'Riordan

# Release 0.20.1

### Bug fixes

* Fix missing header-files causing build errors in algorithms module.
  [(#193)](https://github.com/PennyLaneAI/pennylane-lightning/pull/193)

* Fix failed tests for the non-binary wheel.
  [(#191)](https://github.com/PennyLaneAI/pennylane-lightning/pull/191)

# Release 0.20.0

### New features since last release

* Add wheel-builder support for Python 3.10.
  [(#186)](https://github.com/PennyLaneAI/pennylane-lightning/pull/186)

* Add VJP support to PL-Lightning.
  [(#181)](https://github.com/PennyLaneAI/pennylane-lightning/pull/181)

* Add complex64 support in PL-Lightning.
  [(#177)](https://github.com/PennyLaneAI/pennylane-lightning/pull/177)

* Added examples folder containing aggregate gate performance test.
  [(#165)](https://github.com/PennyLaneAI/pennylane-lightning/pull/165)

### Breaking changes

### Improvements

* Update PL-Lightning to support new features in PL.
  [(#179)](https://github.com/PennyLaneAI/pennylane-lightning/pull/179)

### Documentation

* Lightning setup.py build process uses CMake.
  [(#176)](https://github.com/PennyLaneAI/pennylane-lightning/pull/176)

### Contributors

This release contains contributions from (in alphabetical order):

Ali Asadi, Chae-Yeun Park, Isidor Schoch, Lee James O'Riordan

---

# Release 0.19.0

* Add Cache-Friendly DOTC, GEMV, GEMM along with BLAS Support.
  [(#155)](https://github.com/PennyLaneAI/pennylane-lightning/pull/155)

### Improvements

* The performance of parametric gates has been improved.
  [(#157)](https://github.com/PennyLaneAI/pennylane-lightning/pull/157)

* AVX support is enabled for Linux users on Intel/AMD platforms.
  [(#157)](https://github.com/PennyLaneAI/pennylane-lightning/pull/157)

* PennyLane-Lightning has been updated to conform with clang-tidy
  recommendations for modernization, offering performance improvements across
  all use-cases.
  [(#153)](https://github.com/PennyLaneAI/pennylane-lightning/pull/153)

### Breaking changes

* Linux users on `x86_64` must have a CPU supporting AVX.
  [(#157)](https://github.com/PennyLaneAI/pennylane-lightning/pull/157)

### Bug fixes

* OpenMP built with Intel MacOS CI runners causes failures on M1 Macs. OpenMP is currently
  disabled in the built wheels until this can be resolved with Github Actions runners.
  [(#166)](https://github.com/PennyLaneAI/pennylane-lightning/pull/166)

### Contributors

This release contains contributions from (in alphabetical order):

Ali Asadi, Lee James O'Riordan

---

# Release 0.18.0

### New features since last release

* PennyLane-Lightning now provides a high-performance
  [adjoint Jacobian](http://arxiv.org/abs/2009.02823) method for differentiating quantum circuits.
  [(#136)](https://github.com/PennyLaneAI/pennylane-lightning/pull/136)

  The adjoint method operates after a forward pass by iteratively applying inverse gates to scan
  backwards through the circuit. The method is already available in PennyLane's
  `default.qubit` device, but the version provided by `lightning.qubit` integrates with the C++
  backend and is more performant, as shown in the plot below:

  <img src="https://raw.githubusercontent.com/PennyLaneAI/pennylane-lightning/master/doc/_static/lightning_adjoint.png" width=70%/>

  The plot compares the average runtime of `lightning.qubit` and `default.qubit` for calculating the
  Jacobian of a circuit using the adjoint method for a range of qubit numbers. The circuit
  consists of ten `BasicEntanglerLayers` with a `PauliZ` expectation value calculated on each wire,
  repeated over ten runs. We see that `lightning.qubit` provides a speedup of around two to eight
  times, depending on the number of qubits.

  The adjoint method can be accessed using the standard interface. Consider the following circuit:

  ```python
  import pennylane as qml

  wires = 3
  layers = 2
  dev = qml.device("lightning.qubit", wires=wires)

  @qml.qnode(dev, diff_method="adjoint")
  def circuit(weights):
      qml.templates.StronglyEntanglingLayers(weights, wires=range(wires))
      return qml.expval(qml.PauliZ(0))

  weights = qml.init.strong_ent_layers_normal(layers, wires, seed=1967)
  ```

  The circuit can be executed and its gradient calculated using:

    ```pycon
  >>> print(f"Circuit evaluated: {circuit(weights)}")
  Circuit evaluated: 0.9801286266677633
  >>> print(f"Circuit gradient:\n{qml.grad(circuit)(weights)}")
  Circuit gradient:
  [[[-1.11022302e-16 -1.63051504e-01 -4.14810501e-04]
    [ 1.11022302e-16 -1.50136528e-04 -1.77922957e-04]
    [ 0.00000000e+00 -3.92874550e-02  8.14523075e-05]]

   [[-1.14472273e-04  3.85963953e-02  0.00000000e+00]
    [-5.76791765e-05 -9.78478343e-02  0.00000000e+00]
    [-5.55111512e-17  0.00000000e+00 -1.11022302e-16]]]
  ```

* PennyLane-Lightning now supports all of the operations and observables of `default.qubit`.
  [(#124)](https://github.com/PennyLaneAI/pennylane-lightning/pull/124)

### Improvements

* A new state-vector class `StateVectorManaged` was added, enabling memory use to be bound to
  statevector lifetime.
  [(#136)](https://github.com/PennyLaneAI/pennylane-lightning/pull/136)

* The repository now has a well-defined component hierarchy, allowing each indepedent unit to be
  compiled and linked separately.
  [(#136)](https://github.com/PennyLaneAI/pennylane-lightning/pull/136)

* PennyLane-Lightning can now be installed without compiling its C++ binaries and will fall back
  to using the `default.qubit` implementation. Skipping compilation is achieved by setting the
  `SKIP_COMPILATION` environment variable, e.g., Linux/MacOS: `export SKIP_COMPILATION=True`,
  Windows: `set SKIP_COMPILATION=True`. This feature is intended for building a pure-Python wheel of
  PennyLane-Lightning as a backup for platforms without a dedicated wheel.
  [(#129)](https://github.com/PennyLaneAI/pennylane-lightning/pull/129)

* The C++-backed Python bound methods can now be directly called with wires and supplied parameters.
  [(#125)](https://github.com/PennyLaneAI/pennylane-lightning/pull/125)

* Lightning supports arbitrary unitary and non-unitary gate-calls from Python to C++ layer.
  [(#121)](https://github.com/PennyLaneAI/pennylane-lightning/pull/121)

### Documentation

* Added preliminary architecture diagram for package.
  [(#131)](https://github.com/PennyLaneAI/pennylane-lightning/pull/131)

* C++ API built as part of docs generation.
  [(#131)](https://github.com/PennyLaneAI/pennylane-lightning/pull/131)

### Breaking changes

* Wheels for MacOS <= 10.13 will no longer be provided due to XCode SDK C++17 support requirements.
  [(#149)](https://github.com/PennyLaneAI/pennylane-lightning/pull/149)

### Bug fixes

* An indexing error in the CRY gate is fixed. [(#136)](https://github.com/PennyLaneAI/pennylane-lightning/pull/136)

* Column-major data in numpy is now correctly converted to row-major upon pass to the C++ layer.
  [(#126)](https://github.com/PennyLaneAI/pennylane-lightning/pull/126)

### Contributors

This release contains contributions from (in alphabetical order):

Thomas Bromley, Lee James O'Riordan

---

# Release 0.17.0

### New features

* C++ layer now supports float (32-bit) and double (64-bit) templated complex data.
  [(#113)](https://github.com/PennyLaneAI/pennylane-lightning/pull/113)

### Improvements

* The PennyLane device test suite is now included in coverage reports.
  [(#123)](https://github.com/PennyLaneAI/pennylane-lightning/pull/123)

* Static versions of jQuery and Bootstrap are no longer included in the CSS theme.
  [(#118)](https://github.com/PennyLaneAI/pennylane-lightning/pull/118)

* C++ tests have been ported to use Catch2 framework.
  [(#115)](https://github.com/PennyLaneAI/pennylane-lightning/pull/115)

* Testing now exists for both float and double precision methods in C++ layer.
  [(#113)](https://github.com/PennyLaneAI/pennylane-lightning/pull/113)
  [(#115)](https://github.com/PennyLaneAI/pennylane-lightning/pull/115)

* Compile-time utility methods with `constexpr` have been added.
  [(#113)](https://github.com/PennyLaneAI/pennylane-lightning/pull/113)

* Wheel-build support for ARM64 (Linux and MacOS) and PowerPC (Linux) added.
  [(#110)](https://github.com/PennyLaneAI/pennylane-lightning/pull/110)

* Add support for Controlled Phase Gate (`ControlledPhaseShift`).
  [(#114)](https://github.com/PennyLaneAI/pennylane-lightning/pull/114)

* Move changelog to `.github` and add a changelog reminder.
  [(#111)](https://github.com/PennyLaneAI/pennylane-lightning/pull/111)

* Adds CMake build system support.
  [(#104)](https://github.com/PennyLaneAI/pennylane-lightning/pull/104)


### Breaking changes

* Removes support for Python 3.6 and adds support for Python 3.9.
  [(#127)](https://github.com/PennyLaneAI/pennylane-lightning/pull/127)
  [(#128)](https://github.com/PennyLaneAI/pennylane-lightning/pull/128)

* Compilers with C++17 support are now required to build C++ module.
  [(#113)](https://github.com/PennyLaneAI/pennylane-lightning/pull/113)

* Gate classes have been removed with functionality added to StateVector class.
  [(#113)](https://github.com/PennyLaneAI/pennylane-lightning/pull/113)

* We are no longer building wheels for Python 3.6.
  [(#106)](https://github.com/PennyLaneAI/pennylane-lightning/pull/106)

### Bug fixes

* PowerPC wheel-builder now successfully compiles modules.
  [(#120)](https://github.com/PennyLaneAI/pennylane-lightning/pull/120)

### Documentation

* Added community guidelines.
  [(#109)](https://github.com/PennyLaneAI/pennylane-lightning/pull/109)

### Contributors

This release contains contributions from (in alphabetical order):

Ali Asadi, Christina Lee, Thomas Bromley, Lee James O'Riordan

---

# Release 0.15.1

### Bug fixes

* The PennyLane-Lightning binaries are now built with NumPy 1.19.5, to avoid ABI
  compatibility issues with the latest NumPy 1.20 release. See
  [the NumPy release notes](https://numpy.org/doc/stable/release/1.20.0-notes.html#size-of-np-ndarray-and-np-void-changed)
  for more details.
  [(#97)](https://github.com/PennyLaneAI/pennylane-lightning/pull/97)

### Contributors

This release contains contributions from (in alphabetical order):

Josh Izaac, Antal Száva

---

# Release 0.15.0

### Improvements

* For compatibility with PennyLane v0.15, the `analytic` keyword argument
  has been removed. Statistics can still be computed analytically by setting
  `shots=None`.
  [(#93)](https://github.com/PennyLaneAI/pennylane-lightning/pull/93)

* Inverse gates are now supported.
  [(#89)](https://github.com/PennyLaneAI/pennylane-lightning/pull/89)

* Add new lightweight backend with performance improvements.
  [(#57)](https://github.com/PennyLaneAI/pennylane-lightning/pull/57)

* Remove the previous Eigen-based backend.
  [(#67)](https://github.com/PennyLaneAI/pennylane-lightning/pull/67)

### Bug fixes

* Re-add dispatch table after fixing static initialisation order issue.
  [(#68)](https://github.com/PennyLaneAI/pennylane-lightning/pull/68)

### Contributors

This release contains contributions from (in alphabetical order):

Thomas Bromley, Theodor Isacsson, Christina Lee, Thomas Loke, Antal Száva.

---

# Release 0.14.1

### Bug fixes

* Fixes a bug where the `QNode` would swap Lightning-Qubit to
  `DefaultQubitAutograd` on device execution due to the inherited
  `passthru_devices` entry of the `capabilities` dictionary.
  [(#61)](https://github.com/PennyLaneAI/pennylane-lightning/pull/61)

### Contributors

This release contains contributions from (in alphabetical order):

Antal Száva

---

# Release 0.14.0

### Improvements

* Extends support from 16 qubits to 50 qubits.
  [(#52)](https://github.com/PennyLaneAI/pennylane-lightning/pull/52)

### Bug fixes

* Updates applying basis state preparations to correspond to the
  changes in `DefaultQubit`.
  [(#55)](https://github.com/PennyLaneAI/pennylane-lightning/pull/55)

### Contributors

This release contains contributions from (in alphabetical order):

Thomas Loke, Tom Bromley, Josh Izaac, Antal Száva

---

# Release 0.12.0

### Bug fixes

* Updates capabilities dictionary to be compatible with core PennyLane
  [(#45)](https://github.com/PennyLaneAI/pennylane-lightning/pull/45)

* Fix install of Eigen for CI wheel building
  [(#44)](https://github.com/PennyLaneAI/pennylane-lightning/pull/44)

### Contributors

This release contains contributions from (in alphabetical order):

Tom Bromley, Josh Izaac, Antal Száva

---

# Release 0.11.0

Initial release.

This release contains contributions from (in alphabetical order):

Tom Bromley, Josh Izaac, Nathan Killoran, Antal Száva
