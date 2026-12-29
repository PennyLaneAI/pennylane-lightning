.. _lightning_parallelism:

Multi-threading on CPUs
***********************

The Lightning CPU simulators can run parts of a workload on several CPU threads, but more
threads do not always make a program faster. This page explains what runs in parallel, how to
set the number of threads, and which settings suit common workloads.

What runs in parallel
=====================

``lightning.qubit``
    In the Linux wheels, gate application, expectation values, probabilities and adjoint
    gradients use OpenMP threads. The macOS wheels are built without OpenMP and run
    on a single thread. To use OpenMP on macOS, see :ref:`lightning_qubit_macos_openmp`.

``lightning.kokkos``
    The Linux wheels use the Kokkos OpenMP backend, so gate application, measurements and
    gradients run on several threads. The macOS wheels use the serial backend.

Lightning has no batch dimension, so batched inputs, from parameter broadcasting or vectorized
with ``catalyst.vmap``, run as one circuit per batch element and do not add parallelism.

Setting the number of threads
=============================

Set ``OMP_NUM_THREADS`` before importing PennyLane. On Linux, the OpenMP runtime reads it when
Lightning is loaded and ignores later changes. If it is unset, OpenMP starts one thread per
available CPU.

.. code-block:: bash

    export OMP_NUM_THREADS=4
    python <your_file>.py

.. code-block:: python

    import os
    os.environ["OMP_NUM_THREADS"] = "4"

    import pennylane2 as qp

For ``lightning.kokkos``, you can also pass the number of threads to the first device you
create. Kokkos is initialized once per process, so later devices cannot change it:

.. code-block:: python

    import pennylane2 as qp
    from pennylane_lightning.lightning_kokkos_ops import InitializationSettings

    args = InitializationSettings().set_num_threads(4)
    dev = qp.device("lightning.kokkos", wires=24, kokkos_args=args)

Kokkos warns if ``OMP_PROC_BIND`` is unset. For best performance, set ``OMP_PROC_BIND=spread``
and ``OMP_PLACES=threads``.

Choosing settings for your workload
===================================

The work per gate grows with the size of the state vector, while starting threads has a fixed
cost. With fewer than about 16 qubits, the work per gate is usually too small for threads to
help, and extra threads can slow a simulation down. The best number of threads also depends on
the CPU and its memory bandwidth, and using every core is not always fastest, so time your
circuit with a few values of ``OMP_NUM_THREADS``.

**Large circuits (about 20 qubits or more).** Run one process and try ``OMP_NUM_THREADS`` up to
the number of physical cores, or use a GPU device.

**Many small circuits**, such as a data set fed through a 10-qubit circuit. Threads do not help
here, and ``default.qubit`` is usually much faster, since it processes the whole batch at once
with parameter broadcasting; for training, use it with JAX or PyTorch and
``diff_method="backprop"``. To stay on Lightning, set ``OMP_NUM_THREADS=1`` and run independent
circuits in separate processes, for example with ``concurrent.futures.ProcessPoolExecutor``.
Leave ``OMP_PROC_BIND`` unset in that case, as it can pin every process to the same core.

**Gradients of several expectation values.** On ``lightning.qubit``, the adjoint method (the
default) computes the gradient of each observable on its own thread, with one copy of the state
vector per observable. If the QNode returns several Hamiltonians with many terms, creating the
device with ``batch_obs=True`` splits each Hamiltonian into ``OMP_NUM_THREADS`` groups of terms
that run in parallel. This uses more memory, one state vector copy per group, and has no effect
if ``OMP_NUM_THREADS`` is unset.
