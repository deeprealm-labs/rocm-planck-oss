"""Framework adapters for the planck GPU core.

Each adapter is optional and imports its framework lazily, so importing
``planck.adapters`` (or planck itself) never requires qiskit / cirq / pennylane:

    from planck.adapters.qiskit    import statevector, expectation, PlanckEstimator
    from planck.adapters.cirq      import statevector, expectation, PlanckSimulator
    from planck.adapters.pennylane import PlanckDevice   # qml.device("planck.qubit")

The whole bridge to the core is two functions in ``planck.adapters._common``
(``apply_op`` + ``bit_reverse_endianness``); see that module to add a new framework.
"""
