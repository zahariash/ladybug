"""Random workloads against an in-memory model of what the database should contain.

Hypothesis drives random sequences of steps on one database (see rules/):

- writes with edge values, bulk COPY of nodes and edges, and a partitioned table;
- transactions with writes and DDL that commit, roll back or crash, and must see their own
  writes; a statement that fails midway, which must leave nothing behind;
- DDL: macros, tables, ALTER TABLE ADD/DROP/RENAME on nodes and edges, table renames, Person's
  primary-key index, and with --sim-extensions full-text and vector indexes;
- prepared statements kept across DDL, which must act as if prepared after it;
- checkpoints, clean reopens, crashes between statements, and crashes in the middle of a large
  statement, after which the data must be all of it or none;
- batches of writes racing readers, each of which must see committed states, in order.

The database runs in a worker process (engine.py), so a crash is a SIGKILL followed by WAL
replay, and an engine segfault or hang fails the test instead of the run. After every step the
data and the catalog are checked against the model (checks.py), and query rules compare their
results with it four ways (Session.check): a freshly prepared statement, the same statement
again on its cached plan, the driver's own path and a single-threaded connection. Failures
shrink to a minimal sequence of steps, except those that depend on timing; every workload
also records a trace of its engine interactions, which replay.py reruns and minimizes without
the model.

Rules that hit the known bugs in known.py are off unless --sim-known is given. See
docs/testing.md for how to run it.
"""

from __future__ import annotations

import hypothesis.core
from hypothesis import seed, settings
from hypothesis.errors import FlakyStrategyDefinition
from hypothesis.stateful import run_state_machine_as_test
from machine import LadybugSim
from session import FAILURES, RULE_RUNS


def test_simulation(sim_options, sim_settings) -> None:
    LadybugSim.options = sim_options
    LadybugSim.workloads = 0
    failures, restarts = len(FAILURES), 0
    while (left := sim_settings.max_examples - LadybugSim.workloads) > 0:
        try:
            rest = settings(sim_settings, max_examples=left)
            run_state_machine_as_test(LadybugSim, settings=rest)
            return
        except FlakyStrategyDefinition:
            # No engine failure: a step's outcome depended on timing (a kill in mid-statement, a
            # full disk), so a workload that drew the same choices again met another state. The
            # workloads left run on another seed.
            if len(FAILURES) > failures:
                raise
            restarts += 1
            RULE_RUNS["restart: flaky data generation"] += 1
            if hypothesis.core.global_force_seed is not None:
                seed(f"{hypothesis.core.global_force_seed}-{restarts}")(LadybugSim)
