"""The state every rule works on, and the helpers rules use to run statements and checks.

Every interaction with the engine goes through Session, which records it with its outcome in
a trace: the statements, crashes, crash points and races of one workload. replay.py reruns a
trace without the model and minimizes it.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import signal
import sys
import time
from collections import Counter
from dataclasses import dataclass, field

from engine import Engine, EngineError
from hypothesis.stateful import precondition
from model import Model, canonical, cs_key_query, text_query
from strategies import C_GROUPS, CS_ROWS, CSR_ROWS
from triage import probe_of, signature
from wal_map import save_wal_notes, wal_state
from writesets import PERSON

# Every name rules are gated on, so --sim-skip can reject names that match nothing. Rules add
# theirs when their module is imported.
RULE_NAMES: set[str] = set()
EXTENSIONS = ("fts", "vector")

DUPLICATE_KEY = "duplicated primary key"
# C holds ids 0..rows-1 at the offsets of their ids, which SORTED BY CSR declares. Every open
# declares it again, since the declaration does not survive a reopen; only a new database's first
# open fills C, by COPY (straight into a node group on disk) or by CREATE (in-memory chunks).
C_SORTED = "ALTER TABLE C SET SORTED BY (id ASC) CSR"
# A COPY on several threads stores rows out of input order; the declaration is not checked.
ONE_THREAD = "CALL threads=1"
# The named graph and its table. USE GRAPH switches the default graph of every connection, so
# rules switch to it only around their own statements (Session.in_graph).
GRAPH = "g"
GRAPH_SCHEMA = "CREATE NODE TABLE GN(id INT64 PRIMARY KEY, v INT64)"
BLOB_SCHEMA = "CREATE NODE TABLE Blob(id INT64 PRIMARY KEY, s STRING)"
# A kept failure's copy of the files the last recovery started from, and the file in it that says
# how the simulator opened them (see reopen_image.py).
CRASH_IMAGE = "crash-image"
IMAGE_OPEN = "open.json"


def copy_c(start: int, count: int) -> str:
    """Rows of C; columns added later take their defaults."""
    rows = f"UNWIND range({start}, {start + count - 1}) AS i RETURN i, i % 1000, {text_query('i')}"
    return f"COPY C(id, v, s) FROM ({rows})"


def csr_setup(fill: str | None, threads: int) -> list[str]:
    create = f"CREATE (:C {{id: i, v: i % 1000, s: {text_query('i')}}})"
    fills = {
        "copy": [ONE_THREAD, copy_c(0, CSR_ROWS), f"CALL threads={threads}"],
        "create": [f"UNWIND range(0, {CSR_ROWS - 1}) AS i {create}"],
    }
    return [
        "CREATE NODE TABLE IF NOT EXISTS C(id INT64 PRIMARY KEY, v INT64, s STRING)",
        *(fills[fill] if fill else []),
        "CREATE REL TABLE IF NOT EXISTS CK(FROM C TO C)",
        "CREATE REL TABLE IF NOT EXISTS CK2(FROM C TO C, w INT64)",
        C_SORTED,
    ]


def copy_cs(start: int, count: int) -> str:
    rows = f"UNWIND range({start}, {start + count - 1}) AS i RETURN {cs_key_query('i')}, i"
    return f"COPY CS FROM ({rows})"


def cs_setup(fill: bool) -> list[str]:
    return [
        "CREATE NODE TABLE IF NOT EXISTS CS(id STRING PRIMARY KEY, n INT64)",
        *([copy_cs(0, CS_ROWS)] if fill else []),
    ]


@dataclass(frozen=True)
class Options:
    skipped: frozenset = field(default_factory=frozenset)  # rule names and variants to skip
    extensions: tuple = ()  # statements that load extensions after every open
    keep: bool = False  # keep each database directory after the run
    debug: bool = False  # run workers under gdb, so that crashes report native stacks
    traces: str = ""  # where the current workload's trace and files are written
    scratch: str = ""  # where the databases are created
    writers: str = "both"  # "single", "multi", or "both": the workload draws the mode

    @property
    def loaded(self) -> set[str]:
        """The extensions the load statements name."""
        return {name for name in EXTENSIONS if any(name in q.lower() for q in self.extensions)}


def gated(*names: str) -> None:
    """Registers names that rules check against Options.skipped without a decorator."""
    RULE_NAMES.update(names)


def enabled(name: str, writes: bool = True):
    """Runs the rule unless --sim-skip, --sim-focus or known.py turn `name` off. A rule that
    writes waits until no session holds a write transaction: in single-writer mode only one can
    be open, and in multi-writer mode the rules in rules/sessions.py write beside them."""
    gated(name)
    return precondition(
        lambda self: (
            self.engine is not None
            and name not in self.options.skipped
            and not (writes and self.session_writer() is not None)
        )
    )


def with_extension(name: str, extension: str | None = None):
    """Like enabled, and only when `extension` (or any extension, for None) is loaded."""
    gated(name)
    return precondition(
        lambda self: (
            self.engine is not None
            and bool(self.options.loaded if extension is None else extension in self.options.loaded)
            and name not in self.options.skipped
            and self.session_writer() is None
        )
    )


def diff(actual: Counter, expected: Counter) -> str:
    missing = list((expected - actual).items())[:5]
    unexpected = list((actual - expected).items())[:5]
    return f"missing={missing} unexpected={unexpected}"


RULE_MARKERS = ("hypothesis_stateful_rule", "hypothesis_stateful_invariant")
# Every failure this process recorded, for the terminal summary: kind, slug, directory, and for a
# wrong result the probe and its wrong rows.
FAILURES: list[tuple] = []
# How often each rule or invariant ran a statement, and how many workloads ended on a known
# recovery failure, for the terminal summary.
RULE_RUNS: Counter = Counter()
RECOVERY_SKIPS: Counter = Counter()
# Recovery failures after a kill that are known and not filed; while their gate is on, a workload
# that hits one is discarded instead of failing, so that crash ops keep running.
RECOVERY_FAILURES = {
    "recovery_duplicate_key": "Found duplicated primary key value",
    "recovery_catalog_exists": "already exists in catalog",
}


def failure_kind(error: BaseException) -> str:
    message = str(error)
    if isinstance(error, EngineError):
        return "error"
    if message.startswith("engine hung"):
        return "hung"
    if message.startswith("engine process died"):
        return "died"
    return "wrong result"


def outcome_of(error: BaseException) -> str:
    if isinstance(error, EngineError):
        return f"error: {error}"
    message = str(error)
    if message.startswith("engine hung"):
        return f"hung: {message}"
    if message.startswith("engine process died"):
        return f"died: {message}"
    return "ok"


class Session:
    options = Options()
    engine: Engine | None = None
    model: Model
    path: str  # the database
    dir: str  # the database's directory
    files: str  # where rules write the files they COPY, kept with the trace
    config: dict
    trace: list
    kept: dict  # names of the prepared statements the current worker keeps
    # Open transactions on the session connections (rules/sessions.py), by connection.
    txns: dict
    # (commit number, Writes) of the commits an open write transaction overlaps.
    commit_log: list
    commit_number: int = 0
    # How many more statements may wait out the 5 s for an open writer (see overlap_allowed).
    slow_waits: int = 0

    def rolled_back(self, txn) -> None:
        """`txn` ended without committing, by a rollback or a crash: the SERIAL of each table it
        inserted into goes back, over the ids overlapping writers took since."""
        self.model.discarded(txn.view)
        others = [t.writes for t in self.txns.values() if t.kind == "write" and t is not txn]
        others += [w for n, w in self.commit_log if n > txn.start]
        tables = txn.writes.staged - {PERSON}
        self.model.serial_rewound |= any(tables & w.staged for w in others)

    def recreate_safe(self, table: int) -> bool:
        """Whether creating table `table` leaves open snapshots able to read it: one that still
        sees a dropped table of that name then fails on it (table_recreate)."""
        if "table_recreate" not in self.options.skipped:
            return True
        return not any(table in txn.view.tables for txn in self.txns.values())

    def session_writer(self) -> int | None:
        """The first session connection holding a write transaction, if any."""
        return next((conn for conn, txn in self.txns.items() if txn.kind == "write"), None)

    @property
    def multi_writes(self) -> bool:
        """Whether write transactions may overlap."""
        return self.config.get("enable_multi_writes", False)

    def checkpoint_keeps_snapshots(self) -> bool:
        """Whether a CHECKPOINT now leaves the sessions' snapshots alone: a checkpoint breaks
        open read-only transactions (#1184), also the one COPY and CREATE INDEX force, and removes
        a dropped table that a snapshot still reads (snapshot_dropped_table)."""
        if "snapshot_checkpoint" in self.options.skipped and self.txns:
            return False
        if "snapshot_dropped_table" not in self.options.skipped:
            return True
        return all(set(txn.view.tables) <= set(self.model.tables) for txn in self.txns.values())

    def drop_table_safe(self, table: int) -> bool:
        """Whether dropping `table` keeps open snapshots readable: with automatic checkpoints on,
        the next commit may run one (snapshot_dropped_table)."""
        if "snapshot_dropped_table" not in self.options.skipped:
            return True
        if self.config["checkpoint_threshold"] == -1:
            return True
        return not any(table in txn.view.tables for txn in self.txns.values())

    def column_drop_safe(self) -> bool:
        """A checkpoint after a column is dropped renumbers columns under the read-only snapshots
        open at the drop, which then crash or read another column (snapshot_column_drop)."""
        return "snapshot_column_drop" not in self.options.skipped or not any(
            txn.kind == "read" for txn in self.txns.values()
        )

    def snapshot_write_safe(self, kind: str, id) -> bool:
        """Whether a committed update or delete of Person `id` stays clear of two bugs that an
        open read-only snapshot hits at the next checkpoint: the updated value lands on another
        row (snapshot_update), and a row inserted after the snapshot began and then deleted
        becomes visible to it (snapshot_insert_delete)."""
        readers = [txn.view for txn in self.txns.values() if txn.kind == "read"]
        if not readers or id not in self.model.persons:
            return True
        skipped = self.options.skipped
        if kind in ("set_age", "update"):
            return "snapshot_update" not in skipped
        if kind == "delete":
            hidden = any(id not in view.persons for view in readers)
            return not (hidden and "snapshot_insert_delete" in skipped)
        return True

    def has_partitions(self) -> bool:
        """Whether the partitioned table L exists: only while its rules run, so that a gated
        partition bug cannot end workloads that never touch it."""
        return "partitions" not in self.options.skipped

    def copy_person_safe(self) -> bool:
        """Whether a COPY into Person keeps index lookups right: rows COPY loads never reach an
        ART index on a Person column (art_copy)."""
        return self.model.age_index is None or "art_copy" not in self.options.skipped

    def has_csr(self) -> bool:
        """Whether C and CK exist: only while the csr rules run."""
        return "csr" not in self.options.skipped

    def has_graph(self) -> bool:
        """Whether the named graph g exists: only while its rules run."""
        return "graphs" not in self.options.skipped

    def has_blobs(self) -> bool:
        """Whether Blob, whose long strings storage_limit writes, exists: while either of its
        limits runs."""
        skipped = self.options.skipped
        limits = {"limit_files", "limit_db_size"}
        return "storage_limit" not in skipped and not limits <= skipped

    def has_unique(self) -> bool:
        """Whether U, the table with UNIQUE constraints, exists: only while its rules run."""
        return not {"unique", "unique_writers"} <= self.options.skipped

    def has_string_keys(self) -> bool:
        """Whether CS exists: only while its rules run."""
        return self.has_csr() and "string_keys" not in self.options.skipped

    def loads(self) -> list[str]:
        """The statements each open runs before the rules: extension loads and the C and CS
        tables, filled on the database's first open."""
        first = self.model.big.rows == 0
        return self.table_loads(getattr(self, "c_fill", None) if first else None, first)

    def reopen_loads(self) -> list[str]:
        """What loads() returns on every open after a database's first."""
        return self.table_loads(None, False)

    def table_loads(self, c_fill: str | None, cs_fill: bool) -> list[str]:
        loads = list(self.options.extensions)
        if self.has_csr():
            loads += csr_setup(c_fill, self.config["max_num_threads"])
        if self.has_string_keys():
            loads += cs_setup(cs_fill)
        return loads

    # Engine lifecycle

    def start_trace(self) -> None:
        self.trace = []
        op = dict(op="open", config=self.config, loads=self.loads())
        op["reopen_loads"], op["c_groups"] = self.reopen_loads(), C_GROUPS
        self.traced(op, self.open_engine)
        op["build"] = self.engine.build

    def current_rule(self) -> str | None:
        """The rule or invariant of this machine that is running, from the call stack."""
        frame = sys._getframe(1)
        while frame:
            method = getattr(type(self), frame.f_code.co_name, None)
            if frame.f_locals.get("self") is self and any(
                hasattr(method, marker) for marker in RULE_MARKERS
            ):
                return frame.f_code.co_name
            frame = frame.f_back
        return None

    def record_failure(self, error: BaseException) -> dict:
        """Appends the failure to the trace: its kind, its message (with native stacks for a
        crash or hang) and its signature (see triage.py)."""
        kind, message = failure_kind(error), str(error)
        step = next(
            (
                op
                for op in reversed(self.trace)
                if op.get("outcome", "ok") != "ok" and not op.get("expected")
            ),
            self.trace[-1],
        )
        record = dict(op="failure", kind=kind, message=message[:8000])
        record["signature"] = signature(kind, step, message)
        if kind == "wrong result" and (probe := probe_of(step, message)):
            record["probe"], record["rows"] = probe
        self.trace.append(record)
        return record

    def save_trace(self) -> None:
        with open(os.path.join(self.files, "trace.json"), "w") as f:
            json.dump(self.trace, f, indent=1, default=str)

    def traced(self, op: dict, call):
        """Records `op` with the rule it belongs to, runs `call` and records how it ended."""
        op["rule"] = self.current_rule()
        if op["rule"] != getattr(self, "last_rule", None):
            RULE_RUNS[op["rule"] or op["op"]] += 1
        self.last_rule = op["rule"]
        self.trace.append(op)
        start = time.monotonic()
        try:
            result = call()
        except (EngineError, AssertionError) as e:
            op["outcome"] = outcome_of(e)
            raise
        finally:
            op["ms"] = round((time.monotonic() - start) * 1000)
        op["outcome"] = "ok"
        return result

    def open_engine(
        self,
        inject: tuple[str, int] | None = None,
        crashed: bool = False,
        overrides: dict | None = None,
    ) -> None:
        """Starts a worker on the database; `overrides` change settings for this worker only."""
        self.engine = None
        self.kept = {}
        # A new worker has new connections, without transactions.
        for txn in getattr(self, "txns", {}).values():
            self.rolled_back(txn)
        self.txns = {}
        self.commit_log = []
        # Closing checkpoints, so a clean reopen starts from a checkpoint; recovery after a crash
        # replays the WAL but leaves the column-ID gaps it found.
        if getattr(self, "model", None) is not None and not crashed:
            self.model.checkpointed()
        config = {**self.config, **(overrides or {})}
        if crashed:
            self.save_crash_image(config)
            self.trace[-1]["wal"] = wal_state(self.path)
        if inject:
            # With one worker thread, the caller and the worker take turns, so the n-th call
            # of a syscall is the same call in every run.
            config = {**config, "max_num_threads": 1}
        try:
            self.engine = Engine(self.path, config, self.loads(), inject, self.options.debug)
        except EngineError as e:
            known = [gate for gate, text in RECOVERY_FAILURES.items() if text in str(e)]
            if crashed and known and known[0] in self.options.skipped:
                self.start_over(known[0])
                return
            raise

    def start_over(self, gate: str) -> None:
        """Goes on with a fresh database after a known recovery failure: discarding the workload
        would make Hypothesis see a timing-dependent outcome as flaky data generation."""
        RECOVERY_SKIPS[gate] += 1
        self.started_over = True
        old, image = self.dir, self.crash_image()
        self.new_database(fresh=True)
        if not self.options.keep:
            shutil.rmtree(old, ignore_errors=True)
            shutil.rmtree(image, ignore_errors=True)

    def crash_image(self) -> str:
        return f"{self.dir}-image"

    def save_crash_image(self, config: dict) -> None:
        """Copies the files recovery is about to start from, with how to open them, since recovery
        changes them. Evidence is optional: without room for it the workload goes on."""
        image = self.crash_image()
        shutil.rmtree(image, ignore_errors=True)
        try:
            shutil.copytree(self.dir, image)
            with open(os.path.join(image, IMAGE_OPEN), "w") as f:
                json.dump(dict(config=config, loads=self.loads()), f)
        except OSError as e:
            shutil.rmtree(image, ignore_errors=True)
            print(f"no crash image: {e}", file=sys.stderr)

    def keep_database_files(self, kept: str) -> None:
        """Adds the WAL files as they are now and the last crash image to a kept failure. An image
        appears only once it is whole, since reopen_image.py opens whatever it finds."""
        partial = os.path.join(kept, f"{CRASH_IMAGE}.partial")
        try:
            for wal in glob.glob(f"{self.path}.wal*"):
                shutil.copy2(wal, kept)
            if os.path.isdir(self.crash_image()):
                shutil.copytree(self.crash_image(), partial)
                os.replace(partial, os.path.join(kept, CRASH_IMAGE))
                save_wal_notes(os.path.join(kept, CRASH_IMAGE))
            save_wal_notes(kept)
        except OSError as e:
            shutil.rmtree(partial, ignore_errors=True)
            print(f"database files not kept: {e}", file=sys.stderr)

    def reopen_engine(self, overrides: dict | None = None, clean: bool = True) -> None:
        """Closes the database and opens it again; `clean` is false when the checkpoint that
        closing runs may have failed, so that recovery replays the WAL."""
        self.started_over = False
        op = dict(op="reopen", **({"config": overrides} if overrides else {}))
        self.traced(
            op,
            lambda: (self.engine.close(), self.open_engine(crashed=not clean, overrides=overrides)),
        )

    def crash_engine(self, overrides: dict | None = None) -> None:
        self.started_over = False
        op = dict(op="crash", **({"config": overrides} if overrides else {}))
        self.traced(
            op, lambda: (self.engine.kill(), self.open_engine(crashed=True, overrides=overrides))
        )

    def tear_wal_at(self, offset: int) -> None:
        """Kills the engine, cuts the WAL to `offset` bytes, as a short write or a lost page does,
        and opens the engine again."""
        self.started_over = False

        def call():
            self.engine.kill()
            os.truncate(f"{self.path}.wal", offset)
            self.open_engine(crashed=True)

        self.traced(dict(op="tear", offset=offset), call)

    def open_again(self) -> None:
        """Opens the database with the workload's settings after an open that failed."""
        self.traced(dict(op="open_again"), lambda: self.open_engine(crashed=True))

    def limit_files(self, size: int | None) -> None:
        """Fails the worker's writes past `size` bytes of any file, as a full disk would; None
        lifts the limit. A new worker starts without one."""
        self.traced(dict(op="limit", size=size), lambda: self.engine.limit(size))

    def kill_at(self, query: str, syscall: str, n: int) -> None:
        """Kills the running worker at the n-th call of `syscall` in the statement, by strace
        attached to it, or after the statement if it makes fewer, and opens the engine again.
        Unlike crash_at_syscall_point, the worker keeps what it holds until then: open snapshots
        and a WAL that a pinned checkpoint kept."""

        self.started_over = False

        def call():
            self.engine.kill_at(syscall, n)
            try:
                self.engine.execute(query, {})
            except AssertionError:
                if self.engine.process.exitcode != -signal.SIGKILL:
                    raise
            except EngineError:
                pass
            self.engine.kill()
            self.open_engine(crashed=True)

        self.traced(dict(op="kill_at", query=query, syscall=syscall, n=n), call)

    def in_graph(self, call):
        """Runs `call` with the named graph as the default graph, which every connection
        shares, and switches back to the main graph after it, unless the worker died."""
        self.ok(f"USE GRAPH {GRAPH}")
        try:
            return call()
        finally:
            if self.engine is not None and self.engine.process.is_alive():
                self.ok("USE GRAPH main")

    def graph_rows(self) -> Counter:
        return Counter(self.in_graph(lambda: self.rows("MATCH (n:GN) RETURN n.id, n.v")))

    def blob_rows(self) -> Counter:
        return Counter(self.rows("MATCH (b:Blob) RETURN b.id, size(b.s)"))

    def crash_during_statement(self, query: str, delay: float) -> None:
        """Sends a statement, kills the engine `delay` seconds later and opens it again."""

        self.started_over = False

        def call():
            self.engine.start(query)
            time.sleep(delay)
            self.engine.kill()
            self.open_engine(crashed=True)

        self.traced(dict(op="crash_during", query=query, delay=delay), call)

    def crash_during_writers(self, writers: list, acks: str, delay: float) -> None:
        """Starts `writers`, one thread and connection each, kills the engine `delay` seconds
        later and opens it again; see engine.start_writers for `acks`."""

        self.started_over = False

        def call():
            self.engine.start_writers(writers, acks)
            time.sleep(delay)
            self.engine.kill()
            self.open_engine(crashed=True)

        op = dict(op="crash_writers", writers=writers, acks=acks, delay=delay)
        self.traced(op, call)

    def crash_at_syscall_point(self, query: str, syscall: str, n: int) -> None:
        """Reopens the engine under strace, which kills it at the n-th call of `syscall`, runs
        the statement, and opens the engine again normally."""

        self.started_over = False

        def call():
            self.engine.close()
            try:
                self.open_engine(inject=(syscall, n))
                self.engine.execute(query, {})
                self.engine.close()
            except AssertionError as e:
                if "died" not in str(e):
                    raise
            except EngineError:
                # A statement killed during open fails, which is the crash being tested. One that
                # fails by itself leaves its worker running, which must not share the files.
                if self.engine:
                    self.engine.kill()
            self.open_engine(crashed=True)

        self.traced(dict(op="crash_at", query=query, syscall=syscall, n=n), call)

    # Statements

    def run(self, query: str, params: dict | None = None, conn: int = 0) -> list:
        op = dict(op="execute", conn=conn, query=query, params=params or {})
        return self.traced(op, lambda: self.engine.execute(query, params or {}, conn))

    def ok(self, query: str, params: dict | None = None, conn: int = 0) -> None:
        self.run(query, params, conn)

    def fails(self, query: str, params: dict | None, error: str, conn: int = 0) -> None:
        """The statement must fail with a message containing `error`."""
        try:
            self.run(query, params, conn)
        except EngineError as e:
            self.trace[-1]["expected"] = True
            assert error in str(e), f"{query} {params} failed with {e!r}, expected {error!r}"
            return
        raise AssertionError(f"expected an error with {error!r}: {query} {params}")

    def hold_results(self, conn: int) -> int:
        return self.traced(dict(op="hold", conn=conn), lambda: self.engine.hold(conn))

    def release_results(self) -> None:
        self.traced(dict(op="release"), self.engine.release)

    def rows(self, query: str, params: dict | None = None, conn: int = 0) -> list[tuple]:
        return [canonical(row) for row in self.run(query, params, conn)]

    def columns(self, query: str, conn: int = 0) -> tuple[list[str], list[tuple]]:
        op = dict(op="columns", conn=conn, query=query, params={})
        names, rows = self.traced(op, lambda: self.engine.columns(query, {}, conn))
        return names, [canonical(row) for row in rows]

    def prepare_named(self, name: str, query: str, params: dict) -> None:
        op = dict(op="prepare", name=name, query=query, params=params)
        self.traced(op, lambda: self.engine.prepare(name, query, params))

    def run_named(self, name: str, params: dict) -> list[tuple]:
        op = dict(op="run", name=name, params=params)
        return [canonical(row) for row in self.traced(op, lambda: self.engine.run(name, params))]

    def check(
        self,
        query: str,
        params: dict,
        expected: list,
        ordered: bool = False,
        conn: int = 0,
        alone: bool = False,
    ) -> None:
        """Runs the query four ways and compares each result with `expected`: a statement
        prepared now, executed again so that it reuses its cached plan, the driver's own path
        (which caches prepared statements across steps when there are parameters), and on the
        single-threaded connection. Inside a transaction (`alone`, or a session connection)
        another connection would see another state, so the query runs on `conn` only."""
        expected = [canonical(row) for row in expected]
        runs = {"fresh plan": None, "cached plan": None}
        if conn not in self.txns or "snapshot_prepared" not in self.options.skipped:
            runs["driver"] = self.rows(query, params, conn)
        if conn == 0 and not alone:
            runs["single thread"] = self.rows(query, params, 1)
        op = dict(op="prepared", conn=conn, query=query, params=params)
        prepared = self.traced(op, lambda: self.engine.execute_prepared(query, params, conn))
        runs["fresh plan"], runs["cached plan"] = ([canonical(r) for r in rs] for rs in prepared)
        for how, actual in runs.items():
            same = actual == expected if ordered else Counter(actual) == Counter(expected)
            assert same, (query, params, how, actual, expected)

    def check_race(self, writes: list, queries: list[str], states: list, num_readers: int) -> None:
        """Runs `writes` against readers of `queries`; every read must be one of `states`, the
        committed state after each write, no reader may go back to an earlier one, and the last
        read, after all writes, must see the final state."""
        op = dict(op="race", writes=writes, queries=queries, readers=num_readers)
        observations, errors = self.traced(
            op, lambda: self.engine.race(writes, queries, num_readers)
        )
        op["errors"] = errors
        assert not errors, errors
        # A checkpoint during the race lets a read-only transaction's later queries see newer
        # commits (snapshot_rel_scan): each query is then checked on its own.
        checkpoints = self.config["checkpoint_threshold"] != -1 or any(
            query.startswith(("COPY", "CHECKPOINT")) for query, _ in writes
        )
        torn = "snapshot_rel_scan" in self.options.skipped and checkpoints
        parts = [slice(q, q + 1) for q in range(len(queries))] if torn else [slice(None)]
        for reader in observations:
            for part in parts:
                position = 0
                for seen in reader:
                    matches = [
                        i for i in range(position, len(states)) if states[i][part] == seen[part]
                    ]
                    assert matches, (
                        f"a reader saw {seen}, which is not a committed state at or after "
                        f"step {position}: {states}"
                    )
                    position = matches[0]
            assert reader[-1] == states[-1], (reader[-1], states[-1])

    def person_rows(self, model: Model | None = None, conn: int = 0) -> Counter:
        """Person's rows, with the columns `model` (by default the committed one) has."""
        columns = "".join(f", p.{column}" for column in (model or self.model).columns)
        return Counter(self.rows(f"MATCH (p:Person) RETURN p.id{columns}", None, conn))
