"""Rules for UNIQUE constraints: U's k is always unique, its s while the constraint u_s exists.

NULL never clashes. A statement that violates a constraint fails and leaves nothing, also the
rows of a COPY before the clashing one; a key is free again once its row is deleted or the
transaction that inserted it ends without committing.
"""

from __future__ import annotations

import os
import tempfile
from collections import Counter

import hypothesis.strategies as st
from engine import EngineError
from hypothesis.stateful import precondition, rule
from model import Model
from rules.data import csv_field
from session import DUPLICATE_KEY, Session, diff, enabled

UNIQUE_SCHEMA = [
    "CREATE NODE TABLE U(id INT64 PRIMARY KEY, k INT64, s STRING, n INT64)",
    "CREATE CONSTRAINT u_k FOR (u:U) REQUIRE u.k IS UNIQUE",
]
CREATE_U_S = "CREATE CONSTRAINT u_s FOR (u:U) REQUIRE u.s IS UNIQUE"
VIOLATED = "Unique constraint {} violated"
CONSTRAINED = "used in unique constraint"
INSERT = "CREATE (:U {id: $id, k: $k, s: $s, n: 0})"
# Few values, so that rows clash; strings on both sides of the 12 bytes kept inline.
unique_ids = st.integers(0, 30)
unique_ks = st.one_of(st.none(), st.integers(0, 12))
unique_texts = st.one_of(
    st.none(), st.sampled_from(["", "a", "b", "x" * 12, "x" * 13, "unique-value-000001"])
)
# Rows of a COPY start here, with keys no other rule draws; COPYs stop once U holds BULK_CAP rows.
BULK_START = 10_000
BULK_CAP = 12_000
unique_op = st.one_of(
    st.tuples(st.just("insert"), unique_ids, unique_ks, unique_texts),
    st.tuples(st.just("delete"), unique_ids, st.none(), st.none()),
    st.tuples(st.just("touch"), unique_ids, st.integers(-5, 5), st.none()),
)


class ConstraintRules(Session):
    def unique_step(self, model: Model, kind: str, id: int, k, s) -> tuple[str, dict, str | None]:
        """The statement of an op on U, and the error it must fail with."""
        if kind == "delete":
            return "MATCH (u:U {id: $id}) DELETE u", dict(id=id), None
        if kind == "touch":
            return "MATCH (u:U {id: $id}) SET u.n = $n", dict(id=id, n=k), None
        error = DUPLICATE_KEY if id in model.uniq else None
        if error is None and (clash := model.unique_clash(id, k, s)):
            error = VIOLATED.format(clash)
        return INSERT, dict(id=id, k=k, s=s), error

    def apply_unique(self, model: Model, kind: str, id: int, k, s) -> None:
        if kind == "delete":
            model.uniq.pop(id, None)
        elif kind == "touch" and id in model.uniq:
            model.uniq[id] = (*model.uniq[id][:2], k)
        elif kind == "insert":
            model.uniq[id] = (k, s, 0)

    @enabled("unique")
    @rule(write=unique_op)
    def write_unique(self, write):
        kind, id, k, s = write
        if kind == "insert" and id in self.model.uniq and self.model.unique_clash(id, k, s):
            return  # which of the two errors comes first is not specified
        query, params, error = self.unique_step(self.model, kind, id, k, s)
        if error:
            self.fails(query, params, error)
            return
        self.ok(query, params)
        self.apply_unique(self.model, kind, id, k, s)

    @enabled("unique")
    @precondition(lambda self: self.model.uniq)
    @rule(data=st.data(), k=unique_ks)
    def set_unique_key(self, data, k):
        """A constrained property cannot be SET, whatever the value; the row keeps its key."""
        id = data.draw(st.sampled_from(sorted(self.model.uniq)))
        self.fails("MATCH (u:U {id: $id}) SET u.k = $k", dict(id=id, k=k), CONSTRAINED)

    @enabled("unique")
    @precondition(lambda self: self.model.uniq and not self.model.uniq_s)
    @rule(data=st.data(), s=unique_texts)
    def set_unique_text(self, data, s):
        """Without u_s, s takes any value, also one another row holds."""
        id = data.draw(st.sampled_from(sorted(self.model.uniq)))
        self.ok("MATCH (u:U {id: $id}) SET u.s = $s", dict(id=id, s=s))
        k, _, n = self.model.uniq[id]
        self.model.uniq[id] = (k, s, n)

    @enabled("unique")
    @rule()
    def toggle_text_constraint(self):
        """u_s cannot be created over rows that share an s."""
        if self.model.uniq_s:
            self.ok("DROP CONSTRAINT u_s")
            self.model.uniq_s = False
            return
        texts = [s for _, s, _ in self.model.uniq.values() if s is not None]
        if len(set(texts)) < len(texts):
            self.fails(CREATE_U_S, None, VIOLATED.format("u_s"))
            return
        self.ok(CREATE_U_S)
        self.model.uniq_s = True

    @enabled("unique")
    @precondition(
        lambda self: self.checkpoint_keeps_snapshots() and len(self.model.uniq) < BULK_CAP
    )
    @rule(count=st.sampled_from([1, 300, 3000]), clash=st.sampled_from([None, "k", "s", "inside"]))
    def copy_unique(self, count, clash):
        """A COPY of rows with their own keys; one whose last row repeats a key of the table
        (`k`, `s`) or of the COPY (`inside`) fails and adds nothing."""
        model = self.model
        start = max([BULK_START - 1, *model.uniq]) + 1
        added = {i: (i, f"bulk-{i}", 0) for i in range(start, start + count)}
        held = [row for row in model.uniq.values() if row[0] is not None and row[1]]
        last, constraint = None, "u_k"
        if clash == "inside" and count > 1:
            last = (start, "bulk-last")
        elif clash == "k" and held:
            last = (held[0][0], "bulk-last")
        elif clash == "s" and held and model.uniq_s:
            last, constraint = (start + count, held[0][1]), "u_s"
        fd, csv = tempfile.mkstemp(suffix=".csv", dir=self.files)
        with os.fdopen(fd, "w") as f:
            f.writelines(f"{i},{k},{csv_field(text)},{n}\n" for i, (k, text, n) in added.items())
            if last:
                f.write(f"{start + count},{last[0]},{csv_field(last[1])},0\n")
        if last:
            self.fails(f'COPY U FROM "{csv}"', None, VIOLATED.format(constraint))
            return
        self.ok(f'COPY U FROM "{csv}"')
        model.uniq.update(added)

    @enabled("unique")
    @rule(
        ops=st.lists(unique_op, min_size=1, max_size=8),
        end=st.sampled_from(["commit", "commit", "rollback", "crash"]),
    )
    def unique_transaction(self, ops, end):
        """Writes to U in a transaction, which sees its own keys: a key it deleted is free, one
        it inserted clashes. A violation rolls the transaction back."""
        pending = self.model.fork()
        self.ok("BEGIN TRANSACTION")
        for kind, id, k, s in ops:
            if kind == "insert" and id in pending.uniq and pending.unique_clash(id, k, s):
                continue
            query, params, error = self.unique_step(pending, kind, id, k, s)
            if error:
                self.fails(query, params, error)
                self.fails("COMMIT", None, "No active transaction")
                return
            self.ok(query, params)
            self.apply_unique(pending, kind, id, k, s)
        rows = self.rows("MATCH (u:U) RETURN u.id, u.k, u.s, u.n")
        expected = Counter((id, *row) for id, row in pending.uniq.items())
        assert Counter(rows) == expected, diff(Counter(rows), expected)
        if end == "commit":
            self.ok("COMMIT")
            self.model.uniq = pending.uniq
        elif end == "rollback":
            self.ok("ROLLBACK")
        else:
            self.crash_engine()

    @enabled("unique_writers", writes=False)
    @precondition(
        lambda self: (
            self.multi_writes
            and not self.txns
            and self.config["checkpoint_threshold"] == -1
            and len(self.model.uniq) < BULK_CAP
        )
    )
    @rule(
        k=st.integers(100, 140),
        first_commits=st.booleans(),
        early=st.booleans(),
    )
    def unique_writers(self, k, first_commits, early):
        """Two overlapping transactions insert rows with the same new k. When the first commits,
        the second must fail, at its insert or its COMMIT; when the first rolls back, the second
        commits. `early`: the second inserts before the first ends."""
        if any(row[0] == k for row in self.model.uniq.values()):
            return
        first, second = self.free_sessions()[:2]
        ids = range(max([BULK_START - 1, *self.model.uniq]) + 1, BULK_START * 10)[:2]
        violated = VIOLATED.format("u_k")

        def insert(conn: int, id: int) -> bool:
            try:
                self.ok(INSERT, dict(id=id, k=k, s=None), conn)
            except EngineError as e:
                self.trace[-1]["expected"] = True
                assert first_commits and conn == second and violated in str(e), e
                return False
            return True

        for conn in (first, second):
            self.ok("BEGIN TRANSACTION", conn=conn)
        insert(first, ids[0])
        inserted = insert(second, ids[1]) if early else None
        self.ok("COMMIT" if first_commits else "ROLLBACK", conn=first)
        if first_commits:
            self.model.uniq[ids[0]] = (k, None, 0)
        if inserted is None:
            inserted = insert(second, ids[1])
        if not inserted:
            self.fails("COMMIT", None, "No active transaction", second)
        elif first_commits:
            self.fails("COMMIT", None, violated, second)
        else:
            self.ok("COMMIT", conn=second)
            self.model.uniq[ids[1]] = (k, None, 0)
