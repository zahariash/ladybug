"""Known product bugs the simulator would hit at once, and the rules that hit them.

These rules are off by default so that a run reaches new bugs; --sim-known turns them on. When a
bug is fixed, delete its entry and the rule runs again.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Known:
    rule: str  # a rule name, or a rule variant such as crash_copy or race_checkpoint
    reason: str


KNOWN_BUGS = [
    Known(
        "txn_missing_group",
        "in a write transaction, a two-hop match misses the uncommitted edges of a node batched "
        "with a node past the rel table's last node group, until COMMIT (not filed)",
    ),
    Known(
        "hop_mixed",
        "a two-hop over a multi-label relationship with a primary-key filter returns no rows, "
        "when the same filter written as IN finds them (not filed)",
    ),
    Known("pk_index", "#1317: DROP INDEX on the primary-key index ignores the transaction"),
    Known(
        "rename_table",
        "#1207: renaming a table leaves its SERIAL sequence under the old name, so the name can't "
        "be reused",
    ),
    Known("dotproduct", "#1210: dotproduct vector indexes return the least similar vectors first"),
    Known(
        "vector_recall",
        "#1023: inserts after CREATE_VECTOR_INDEX pick neighbours by cosine whatever the metric",
    ),
    Known(
        "snapshot_prepared",
        "#1220: a prepared statement run inside an older snapshot is not rebound after DDL",
    ),
    Known(
        "txn_column_gap",
        "#1221: after a column is dropped and another added (or a middle one dropped in the "
        "transaction), a transaction's new rows are misplaced until a checkpoint: wrong values "
        "after COMMIT, or a segfault reading them",
    ),
    Known(
        "pool_commit",
        "after the buffer pool has been filled with results and released, rel scans fail with "
        "'buffer pool is full' until restart (not filed)",
    ),
    Known(
        "rollback_add",
        "#1221: a rolled-back ALTER TABLE ADD leaves its column data behind; the next ADD reads it "
        "until a checkpoint",
    ),
    Known(
        "txn_prepared_ddl",
        "#1220: a statement prepared with parameters in a transaction is not rebound after ALTER "
        "TABLE ADD in the same transaction: the new column gets 0, not its default; after DROP and "
        "CREATE TABLE of the same name, an insert into the new table hits the old table's keys "
        "(this case not filed)",
    ),
    Known(
        "rollback_prepared",
        "#1220 (comment): a variable-length query the driver prepared inside a transaction that "
        "added columns and rolled back segfaults or fails with unordered_map::at afterwards",
    ),
    Known(
        "rollback_macro",
        "a DROP MACRO committed after a transaction that created a macro rolled back, with no "
        "checkpoint between, makes the WAL unreplayable: reopen after a crash fails 'Cannot find "
        "macro catalog entry'; after overlapping creates commit out of order, recovery drops "
        "another macro (not filed)",
    ),
    Known(
        "snapshot_rel_scan",
        "a later query of a read-only transaction sees relationships committed after it began, "
        "when a checkpoint runs during the transaction (not filed)",
    ),
    Known(
        "concurrent_insert",
        "the second of two overlapping inserts of one new primary key is not refused: both "
        "commit when it inserts after the first committed, and the database then refuses to open "
        "(not filed)",
    ),
    Known(
        "serial_rollback",
        "a rolled-back insert rewinds the table's SERIAL over ids an overlapping transaction took: "
        "later inserts repeat those ids, and that transaction's COMMIT fails on the primary-key "
        "index with its row visible; a crash with such an insert open does the same to the next "
        "insert (not filed)",
    ),
    Known(
        "copy_timeout",
        "a node COPY that gives up waiting for an open write transaction rolls back but keeps its "
        "rows' offsets, which WAL replay does not: after a crash, relationships created since "
        "point at other offsets and lose their nodes (not filed)",
    ),
    Known(
        "table_recreate",
        "a query of an open snapshot on a table that was dropped and created again under the same "
        "name fails 'Cannot find table catalog entry' and ends the transaction (not filed)",
    ),
    Known(
        "reinsert_beside_commit",
        "a transaction that inserts a key, deletes it and inserts it again, with another "
        "connection committing beside it, leaves a database whose reopen after a crash fails "
        "with a duplicated primary key (not filed)",
    ),
    Known(
        "delete_own_insert",
        "a transaction that inserts a key and deletes it, with another connection committing an "
        "insert beside it: after a crash the deleted row is back and the other connection's "
        "committed row is lost (not filed)",
    ),
    Known(
        "hidden_key_lookup",
        "in a transaction with new rows, a key inserted since its snapshot resolves to its own "
        "new row: a read returns that row, and a SET, DELETE or new edge changes it; also a key "
        "it sees that was checkpointed and then replaced (not filed)",
    ),
    Known(
        "snapshot_dropped_table",
        "a read-only snapshot that still sees a dropped table fails on it after a CHECKPOINT "
        "(not filed)",
    ),
    Known(
        "concurrent_detach",
        "an edge added to a node another overlapping transaction deletes stays as a dangling "
        "edge: both commit, and the relationship count disagrees with the join (not filed)",
    ),
]


def known_rules() -> set[str]:
    return {known.rule for known in KNOWN_BUGS}
