#!/bin/bash
# Runs hung tests directly under node, then asks node for a diagnostic report (main + worker stacks).
OUT=$PWD/dumps; mkdir -p $OUT
B=$PWD/build/wasm/test
NODE=$(ls /home/runner/emsdk/node/*/bin/node | head -1)
run() { # name dir binary filter
    mkdir -p $OUT/$1
    (cd $B/$2 && exec $NODE --report-on-signal --report-signal=SIGUSR2 --report-directory=$OUT/$1 \
        $3 "--gtest_filter=$4" > $OUT/$1.out 2>&1) &
    echo "$1 $!" >> $OUT/pids
}
run copyrollback transaction transaction_test.js 'NodeAndRel/ConcurrentCopyRollbackTest.PreservesOtherCopy/0'
run relscan transaction transaction_test.js 'CheckpointRunningRelScanTest.InMemoryRelScanStraddlesCheckpoint'
run reldupdates transaction transaction_test.js 'EmptyDBTransactionTest.ConcurrentRelationshipUpdates'
run busygate transaction transaction_test.js 'PostCommitCheckpointFailureTest.AutoCheckpointSkipsBusyWriteGate'
run drain transaction transaction_test.js 'ReviewFixesTest.CheckpointDrainWaitsForInFlightWrite'
run hashindex api api_test.js 'ApiTest.InMemoryHashIndexConcurrentInsertThenLookup'
run sparse runner e2e_test.js 'recursive_join~sparse_frontier_density.SparseFrontierDensity'
run callconfig runner e2e_test.js 'function~call~call.CallSetGetConfig'
sleep 180
while read name pid; do
    if kill -0 $pid 2>/dev/null; then echo "$name still running after 180 s"; kill -USR2 $pid; else echo "$name exited"; fi
done < $OUT/pids
sleep 30
while read name pid; do kill -0 $pid 2>/dev/null && kill -USR2 $pid; done < $OUT/pids
sleep 30
while read name pid; do kill -9 $pid 2>/dev/null; done < $OUT/pids
ls -la $OUT/*/ | head -40
