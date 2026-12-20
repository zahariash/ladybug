#!/bin/bash
# Usage: wasm-flake-run.sh NAME IN_MEM FILTER PROCESSES REPEATS BUILD_DIR
# Runs PROCESSES copies of rel_tests.js at once, each repeating FILTER REPEATS times.
NAME=$1 INMEM=$2 FILTER=$3 PROCS=$4 REPEATS=$5 BUILD=$6
OUT=$PWD/flake/$NAME
mkdir -p $OUT
NODE=$(ls /home/runner/emsdk/node/*/bin/node | head -1)
cd build/$BUILD/test/storage
start=$(date +%s)
for i in $(seq 1 $PROCS); do
    (export IN_MEM_MODE=$INMEM RUNNER_TEMP=$OUT/tmp$i
     mkdir -p $RUNNER_TEMP
     timeout 2400 $NODE rel_tests.js "--gtest_filter=$FILTER" --gtest_repeat=$REPEATS \
         --gtest_break_on_failure > $OUT/p$i.log 2>&1
     echo "exit $?" >> $OUT/p$i.log) &
done
wait
echo "$NAME: $(( $(date +%s) - start )) s"
for i in $(seq 1 $PROCS); do
    echo "p$i: $(grep -c '^\[       OK \]' $OUT/p$i.log) ok, $(grep -c '^\[  FAILED  \]' $OUT/p$i.log) failed, $(tail -1 $OUT/p$i.log)"
done
grep -l "AddressSanitizer\|is not a function\|Aborted\|RuntimeError" $OUT/p*.log | while read f; do
    echo "== $f"
    grep -n -B3 -A80 "AddressSanitizer\|is not a function\|Aborted\|RuntimeError" $f | head -200
done
rm -rf $OUT/tmp*
