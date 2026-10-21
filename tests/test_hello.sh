#!/bin/sh
# Stage 0 test: the PREC switch must change the real type's size (8 bytes fp64, 4 bytes fp32).
prec=$1; exe=$2
case $prec in fp32) want=4;; *) want=8;; esac
out=$($exe) || { echo "FAIL hello: program exited non-zero"; exit 1; }
got=$(echo "$out" | sed -n 's/.*sizeof(real)=\([0-9]*\).*/\1/p')
if [ "$got" = "$want" ]; then echo "PASS hello ($prec): sizeof(real)=$got expected=$want"
else echo "FAIL hello ($prec): sizeof(real)=$got expected=$want"; exit 1; fi
