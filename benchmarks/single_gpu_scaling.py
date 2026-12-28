#!/usr/bin/env python
"""single_gpu_scaling — per-gate time + effective HBM bandwidth vs qubit count.

The capacity/bandwidth harness. Backend-agnostic: it drives the
public planck API, so the SAME script runs on the local NVIDIA dev box and,
unchanged, on an MI300X (just rebuild with PLANCK_GPU_PLATFORM=amd).

Statevector simulation is bandwidth-bound: a 1q gate streams the whole 2^n
amplitude array once (read every amplitude, write every amplitude). So effective
bandwidth = 2 * 2^n * 16 B / time_per_gate, to compare against the device's HBM peak.

Usage:
    python benchmarks/single_gpu_scaling.py --min 10 --max 26 --reps 50
    # MI300X: --max 33 (2^33*16 = 137 GB fits in 192 GB)
Results print as a table and are written to benchmarks/out/single_gpu_scaling.json.
"""
import argparse
import json
import os
import time

import numpy as np

import planck
from planck import gates

BYTES_PER_AMP = 16  # complex128


def time_gate(n, reps, kind="ry", dtype="complex128"):
    """Median per-gate wall-clock (seconds) for `reps` applications on n qubits."""
    sv = planck.StateVector(n, dtype=dtype)
    target = n // 2
    u = gates.RY(0.37) if kind == "ry" else gates.CX()
    # warmup (allocates, primes the device)
    if kind == "cx":
        sv.apply_2q(u, target, (target + 1) % n)
    else:
        sv.apply_1q(u, target)
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        if kind == "cx":
            sv.apply_2q(u, target, (target + 1) % n)   # includes per-call matrix upload
        else:
            sv.apply_1q(u, target)                      # clean: no per-call alloc
        samples.append(time.perf_counter() - t0)
    return float(np.median(samples))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", type=int, default=10)
    ap.add_argument("--max", type=int, default=24)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--mem-gb", type=float, default=3.0,
                    help="skip n whose statevector exceeds this (dev-box guard)")
    ap.add_argument("--dtype", choices=["complex128", "complex64"], default="complex128",
                    help="complex64 -> 8 B/amp (34 qubits in 192 GB, ~2x bandwidth)")
    args = ap.parse_args()
    bytes_per_amp = 8 if args.dtype == "complex64" else 16

    rows = []
    for n in range(args.min, args.max + 1):
        sv_gb = (2 ** n) * bytes_per_amp / 1e9
        if sv_gb > args.mem_gb:
            print(f"n={n}: statevector {sv_gb:.1f} GB > --mem-gb {args.mem_gb}, skipping")
            continue
        t1 = time_gate(n, args.reps, "ry", dtype=args.dtype)
        traffic = 2 * (2 ** n) * bytes_per_amp        # read + write the array once
        gbps = traffic / t1 / 1e9
        rows.append({"n": n, "sv_gb": round(sv_gb, 4),
                     "ry_us": round(t1 * 1e6, 3), "ry_gbps": round(gbps, 1)})
        print(f"n={n:2d}  sv={sv_gb:8.4f} GB  1q={t1*1e6:9.2f} us  "
              f"BW={gbps:7.1f} GB/s")

    os.makedirs("benchmarks/out", exist_ok=True)
    out = "benchmarks/out/single_gpu_scaling.json"
    with open(out, "w") as f:
        json.dump({"bytes_per_amp": BYTES_PER_AMP, "reps": args.reps, "rows": rows}, f,
                  indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
