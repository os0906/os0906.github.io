---
layout: post
title: "Fitting CKKS bootstrapping into one TPU v6e chip with CROSS"
author: Wooseong Jung
tags: TPU JAX CKKS
---

I am Wooseong Jung, a master's student in the CAMe Lab at Inha University. I study computer architecture and the acceleration
of homomorphic encryption.

CKKS is a homomorphic encryption scheme for approximate arithmetic: a server can add and multiply encrypted vectors
without seeing them. Every multiplication uses up part of the ciphertext modulus, and *bootstrapping* is the operation
that restores it.

This post is about running the bootstrapping of CROSS, a CKKS library for TPUs, at full size (ring degree N = 2^16, 32,768
slots) on a single Google Cloud TPU v6e chip. Two things needed work: fitting the keys and tables into 32 GB of HBM, and getting a device time that can be
trusted.

## What CROSS is

[CROSS](https://github.com/EfficientPPML/CROSS) is an open-source project that runs homomorphic encryption on AI
accelerators, with Google TPUs as the main target. It was published at HPCA 2026
([paper](https://arxiv.org/abs/2501.07047)), is written in Python with JAX, and is checked against the CPU library OpenFHE.

The difficulty it addresses is a mismatch. CKKS works on polynomials with tens of thousands of coefficients, stored as 32-bit
residues modulo many primes. A TPU gets most of its throughput from matrix multiplications on 8-bit integers. CROSS closes
the gap with two transformations:

- **Basis Aligned Transformation (BAT)** splits the 32-bit residues into bytes, so that a modular matrix multiplication
  becomes an 8-bit matrix multiplication for the matrix unit.
- **Memory Aligned Transformation (MAT)** folds the transposes and bit-reversal shuffles of the NTT into the precomputed
  twiddle matrices, so that they are not done at runtime.

On top of these it provides the CKKS operations: addition, multiplication, rotation, rescaling and bootstrapping. This post
keeps the CROSS algorithm and changes only how it is set up and launched.

## Setup

| Item | Value |
| --- | --- |
| Accelerator | one TPU v6e chip (`v6e-1`), 32 GB HBM |
| Software | Python 3.13, `jax[tpu]==0.12.0.1`, CROSS commit `e652a56` |
| Ring | N = 2^16, 32,768 slots, 256&nbsp;×&nbsp;256 polynomial layout |
| Modulus | 44 limbs for Q, 15 for P, each prime below 2^31 |
| Key switching | 3 digits |

The CROSS checkout is not modified. Everything below is attached to its `Bootstrap` object at runtime.

## Part 1: fitting into HBM

### One copy of each rotation key

Bootstrapping needs 54 different rotation keys. A key has two polynomials for each of the three digits, over all 59 limbs
of Q and P:

```
2 × 3 × 65,536 × 59 × 4 bytes = 93 MB
```

All 54 keys take 5.0 GB, which is fine. The problem is that the default path keeps a separate formatted copy for every level
that uses the key, and those copies do not fit.

A key for a lower level is a subset of the limbs of the top-level key. So it is enough to keep the top-level key on the
device and slice it inside the jitted kernel:

```python
@jax.jit
def key_product(digits, key_q, key_p):   # key_q: limbs of Q at the top level
    kq = key_q[..., :num_q_at_level]     # static slice, fixed per compiled kernel
    ...
```

The Q and P parts are separate arrays. In one combined array, the limbs of a lower level are not contiguous (the first few
of Q, then all of P), and the kernel would have to concatenate them along the last axis on every call.

### Twiddle tables per kernel

With BAT, the twiddle factors of the NTT become byte matrices, and these are large. Building them again for every level is slow, and keeping all of them on the device wastes HBM.

I build the tables once for all primes, in NumPy on the host. Each compiled kernel then embeds only what it uses: its own
primes, and either the forward or the inverse direction.

### ModRaise on the device

ModRaise extends the ciphertext from the few remaining limbs to the full modulus. It ran in a Python loop on the host. It is
now a jitted function with the same integer arithmetic, so the ciphertext stays on the device from start to end.

### Fewer, larger modules

The linear transforms multiply rotated ciphertexts by plaintexts and add them up in groups. Each product was its own XLA
module. Compiling a whole group as one module lets XLA fuse the loop:

| | One module per product | One module per group |
| --- | ---: | ---: |
| XLA modules per bootstrap | 2,543 | 1,079 |
| Device time (relative) | 1.00 | 0.92 |

Passing the group as a tuple of arrays, not as one stacked array, avoids an extra copy in HBM.

After these changes the run fits, but only just: the peak is 33.1 GB of the 33.5 GB that the runtime reports.

## Part 2: measuring device time

Wall-clock time mixes host dispatch, transfers and compute. To see what the chip does, I read the profiler trace. Three
habits made it reliable.

**Sum the module durations.** `jax.profiler.trace` writes a `.trace.json.gz` file. The track `XLA Modules` of
`/device:TPU:0` has one event per launched module:

```python
import glob, gzip, json

path = sorted(glob.glob(f"{logdir}/**/*.trace.json.gz", recursive=True))[-1]
events = json.load(gzip.open(path))["traceEvents"]

pid = next(e["pid"] for e in events
           if e.get("name") == "process_name" and "/device:TPU:0" in e["args"]["name"])
tid = next(e["tid"] for e in events
           if e.get("name") == "thread_name" and e["pid"] == pid and e["args"]["name"] == "XLA Modules")
total_ms = sum(e["dur"] for e in events
               if e.get("ph") == "X" and e["pid"] == pid and e["tid"] == tid) / 1e3
```

**Name the kernels.** The module name in the trace comes from the Python function name. Setting it before `jax.jit` makes
every event say which stage and level it belongs to:

```python
def make_rescale(level):
    def fn(ct):
        ...
    fn.__name__ = f"boot_rescale_L{level}"
    return jax.jit(fn)
```

**Cross-check the total.** I measured each bootstrapping stage in its own trace and compared the sum with the trace of the
full run. They agree within 0.04%. Five warm iterations differ by less than 0.1%, so the median of five is enough.

For a breakdown inside a module, `jax.named_scope` around the NTT, basis conversion and so on shows up in the `XLA Ops`
track.

## Checking that nothing changed

- On the CPU at N = 256, the bootstrapped ciphertext is bit-identical to the one from unmodified CROSS.
- On the TPU, the wrapped multiplication and rescale kernels take the same device time as in CROSS's own performance tests,
  within 2%.
- At full size, every run decrypts all 32,768 slots. The mean precision is 14.9 bits and the worst slot has 11.4 bits, for
  random real inputs in [−1, 1].

## Notes

- HBM is nearly full in this setup. An application also needs memory for its own keys and data.
- These numbers are for one chip and one ciphertext at a time.
- The runtime patches depend on this CROSS commit.

## Acknowledgments

Thanks to the CROSS authors for releasing their library. Google Cloud credits for the TPU runs were provided through the TPU
Builders Program.
