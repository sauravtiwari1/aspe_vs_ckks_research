# Lightweight vs lattice-based encryption for private linear layers

Research project comparing two ways of computing on hidden data for the **linear layers** of
a neural network (sums, inner products and `W·x + b`):

- **Basic ASPE** (asymmetric scalar-product-preserving encryption), the lightweight scheme
  from Wong et al.'s secure k-nearest-neighbour work. It needs only ordinary matrix
  arithmetic, but each result comes out in the clear.
- **CKKS**, homomorphic encryption for real numbers, here at 128-bit security through
  [TenSEAL](https://github.com/OpenMined/TenSEAL) / Microsoft SEAL. Inputs and results stay
  encrypted, at a much higher cost.

The question: how do the two compare on the same operations in speed, data size, accuracy
and what can be learned from the computation, and when is the cheap scheme good enough?

## What's in this repository

| Folder | Contents |
|---|---|
| [`proposal/`](proposal) | The research proposal in three drafts: **Draft 1** (28 Oct 2026, research context and problem statement), **Draft 2** (11 Nov 2026, adds the proposed solution), **Draft 3** (18 Nov 2026, adds the evaluation plan and timeline, with the whole document revised). |
| [`presentation/`](presentation) | Progress presentation: background on ASPE and CKKS, how the benchmark was built, results of the full comparison run, and next steps. |
| [`sample/`](sample) | A short, standalone sample: one encrypted linear layer computed with both schemes. |

## Headline results

From the full benchmark (laptop, one thread, median of 10 repetitions, vector length `d` from
16 to 4096; details in the presentation):

| | Basic ASPE | CKKS |
|---|---|---|
| Computation: sum and inner product | 3.5–41 µs | 6–30 ms |
| Computation: `W·x + b`, 128 outputs | 4 µs to 0.4 ms | 74 ms to ~50 s |
| All key material, `d` = 4096 | 537 MB | 35.5 MB |
| Largest error vs. plain NumPy | 7×10⁻¹⁴ to 7×10⁻⁸ | 5×10⁻⁷ to 1×10⁻⁵ |

ASPE computes about 400 to 600,000 times faster and is near exact, but its key and memory
costs grow quickly with the vector length, and it reveals every result. CKKS's costs are
mostly flat in the vector length, and nothing is revealed until decryption. Measuring
ASPE's leakage (known-plaintext attacks) is the next phase of the project.

## Sample code

[`sample/aspe_vs_ckks_demo.py`](sample/aspe_vs_ckks_demo.py) computes one linear layer
`y = W·x + b` both ways on the same random inputs, and prints the time of each step, the
size of the protected input, the error against NumPy, and what the party doing the
computation can see.

```bash
cd sample
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS / Linux: source .venv/bin/activate)
pip install -r requirements.txt
python aspe_vs_ckks_demo.py                 # d = 64 inputs, m = 16 outputs
python aspe_vs_ckks_demo.py --d 256 --m 32
```

Example output (one laptop run; times vary by machine and run):

```
One linear layer, d = 64 inputs, m = 16 outputs (one thread, single run; timings vary between runs)

                               Basic ASPE             CKKS
Key generation                   0.779 ms       509.470 ms
Prepare W (once)                 0.121 ms     (W stays plain)
Encrypt input x                  0.042 ms         6.572 ms
Compute W x + b                  0.003 ms       648.185 ms
Decrypt result               (not needed)         1.551 ms
Size of protected x              1,040 B        331,595 B
Largest error vs NumPy            3.5e-13          1.0e-06

What the computing party sees:
  ASPE: the result itself, in the clear, e.g. y[0] = -0.912585
  CKKS: a 235,125-byte ciphertext; only the key holder can read it
```

The sample also guards against a pitfall found during the project: TenSEAL's matrix–vector
product silently returns wrong numbers when the outputs do not fit the ciphertext slots, so
the script refuses those sizes.

## Full codebase: available on request

The complete benchmark is kept private while the research is ongoing. It includes:

- ASPE and CKKS implementations behind one shared interface;
- a harness that feeds both schemes identical seeded inputs and times every step separately;
- a 10-point validator for benchmark runs, and a spot-check that reruns and compares results;
- 203 automated tests;
- the validated result files from the full comparison run.

It is available on request: please get in touch using the contact details on my resume.

## Team

Saurav Tiwari, Subodh Bhattarai, Swayam Chaulagain, Prajwal Selwal (Group 46).

## Key references

- W. K. Wong, D. W. Cheung, B. Kao, N. Mamoulis. *Secure kNN Computation on Encrypted Databases.* ACM SIGMOD 2009. [doi:10.1145/1559845.1559862](https://doi.org/10.1145/1559845.1559862)
- J. H. Cheon, A. Kim, M. Kim, Y. Song. *Homomorphic Encryption for Arithmetic of Approximate Numbers.* ASIACRYPT 2017. [ePrint 2016/421](https://eprint.iacr.org/2016/421)
- W. Lin, K. Wang, Z. Zhang, H. Chen. *Revisiting Security Risks of Asymmetric Scalar Product Preserving Encryption and Its Variants.* IEEE ICDCS 2017. [doi:10.1109/ICDCS.2017.20](https://doi.org/10.1109/ICDCS.2017.20)
- TenSEAL: [github.com/OpenMined/TenSEAL](https://github.com/OpenMined/TenSEAL) · Microsoft SEAL: [github.com/microsoft/SEAL](https://github.com/microsoft/SEAL)

All rights reserved. The proposal and presentation are the work of the team above.
