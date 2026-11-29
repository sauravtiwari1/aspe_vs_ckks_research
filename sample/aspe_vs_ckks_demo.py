"""One encrypted linear layer, y = W x + b, computed two ways.

  * Basic ASPE (Wong et al., SIGMOD 2009): vectors are split into two random
    shares and scrambled with two secret matrices. The scrambling cancels in a
    dot product, so ordinary matrix arithmetic gives the true result, which
    comes out in the clear.
  * CKKS (Cheon et al., ASIACRYPT 2017) through TenSEAL: the input is encrypted,
    the weights stay plain, and the result stays encrypted until decryption.

Both run on the same random inputs. The script prints the time of each step,
the size of the protected input, the error against plain NumPy, and what the
party doing the computation can see.

This is a short, standalone illustration. The full benchmark (all three
operations, many sizes, repeated and validated runs) is available on request.

Run:
    pip install -r requirements.txt
    python aspe_vs_ckks_demo.py            # d = 64 inputs, m = 16 outputs
    python aspe_vs_ckks_demo.py --d 256 --m 32
"""
from __future__ import annotations

import argparse
import os
import time

# One CPU thread for both schemes, so neither gets extra cores. These must be set
# before NumPy is imported. (Many threads also slow down small matrix inversions.)
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import tenseal as ts  # noqa: E402


# --------------------------------------------------------------------- ASPE

class ASPE:
    """Two-matrix ASPE for inner products, with the bias in one extra slot."""

    def __init__(self, d: int, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        n = d + 1                                       # d inputs + 1 slot for the bias
        self.split = self.rng.integers(0, 2, n).astype(bool)   # secret split pattern
        eye = np.eye(n)
        while True:                                     # two random invertible matrices
            self.M1 = self.rng.standard_normal((n, n))
            self.M2 = self.rng.standard_normal((n, n))
            self.M1_inv = np.linalg.inv(self.M1)
            self.M2_inv = np.linalg.inv(self.M2)
            if (np.max(np.abs(self.M1 @ self.M1_inv - eye)) < 1e-6
                    and np.max(np.abs(self.M2 @ self.M2_inv - eye)) < 1e-6):
                break                                   # inverses are accurate

    def encode_weights(self, W: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Each row [w_i, b_i] -> [p' M1, p'' M2]. Where split is 1, the row is
        divided into two random shares; elsewhere both shares are the row."""
        P = np.hstack([W, b[:, None]])
        R = self.rng.standard_normal(P.shape)
        P1 = np.where(self.split, R, P)
        P2 = np.where(self.split, P - R, P)
        return np.hstack([P1 @ self.M1, P2 @ self.M2])

    def encode_input(self, x: np.ndarray) -> np.ndarray:
        """[x, 1] -> [M1^-1 q', M2^-1 q'']. The input is split where the
        weights are not, so the shares always recombine to the true product."""
        q = np.append(x, 1.0)
        R = self.rng.standard_normal(q.shape)
        q1 = np.where(self.split, q, R)
        q2 = np.where(self.split, q, q - R)
        return np.concatenate([self.M1_inv @ q1, self.M2_inv @ q2])


def aspe_compute(W_hat: np.ndarray, x_hat: np.ndarray) -> np.ndarray:
    """What the computing party does: plain dot products. M and M^-1 cancel,
    so this already equals W x + b."""
    return W_hat @ x_hat


# --------------------------------------------------------------------- CKKS

def ckks_keys() -> ts.Context:
    """N = 8192 (4096 slots), 200-bit modulus, scale 2^40: within the HE
    standard's 128-bit bound and enough for one multiplication."""
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192,
                     coeff_mod_bit_sizes=[60, 40, 40, 60], n_threads=1)
    ctx.global_scale = 2 ** 40
    ctx.generate_galois_keys()                          # needed for rotations
    return ctx


def ckks_compute(enc_x: ts.CKKSVector, W: np.ndarray, b: np.ndarray) -> ts.CKKSVector:
    """Plain W times encrypted x (TenSEAL computes x^T A, so A = W^T), then
    add plain b. The result is still a ciphertext."""
    return enc_x.mm(W.T.tolist()) + b.tolist()


# --------------------------------------------------------------------- demo

def timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, (time.perf_counter() - t0) * 1000.0     # milliseconds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--d", type=int, default=64, help="input length (at most 4096)")
    ap.add_argument("--m", type=int, default=16, help="number of outputs")
    ap.add_argument("--seed", type=int, default=46)
    args = ap.parse_args()
    if not 1 <= args.d <= 4096 or args.m < 1:
        ap.error("need 1 <= d <= 4096 and m >= 1")
    # TenSEAL's matrix-vector product returns wrong numbers, with no error, when
    # the outputs do not fit the 4096 slots. Measured safe limit: m <= 4096 when
    # d divides 4096, otherwise m <= 4096 - d + 1.
    max_m = 4096 if 4096 % args.d == 0 else 4096 - args.d + 1
    if args.m > max_m:
        ap.error(f"m = {args.m} is past TenSEAL's safe limit of {max_m} outputs for d = {args.d}")

    # Warm-up: the first linear-algebra call starts NumPy's maths library, which
    # would otherwise be counted in ASPE's key-generation time.
    warm = np.random.default_rng(0).standard_normal((args.d + 1, args.d + 1))
    np.linalg.inv(warm) @ warm

    rng = np.random.default_rng(args.seed)
    W = rng.uniform(-1, 1, (args.m, args.d))
    b = rng.uniform(-1, 1, args.m)
    x = rng.uniform(-1, 1, args.d)
    y_true = W @ x + b

    # ASPE: the key holder makes keys, encodes W once and x per input.
    aspe, t_key_a = timed(ASPE, args.d, args.seed)
    W_hat, t_prep_a = timed(aspe.encode_weights, W, b)
    x_hat, t_enc_a = timed(aspe.encode_input, x)
    y_aspe, t_comp_a = timed(aspe_compute, W_hat, x_hat)

    # CKKS: the key holder makes keys and encrypts x; W stays plain.
    ctx, t_key_c = timed(ckks_keys)
    enc_x, t_enc_c = timed(ts.ckks_vector, ctx, x.tolist())
    enc_y, t_comp_c = timed(ckks_compute, enc_x, W, b)
    y_ckks, t_dec_c = timed(lambda v: np.array(v.decrypt()), enc_y)

    print(f"\nOne linear layer, d = {args.d} inputs, m = {args.m} outputs "
          f"(one thread, single run; timings vary between runs)\n")
    rows = [
        ("Key generation", f"{t_key_a:10.3f} ms", f"{t_key_c:10.3f} ms"),
        ("Prepare W (once)", f"{t_prep_a:10.3f} ms", "     (W stays plain)"),
        ("Encrypt input x", f"{t_enc_a:10.3f} ms", f"{t_enc_c:10.3f} ms"),
        ("Compute W x + b", f"{t_comp_a:10.3f} ms", f"{t_comp_c:10.3f} ms"),
        ("Decrypt result", "     (not needed)", f"{t_dec_c:10.3f} ms"),
        ("Size of protected x", f"{x_hat.nbytes:10,d} B ", f"{len(enc_x.serialize()):10,d} B "),
        ("Largest error vs NumPy", f"{np.max(np.abs(y_aspe - y_true)):13.1e}",
         f"{np.max(np.abs(y_ckks - y_true)):13.1e}"),
    ]
    print(f"{'':24s}{'Basic ASPE':>17s}{'CKKS':>17s}")
    for name, a, c in rows:
        print(f"{name:24s}{a:>17s}{c:>17s}")

    print("\nWhat the computing party sees:")
    print(f"  ASPE: the result itself, in the clear, e.g. y[0] = {y_aspe[0]:.6f}")
    print(f"  CKKS: a {len(enc_y.serialize()):,}-byte ciphertext; only the key holder can read it")


if __name__ == "__main__":
    main()
