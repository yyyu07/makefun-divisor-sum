#!/usr/bin/env python3
"""Sum-of-divisors for up to 128 integers below 2^62.

Algorithm: trial division by primes <= 1000, deterministic Miller-Rabin
for < 2^64, perfect-square shortcut, then for each remaining composite:
a short Brent/Pollard-rho run with batched gcd (cheap when a factor is
small), Pollard p-1 stage 1+2 (B1=2000, B2=100000; the stage-1 power is
a single built-in pow() in C and stage 2 walks prime gaps), and finally
rho resumed from where it stopped.  Sigma is computed from the prime
factorization; results are cached per value, and large batches of hard
composites are spread over the available cores.
"""

import os
import sys
from math import gcd, isqrt


def _sieve(limit=1000):
    flags = bytearray(b"\x01") * (limit + 1)
    flags[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if flags[i]:
            flags[i * i :: i] = b"\x00" * len(flags[i * i :: i])
    return [i for i in range(2, limit + 1) if flags[i]]


_SMALL_PRIMES = _sieve()
# Deterministic Miller-Rabin bases for n < 2^64.
_MR_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    s = 0
    while d & 1 == 0:
        d >>= 1
        s += 1
    for a in _MR_BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard_brent(n, r_limit=None, state=None):
    """Brent's Pollard rho with batched gcd.

    Returns (factor, None), or (None, state) if the phase length would
    exceed r_limit; pass that state back in to resume where it stopped.
    """
    if state is None:
        if n % 2 == 0:
            return 2, None
        if n % 3 == 0:
            return 3, None
        c, y, r, q = 3, 2, 1, 1
    else:
        c, y, r, q = state
    while True:
        if r_limit is not None and r > r_limit:
            return None, (c, y, r, q)
        if r > 1 << 24:  # pathological polynomial; try the next one
            c, y, r, q = c + 1, 2, 1, 1
            continue
        x = y
        g = 1
        for _ in range(r):
            y = (y * y + c) % n
        k = 0
        while k < r:
            ys = y
            m = r - k
            if m > 128:
                m = 128
            mm = m
            while mm >= 2:
                y = (y * y + c) % n
                q *= x - y
                y = (y * y + c) % n
                q = q * (x - y) % n
                mm -= 2
            if mm:
                y = (y * y + c) % n
                q = q * (x - y) % n
            g = gcd(q, n)
            if g > 1:
                break
            k += m
        if g == n:
            # The collision is inside the last batch; replay it singly.
            while True:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
                if g > 1:
                    break
        if 1 < g < n:
            return g, None
        if g == n:
            c, y, r, q = c + 1, 2, 1, 1
            continue
        r <<= 1


_PM1 = None  # lazy (primes, gaps, lcm exponent, stage-2 start index)


def _pm1_tables():
    global _PM1
    if _PM1 is None:
        b1, b2 = 2000, 100000
        sieve = bytearray(b"\x01") * (b2 + 1)
        sieve[0:2] = b"\x00\x00"
        for i in range(2, isqrt(b2) + 1):
            if sieve[i]:
                sieve[i * i :: i] = b"\x00" * len(sieve[i * i :: i])
        primes = [i for i in range(2, b2 + 1) if sieve[i]]
        gaps = [primes[i + 1] - primes[i] for i in range(len(primes) - 1)]
        exponent = 1
        start = 0
        for i, p in enumerate(primes):
            if p > b1:
                start = i
                break
            pe = p
            while pe * p <= b1:
                pe *= p
            exponent *= pe
        _PM1 = (primes, gaps, exponent, start)
    return _PM1


def _p_minus_1_factor(n):
    """Pollard p-1, stage 1 (B1=2000) + stage 2 (primes to 100000).

    Returns a nontrivial factor or None.  Stage 2 keeps cur = a**q for
    successive primes q by multiplying by precomputed a**gap, and tests
    gcd of the product of (cur - 1) over batches of primes.
    """
    primes, gaps, exponent, start = _pm1_tables()
    a = pow(2, exponent, n)
    g = gcd(a - 1, n)
    if 1 < g < n:
        return g
    if g == n:
        return None
    max_gap = max(gaps[start:])
    gap_pows = [1] * (max_gap + 1)
    for d in range(2, max_gap + 1, 2):
        gap_pows[d] = pow(a, d, n)
    cur = pow(a, primes[start], n)
    prod = (cur - 1) % n
    batch_cur, batch_i = cur, start
    last = len(primes) - 2
    for i in range(start, last + 1):
        cur = cur * gap_pows[gaps[i]] % n
        prod = prod * (cur - 1) % n
        if i - batch_i >= 1023 or i == last:
            if gcd(prod, n) > 1:
                c2 = batch_cur
                gg = gcd(c2 - 1, n)
                if 1 < gg < n:
                    return gg
                for j in range(batch_i, i + 1):
                    c2 = c2 * gap_pows[gaps[j]] % n
                    gg = gcd(c2 - 1, n)
                    if 1 < gg < n:
                        return gg
                # Both factors hit at the same prime; keep searching.
            prod = 1
            batch_cur, batch_i = cur, i + 1
    return None


def _find_factor(n):
    """A nontrivial factor of composite n, cheapest method first."""
    d, state = _pollard_brent(n, r_limit=1024)
    if d is not None:
        return d
    if n > 10**15:
        d = _p_minus_1_factor(n)
        if d is not None:
            return d
    d, _ = _pollard_brent(n, state=state)
    return d


def _factor_into(n, out):
    """Add the prime factorization of n into dict out {prime: exponent}."""
    stack = [n]
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        if is_prime(m):
            out[m] = out.get(m, 0) + 1
            continue
        root = isqrt(m)
        if root * root == m:
            sub = {}
            _factor_into(root, sub)
            for p, e in sub.items():
                out[p] = out.get(p, 0) + 2 * e
            continue
        d = _find_factor(m)
        stack.append(d)
        stack.append(m // d)


def sigma(n):
    """Sum of all positive divisors of n."""
    if n <= 1:
        return n
    factors = {}
    m = n
    for p in _SMALL_PRIMES:
        if p * p > m:
            break
        if m % p == 0:
            e = 0
            while m % p == 0:
                m //= p
                e += 1
            factors[p] = e
            if m == 1:
                break
    if m > 1:
        if not factors and is_prime(m):
            return m + 1
        _factor_into(m, factors)
    result = 1
    for p, e in factors.items():
        result *= (pow(p, e + 1) - 1) // (p - 1)
    return result


def _parse(data):
    nums = list(map(int, data.split()))
    if not nums:
        return []
    count = nums[0]
    rest = nums[1:]
    if len(rest) >= count:
        return rest[:count]
    # Tolerate a bare list of values (local testing convenience).
    return rest if rest else nums


def _sigma_worker(v):
    return v, sigma(v)


def solve(values):
    cache = {}
    unique = []
    seen = set()
    for v in values:
        if v not in seen:
            seen.add(v)
            unique.append(v)
    # Large composites are the only expensive cases (Pollard rho).  When
    # there are many of them, spread them over the available cores;
    # primes and small values are cheap enough to keep serial, which
    # also avoids pool startup cost on easy batches.
    hard = [v for v in unique if v > 10**12 and not is_prime(v)]
    if len(hard) >= 24:
        try:
            workers = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            workers = os.cpu_count() or 1
        try:
            # Respect a cgroup CPU quota so workers do not thrash.
            with open("/sys/fs/cgroup/cpu.max") as fh:
                quota, period = fh.read().split()
            if quota != "max":
                workers = min(workers, -(-int(quota) // int(period)))
        except (OSError, ValueError):
            pass
        workers = min(workers, len(hard), 8)
        if workers > 1:
            _pm1_tables()  # build once here; forked workers inherit it
            try:
                import multiprocessing

                ctx = multiprocessing.get_context("fork")
                with ctx.Pool(workers) as pool:
                    for v, r in pool.imap_unordered(
                        _sigma_worker, hard, chunksize=1
                    ):
                        cache[v] = r
            except Exception:
                pass  # fall through to serial for anything not done
    for v in unique:
        if v not in cache:
            cache[v] = sigma(v)
    return [cache[v] for v in values]


def main():
    in_dir, out_dir = "/input", "/output"
    files = []
    if os.path.isdir(in_dir):
        files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if files:
        os.makedirs(out_dir, exist_ok=True)
        for name in files:
            with open(os.path.join(in_dir, name), "rb") as fh:
                values = _parse(fh.read())
            text = "".join("%d\n" % r for r in solve(values))
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
                fh.write(text)
    else:
        values = _parse(sys.stdin.buffer.read())
        sys.stdout.write("".join("%d\n" % r for r in solve(values)))


if __name__ == "__main__":
    main()
