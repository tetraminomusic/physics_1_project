"""Own band LDL, shifted QR, inverse iteration, radix-2 FFT and FIR.

NumPy provides array operations, not numerical solvers. Numba compiles loops;
set NUMBA_DISABLE_JIT=1 to run precisely the same code as Python.
"""
from functools import lru_cache
import numpy as np
from numba import njit


@njit(cache=True)
def band_mv(d, e, f, x):
    y = d*x
    for i in range(len(e)):
        y[i] += e[i]*x[i+1]
        y[i+1] += e[i]*x[i]
    for i in range(len(f)):
        y[i] += f[i]*x[i+2]
        y[i+2] += f[i]*x[i]
    return y


@njit(cache=True)
def band_factor(d, e, f):
    """LDL^T of symmetric pentadiagonal matrix, O(N), no pivoting.

    SPD in Newmark/Newton. For inverse iteration shifts, require nonzero pivots.
    """
    n = len(d)
    piv, l1, l2 = d.copy(), np.zeros(n), np.zeros(n)
    for i in range(n):
        if i >= 2:
            l2[i] = f[i-2]/piv[i-2]
        if i >= 1:
            cross = l2[i]*piv[i-2]*l1[i-1] if i >= 2 else 0.0
            l1[i] = (e[i-1]-cross)/piv[i-1]
            piv[i] -= l1[i]*l1[i]*piv[i-1]
        if i >= 2:
            piv[i] -= l2[i]*l2[i]*piv[i-2]
        if abs(piv[i]) < 1e-28:
            raise ValueError("Нулевой ведущий элемент ленточного LDL")
    return piv, l1, l2


@njit(cache=True)
def band_solve(factor, b):
    piv, l1, l2 = factor
    n = len(b)
    y = b.copy()
    for i in range(n):
        if i >= 1:
            y[i] -= l1[i]*y[i-1]
        if i >= 2:
            y[i] -= l2[i]*y[i-2]
    y /= piv
    for i in range(n-1, -1, -1):
        if i+1 < n:
            y[i] -= l1[i+1]*y[i+1]
        if i+2 < n:
            y[i] -= l2[i+2]*y[i+2]
    return y


def dense_bands(d, e, f):
    return np.diag(d)+np.diag(e, 1)+np.diag(e, -1)+np.diag(f, 2)+np.diag(f, -2)


@njit(cache=True, nogil=True)
def _tridiagonalize(a):
    """Symmetric Householder reduction; eigenvalues only."""
    a = a.copy()
    n = len(a)
    for k in range(n-2):
        v = a[k+1:, k].copy()
        norm = np.sqrt(np.dot(v, v))
        if norm == 0:
            continue
        v[0] += norm if v[0] >= 0 else -norm
        v /= np.sqrt(np.dot(v, v))
        sub = a[k+1:, k+1:]
        p = 2*(sub @ v)
        w = p - np.dot(v, p)*v
        for i in range(len(v)):
            for j in range(len(v)):
                sub[i, j] -= v[i]*w[j]+w[i]*v[j]
        alpha = -norm if a[k+1, k] >= 0 else norm
        a[k+1, k] = a[k, k+1] = alpha
        for j in range(k+2, n):
            a[j, k] = a[k, j] = 0.0
    return np.diag(a).copy(), np.diag(a, 1).copy()


@njit(cache=True, nogil=True)
def _implicit_shifted_ql(d, off, tol, maxiter):
    """Implicit Givens QL. Applied to reversed matrix -> shifted QR.

    Each sweep chases a bulge, uses a Wilkinson shift and deflates.
    """
    n = len(d)
    e = np.zeros(n)
    e[:n-1] = off
    iterations = 0
    for l in range(n):
        for attempt in range(maxiter):
            m = l
            while m < n-1:
                if abs(e[m]) <= tol*(abs(d[m])+abs(d[m+1])):
                    break
                m += 1
            if m == l:
                break
            iterations += 1
            g = (d[l+1]-d[l])/(2*e[l])
            r = np.hypot(g, 1.0)
            g = d[m]-d[l]+e[l]/(g+(r if g >= 0 else -r))
            s, c, p = 1.0, 1.0, 0.0
            for i in range(m-1, l-1, -1):
                f, b = s*e[i], c*e[i]
                r = np.hypot(f, g)
                e[i+1] = r
                if r == 0:
                    d[i+1] -= p
                    e[m] = 0
                    break
                s, c = f/r, g/r
                g = d[i+1]-p
                r = (d[i]-g)*s+2*c*b
                p = s*r
                d[i+1] = g+p
                g = c*r-b
            else:
                d[l] -= p
                e[l], e[m] = g, 0.0
                continue
        else:
            raise RuntimeError("QR не сошёлся за заданное число итераций")
    return np.sort(d), iterations


def shifted_qr(a, tol=2e-15, maxiter=100):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.all(np.isfinite(a)):
        raise ValueError("QR ожидает конечную квадратную матрицу")
    if not np.allclose(a, a.T, rtol=1e-13, atol=1e-13):
        raise ValueError("QR реализован для симметричных матриц")
    d, e = _tridiagonalize(a)
    vals, iters = _implicit_shifted_ql(d[::-1].copy(), e[::-1].copy(), tol, maxiter)
    return vals, iters


def inverse_iteration(d, e, f, eigenvalue, seed=0, iterations=12):
    scale = max(abs(eigenvalue), 1.0)
    shift = eigenvalue+scale*1e-8
    fact = band_factor(d-shift, e, f)
    v = np.random.default_rng(seed).normal(size=len(d))
    v /= np.sqrt(v@v)
    for _ in range(iterations):
        v = band_solve(fact, v)
        v /= np.sqrt(v@v)
    av = band_mv(d, e, f, v)
    val = float(v@av)
    residual = np.sqrt(np.sum((av-val*v)**2))/max(abs(val), 1.0)
    return val, v, float(residual)


@lru_cache(maxsize=24)
def _fft_plan(n):
    bits = n.bit_length()-1
    indices = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for _ in range(bits):
        rev = (rev << 1) | (indices & 1)
        indices >>= 1
    twiddles = tuple(np.exp(-2j*np.pi*np.arange(m//2)/m) for m in (2**k for k in range(1, bits+1)))
    return rev, twiddles


def fft(signal):
    """Cooley-Tukey radix-2 FFT, not np.fft. Input length must be 2**k."""
    x = np.asarray(signal, dtype=np.complex128)
    n = len(x)
    if n == 0 or n & (n-1):
        raise ValueError("Длина БПФ должна быть положительной степенью двойки")
    rev, twiddles = _fft_plan(n)
    out = x[rev].copy()
    for tw in twiddles:
        m = len(tw)*2
        blocks = out.reshape(-1, m)
        even = blocks[:, :m//2].copy()
        odd = blocks[:, m//2:].copy()*tw
        blocks[:, :m//2], blocks[:, m//2:] = even+odd, even-odd
    return out


def dft(x):
    x = np.asarray(x, dtype=np.complex128)
    k = np.arange(len(x))
    return np.exp(-2j*np.pi*np.outer(k, k)/len(x))@x


@njit(cache=True, nogil=True)
def _decimate(x, h, factor):
    out = np.zeros((len(x)-1)//factor+1)
    half = len(h)//2
    for j in range(len(out)):
        center = j*factor
        for k in range(len(h)):
            idx = center+k-half
            if 0 <= idx < len(x):
                out[j] += h[k]*x[idx]
    return out


def decimate(x, factor):
    """Zero-phase windowed-sinc anti-alias FIR then downsample.

    Cutoff .45/factor cycles/input-sample; zero extension at both endpoints.
    96*factor+1 Blackman taps, >=60 dB stopband beyond output Nyquist.
    """
    if not isinstance(factor, int) or factor < 1:
        raise ValueError("Множитель дискретизации должен быть целым >= 1")
    if factor == 1:
        return np.asarray(x).copy()
    k = np.arange(-48*factor, 48*factor+1)
    cutoff = 0.45/factor
    h = 2*cutoff*np.sinc(2*cutoff*k)*np.blackman(len(k))
    h /= np.sum(h)
    return _decimate(np.asarray(x, dtype=float), h, factor)
