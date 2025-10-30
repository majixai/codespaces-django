from typing import Callable, Optional


def secant_root(f: Callable[[float], float], x0: float, x1: float, tol: float = 1e-6, maxiter: int = 50) -> Optional[float]:
    """Simple secant method root finder.

    Returns root or None if not converged.
    """
    f0 = f(x0)
    f1 = f(x1)
    for i in range(maxiter):
        if abs(f1 - f0) < 1e-12:
            return None
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        f2 = f(x2)
        if abs(x2 - x1) < tol:
            return x2
        x0, f0 = x1, f1
        x1, f1 = x2, f2
    return None
