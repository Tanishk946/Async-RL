def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp x into [lo, hi]."""
    # BUG: compares against 0 instead of lo
    if x < 0:
        return lo
    if x > hi:
        return hi
    return x
