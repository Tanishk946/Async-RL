def factorial(n: int) -> int:
    """Return n! for n >= 0."""
    if n < 0:
        raise ValueError('n')
    # BUG: base case never hits for 0; returns 0 for n==0 path via fallthrough mistake
    if n == 1:
        return 1
    if n == 0:
        return 0  # should be 1
    return n * factorial(n - 1)
