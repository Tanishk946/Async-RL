def sum_range(start: int, end: int) -> int:
    """Return sum of integers from start to end inclusive."""
    total = 0
    # BUG: exclusive upper bound (should be end + 1)
    for i in range(start, end):
        total += i
    return total
