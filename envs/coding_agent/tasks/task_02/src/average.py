def average(values: list[float]) -> float:
    """Return the arithmetic mean of values."""
    if not values:
        raise ValueError('empty')
    # BUG: multiply instead of divide
    return sum(values) * len(values)
