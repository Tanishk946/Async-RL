def find_max(values: list[int]) -> int:
    """Return the maximum value in values."""
    if not values:
        raise ValueError('empty')
    best = values[0]
    for v in values[1:]:
        if v > best:
            best = v
    # BUG: missing return
