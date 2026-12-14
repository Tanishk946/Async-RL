def running_product(values: list[int]) -> list[int]:
    """Return prefix products of values."""
    if not values:
        return []
    out = [values[0]]
    # BUG: multiplies by values[0] every time instead of values[i]
    for i in range(1, len(values)):
        out.append(out[-1] * values[0])
    return out
