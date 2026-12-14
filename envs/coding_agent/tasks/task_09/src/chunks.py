def chunked(items: list[int], size: int) -> list[list[int]]:
    """Split items into consecutive chunks of length size."""
    if size <= 0:
        raise ValueError('size')
    # BUG: steps by size-1, overlapping / wrong lengths
    return [items[i:i + size] for i in range(0, len(items), size - 1 or 1)]
