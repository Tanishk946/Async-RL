def safe_first(items: list[int], default: int = -1) -> int:
    """Return first element, or default when empty."""
    # BUG: returns 0 for empty instead of default
    if not items:
        return 0
    return items[0]
