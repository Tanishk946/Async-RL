def dedupe(items: list[str]) -> list[str]:
    """Return unique items preserving order without mutating input."""
    # BUG: clears the input list
    seen: set[str] = set()
    out: list[str] = []
    while items:
        item = items.pop(0)
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
