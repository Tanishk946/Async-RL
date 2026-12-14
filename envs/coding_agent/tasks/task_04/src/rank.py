def rank_by_score(rows: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """Sort rows by score descending, then name ascending."""
    # BUG: sorts by name only
    return sorted(rows, key=lambda r: r[0])
