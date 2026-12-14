def contains_ignore_case(haystack: str, needle: str) -> bool:
    """Return True if needle appears in haystack, ignoring case."""
    # BUG: case-sensitive
    return needle in haystack
