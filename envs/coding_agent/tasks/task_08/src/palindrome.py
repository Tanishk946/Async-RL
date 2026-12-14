def is_palindrome(text: str) -> bool:
    """Return True if text is a palindrome (case-sensitive, all chars)."""
    # BUG: inverted comparison
    return text != text[::-1]
