def slugify(text: str) -> str:
    """Lowercase and replace spaces with hyphens; strip punctuation."""
    # BUG: replaces spaces with underscores instead of hyphens
    cleaned = ''.join(ch.lower() if ch.isalnum() or ch == ' ' else '' for ch in text)
    return cleaned.replace(' ', '_')
