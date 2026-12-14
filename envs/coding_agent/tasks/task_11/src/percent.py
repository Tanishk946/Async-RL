def percent(part: int, whole: int) -> float:
    """Return part/whole as a percentage in [0, 100]."""
    if whole == 0:
        raise ZeroDivisionError
    # BUG: integer division truncates before scaling
    return (part // whole) * 100
