from src.safe_first import safe_first

def test_nonempty():
    assert safe_first([7, 8]) == 7

def test_empty_default():
    assert safe_first([], default=42) == 42
