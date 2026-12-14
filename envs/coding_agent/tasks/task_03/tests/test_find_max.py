from src.find_max import find_max

def test_basic():
    assert find_max([1, 9, 3]) == 9

def test_negatives():
    assert find_max([-5, -1, -3]) == -1
