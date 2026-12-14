from src.average import average

def test_ints():
    assert average([2, 4, 6]) == 4.0

def test_single():
    assert average([10.0]) == 10.0
