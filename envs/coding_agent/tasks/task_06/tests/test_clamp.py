from src.clamp import clamp

def test_below():
    assert clamp(-5, lo=2, hi=8) == 2

def test_above():
    assert clamp(99, lo=2, hi=8) == 8

def test_inside():
    assert clamp(5, lo=2, hi=8) == 5
