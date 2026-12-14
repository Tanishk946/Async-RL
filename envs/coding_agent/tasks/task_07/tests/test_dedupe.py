from src.dedupe import dedupe

def test_unique():
    src = ['a', 'b', 'a', 'c']
    assert dedupe(src) == ['a', 'b', 'c']
    assert src == ['a', 'b', 'a', 'c']
