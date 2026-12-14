from src.product import running_product

def test_basic():
    assert running_product([2, 3, 4]) == [2, 6, 24]
