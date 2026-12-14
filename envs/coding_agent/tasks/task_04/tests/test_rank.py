from src.rank import rank_by_score

def test_order():
    rows = [('bob', 10), ('alice', 20), ('cara', 20)]
    assert rank_by_score(rows) == [('alice', 20), ('cara', 20), ('bob', 10)]
