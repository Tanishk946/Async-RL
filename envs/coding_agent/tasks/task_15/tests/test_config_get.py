from src.config_get import get_port

def test_present():
    assert get_port({'port': 3000}) == 3000

def test_default():
    assert get_port({}) == 8080
