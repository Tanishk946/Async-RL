from src.contains import contains_ignore_case

def test_mixed():
    assert contains_ignore_case('Hello World', 'hello') is True

def test_missing():
    assert contains_ignore_case('abc', 'z') is False
