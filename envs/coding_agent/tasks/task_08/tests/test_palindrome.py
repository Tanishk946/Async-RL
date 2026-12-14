from src.palindrome import is_palindrome

def test_yes():
    assert is_palindrome('racecar') is True

def test_no():
    assert is_palindrome('hello') is False
