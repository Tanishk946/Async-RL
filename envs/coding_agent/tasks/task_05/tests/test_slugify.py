from src.slugify import slugify

def test_basic():
    assert slugify('Hello World!') == 'hello-world'

def test_multi():
    assert slugify('Async RL Env') == 'async-rl-env'
