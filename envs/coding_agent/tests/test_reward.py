from coding_agent.rewards import SuiteResult, pass_ratio


def test_pass_ratio_basic():
    assert pass_ratio(3, 4) == 0.75


def test_pass_ratio_all_pass():
    assert pass_ratio(2, 2) == 1.0


def test_pass_ratio_none_pass():
    assert pass_ratio(0, 5) == 0.0


def test_pass_ratio_zero_total():
    assert pass_ratio(0, 0) == 0.0


def test_suite_result_pass_ratio_property():
    assert SuiteResult(passed=1, total=2).pass_ratio == 0.5
