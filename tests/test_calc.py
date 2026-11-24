from tools.calc import run_calc


def test_growth_rate():
    assert run_calc({"expression": "(62.4 - 48.9) / 48.9 * 100"}) == "27.6073619632"


def test_large_numbers_stay_exact():
    assert run_calc({"expression": "130497000000 + 1"}) == "130497000001"


def test_negative_and_power():
    assert run_calc({"expression": "-2 ** 3"}) == "-8"


def test_division_by_zero_returns_error():
    assert run_calc({"expression": "1 / 0"}).startswith("error:")


def test_code_is_rejected():
    assert run_calc({"expression": "__import__('os').system('ls')"}).startswith("error: unsupported syntax")


def test_huge_exponent_is_rejected():
    assert run_calc({"expression": "9 ** 9 ** 9"}).startswith("error: exponent")


def test_missing_expression_returns_error():
    assert run_calc({}).startswith("error: invalid input")
