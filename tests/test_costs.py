import pytest

from studio import costs


def test_with_no_finished_jobs_the_default_rate_is_used():
    assert costs.fit_seconds_per_unit([]) == costs.DEFAULT_SECONDS_PER_UNIT


def test_the_fitted_rate_is_the_least_squares_slope_through_the_origin():
    assert costs.fit_seconds_per_unit([(10, 1.0), (20, 2.0)]) == pytest.approx(0.1)
    assert costs.fit_seconds_per_unit([(1, 2.0), (2, 3.0)]) == pytest.approx(8 / 5)


def test_seconds_to_usd():
    assert costs.seconds_to_usd(3600, usd_per_hour=2.0) == 2.0
    assert costs.seconds_to_usd(1800, usd_per_hour=2.0) == 1.0
    assert costs.seconds_to_usd(0) == 0.0


def test_estimate_cost_scales_with_the_work_and_follows_the_observations():
    assert costs.estimate_cost(0) == 0.0
    observed = [(1000, 100.0)]                       # 0.1 seconds per unit
    assert costs.estimate_cost(2000, observed, usd_per_hour=3.6) == pytest.approx(0.2)


def test_each_backend_has_its_own_first_guess():
    assert costs.default_rate("char") == costs.DEFAULT_SECONDS_PER_UNIT
    assert costs.default_rate("lora") == costs.DEFAULT_SECONDS_PER_UNIT_LORA
    assert costs.DEFAULT_SECONDS_PER_UNIT_LORA > costs.DEFAULT_SECONDS_PER_UNIT


def test_a_custom_first_guess_is_used_until_a_job_has_finished():
    assert costs.fit_seconds_per_unit([], default=7.0) == 7.0
    assert costs.fit_seconds_per_unit([(10, 1.0)], default=7.0) == pytest.approx(0.1)
    assert costs.estimate_cost(3600, default=1.0, usd_per_hour=2.0) == pytest.approx(2.0)
