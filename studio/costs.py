"""Cost tracking: what a training job is expected to cost, and what it really cost.

The price is a pretend GPU rate. The built-in trainer runs on the CPU, so the dollar amounts
are tiny, but the bookkeeping is the real thing: every finished job records its measured
seconds, and the estimate for the next job is fitted from those measurements (Lesson 9's
line fit, without an intercept). When the LoRA backend arrives, only the rate changes.

A "unit" of work is one training example seen once: num_examples * epochs.
"""

USD_PER_GPU_HOUR = 2.0               # pretend GPU rental price
DEFAULT_SECONDS_PER_UNIT = 0.00004   # first guess, used until a job has finished


def fit_seconds_per_unit(observations) -> float:
    """Best-fit seconds per unit from (units, seconds) pairs of finished jobs: the
    least-squares line through the origin, seconds = rate * units."""
    observations = list(observations)
    top = sum(units * seconds for units, seconds in observations)
    bottom = sum(units * units for units, _ in observations)
    if bottom == 0:
        return DEFAULT_SECONDS_PER_UNIT          # nothing measured yet
    return top / bottom


def seconds_to_usd(seconds: float, usd_per_hour: float = USD_PER_GPU_HOUR) -> float:
    return round(seconds / 3600 * usd_per_hour, 6)


def estimate_cost(units: float, observations=(), usd_per_hour: float = USD_PER_GPU_HOUR) -> float:
    """Expected cost of a job with this much work, learned from the finished jobs so far."""
    seconds = units * fit_seconds_per_unit(observations)
    return seconds_to_usd(seconds, usd_per_hour)
