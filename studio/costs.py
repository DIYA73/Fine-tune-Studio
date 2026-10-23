"""Cost estimates. The numbers are placeholders until real GPU runs are measured."""

SECONDS_PER_EPOCH = 1200      # placeholder: 20 minutes per epoch
USD_PER_GPU_HOUR = 2.0        # placeholder: a rented GPU


def estimate_cost(
    epochs: int,
    seconds_per_epoch: float = SECONDS_PER_EPOCH,
    usd_per_hour: float = USD_PER_GPU_HOUR,
) -> float:
    hours = epochs * seconds_per_epoch / 3600
    return round(hours * usd_per_hour, 4)
