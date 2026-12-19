"""Common random numbers for the isolated out-count contrast."""
from unittest.mock import patch
from . import event_study
from .conditional import games
from .out_skills import forecast


def synchronized(trials, seed, *args):
    # event_study adds the year to a base seed of 42. Each season gets its own range.
    year = seed - 42
    if not 2023 <= year <= 2026 or trials * len(args[3]) > 10_000_000:
        raise ValueError("Check seed ranges")
    first = 100_000_000 + (year - 2023) * 10_000_000
    return games(trials, first, *args, True)


def paired_forecast(out, methods, history, q):
    out.config["research"].update(reference="HB3", paired_draws=True)
    full = forecast(out, methods, history, q)
    return {k: full[k] for k in methods}


if __name__ == "__main__":
    with patch.object(event_study, "conditional_games", synchronized):
        event_study.run(["HB3", "HB3out"], 10000, 42, "Matched", paired_forecast, 2005)
