# Watchlist protocol tests

The previous live W2E stream/snapshot are not distributed. They remain in the
private research workspace. `tests/helpers/synthetic_data.py` now authors local
protocol inputs and scores for reducer, HTTP/SSE and lifecycle tests without
reading or transforming the original recordings. These are synthetic test
fixtures, not evidence of live model behavior.
