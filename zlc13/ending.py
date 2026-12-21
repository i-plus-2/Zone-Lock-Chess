"""Exact settlement for two independent sets of legal cells. No Torch dependency."""

N = 13
LEFT = sum(1 << i for i in range(0, N*N, N))
RIGHT = LEFT << (N-1)


def neighborhood(mask):
    """Union of the closed crosses of all set bits, without horizontal wrap."""
    return mask | ((mask & ~LEFT) >> 1) | ((mask & ~RIGHT) << 1) | (mask >> N) | (mask << N)


def independent_score(own, opp, black):
    """Black's final raw margin, or None while a move can still block a reply."""
    if own & opp or neighborhood(own) & opp:
        return None
    diff = own.bit_count() - opp.bit_count()
    # With a surplus the player to move will spend one extra turn.
    margin = diff - int(diff > 0)
    return margin if black else -margin
