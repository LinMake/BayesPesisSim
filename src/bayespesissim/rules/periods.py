"""Period decisions are independent of total runs across periods."""
CONTINUATIONS = {76284, 76412}


def sign(x):
    return int(x > 0) - int(x < 0)


def direct(year, phase):
    return year >= 2024 and phase == 1


def capacity(year, round_no):
    return 5 if round_no == 0 or year >= 2026 else 3


def decision(scores, played, short, direct_contest):
    """Compare periods won before considering a super inning or contest."""
    if 0 not in played:
        return None
    diff = lambda p: sign(scores[2 * p] - scores[2 * p + 1])
    if short:
        return int(diff(0) > 0) if diff(0) else None
    if 1 not in played:
        return None
    lead = diff(0) + diff(1)
    if lead:
        return int(lead > 0)
    if not direct_contest:
        if 2 not in played:
            return None
        if diff(2):
            return int(diff(2) > 0)
    return int(diff(3) > 0) if 3 in played and diff(3) else None
