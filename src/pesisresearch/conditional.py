"""Change P(success | recorded opportunity) in a single family of starting states.

A separate simulation loop leaves the step-06 code fingerprint untouched. Its
negative-control path must reproduce the original model exactly at the same seed.
"""
import numpy as np
from numba import njit
from bayespesissim.simulation.markov import grid
from bayespesissim.simulation.transitions import kernel, expectancy
from .horizon import groups


def credit_tables(opportunities, train, base, mask=1, attempt=False):
    """Factor the role transition into three labels and conditional destinations.

    Axis order is role, ability, outs, label, joint (runs, next state). Labels 0/1
    denote confirmed failure/success. Category 2 preserves other appearances.
    """
    states = np.array([mask, mask + 8, mask + 16])
    raw = np.zeros((4, 3, 3, 125))
    part = opportunities
    if len(part) != len(train[train["mask"] == mask]):
        raise ValueError("Missing or duplicate label rows")
    np.add.at(raw, (groups(part), part.outs, part.label, part.runs * 25 + part.t), 1)
    pool = raw.sum(axis=0)
    prior = pool / pool.sum((1, 2), keepdims=True)
    smoothed = raw + 120 * prior[None, ...]
    ev, _ = expectancy(kernel(train))
    items = np.arange(125)
    value = items // 25 + ev[items % 25] - ev[states, None]
    mass = (
        smoothed[:, None, ...]
        * np.exp(grid[:, None, None, None] * value[None, :, None, :])[None, ...]
    )
    mass /= mass.sum((3, 4), keepdims=True)
    # Summing the latent labels must reproduce every entry of the frozen CDF.
    np.testing.assert_allclose(mass.sum(axis=3).cumsum(axis=-1), base[:, :, states, :], atol=1e-12)
    total = mass.sum(axis=4)
    if (total[:, :, :, :2] <= 0).any():
        raise ValueError("Unsupported conditional outcome")
    confirmed = total[:, :, :, :2].sum(axis=-1)
    rate = total[:, :, :, 1] / confirmed
    # Marginal CDF for q=0 and the change for each unit increase in q.
    failure = mass[:, :, :, 0, :] / total[:, :, :, 0, None]
    success = mass[:, :, :, 1, :] / total[:, :, :, 1, None]
    intercept = (mass[:, :, :, 2, :] + confirmed[..., None] * failure).cumsum(axis=-1)
    slope = (confirmed[..., None] * (success - failure)).cumsum(axis=-1)
    np.testing.assert_allclose(
        intercept + rate[..., None] * slope, base[:, :, states, :], atol=1e-12
    )
    if attempt:
        # Keep each conditional distribution fixed, including the skill tilt.
        # Switch the interpolation axis to the probability of a recorded attempt.
        other = mass[:, :, :, 2, :] / total[:, :, :, 2, None]
        recorded = (mass[:, :, :, 0, :] + mass[:, :, :, 1, :]) / confirmed[..., None]
        intercept = other.cumsum(axis=-1)
        slope = (recorded - other).cumsum(axis=-1)
        np.testing.assert_allclose(
            intercept + confirmed[..., None] * slope, base[:, :, states, :], atol=1e-12
        )
        return intercept, slope, rate, confirmed
    return intercept, slope, confirmed, rate


@njit(cache=True)
def choose(intercept, slope, q, u):
    # Right-sided inverse CDF. Clamp the final bin against roundoff at 1.
    left = 0
    right = len(intercept) - 1
    while left < right:
        mid = (left + right) // 2
        if u < intercept[mid] + q * slope[mid]:
            right = mid
        else:
            left = mid + 1
    return left


@njit(cache=True)
def partition_draw(extra, r, j, outs, q, u, hold, pick):
    """Relative mass changes for hold and pickoff, preserving joint destinations."""
    cdf, slope, _, _ = extra
    h, p = 9 + outs, 12 + outs
    u *= 1 + hold * cdf[r, j, h, -1] + pick * cdf[r, j, p, -1]
    lo, hi = 0, 124
    while lo < hi:
        mid = (lo + hi) // 2
        x = cdf[r, j, outs, mid] + q * slope[r, j, outs, mid]
        x += hold * cdf[r, j, h, mid] + pick * cdf[r, j, p, mid]
        if u < x:
            hi = mid
        else:
            lo = mid + 1
    return lo


@njit(cache=True)
def record_first(row, extra, r, j, outs, item, q, hold, pick):
    """Integrate latent classes conditional on the accepted joint destination."""
    mass = extra[1][r, j]
    start = 6 + 6 * outs
    offset = 133 + 10 * outs
    total = 0.0
    weights = (1.0 - q, float(q), 1.0 + hold, 1.0 + pick, 1.0, 1.0)
    for k in range(6):
        total += weights[k] * mass[start + k, item]
    if total <= 0:
        raise ValueError("Unsupported accepted destination")
    for k in range(6):
        row[offset + k] += weights[k] * mass[start + k, item] / total
    row[offset + 6] += 1
    row[offset + 7] += item >= 25 or (item % 25 < 24 and (item % 25 & 6) > 0)
    norm = 1 + hold * extra[0][r, j, 9 + outs, -1] + pick * extra[0][r, j, 12 + outs, -1]
    row[offset + 8] += extra[2][r, j, outs] / norm
    row[offset + 9] += q * extra[2][r, j, outs] / norm


@njit(cache=True)
def available_choice(cdf, used, u):
    """Keep regular mass and remove already-used joker mass before drawing."""
    total = 1.0 - cdf[2]
    for i in range(3):
        if not used & (1 << i):
            total += cdf[i] - (cdf[i - 1] if i else 0.0)
    remaining = u * total
    for i in range(3):
        if not used & (1 << i):
            remaining -= cdf[i] - (cdf[i - 1] if i else 0.0)
            if remaining < 0:
                return i
    return -1


@njit(cache=True)
def last_joker(row, used, u):
    """Condition the choice on an unused joker, with a uniform sparse fallback."""
    mass = 0.0
    count = 0
    for i in range(3):
        if not used & (1 << i):
            mass += row[i] - (row[i - 1] if i else 0.0)
            count += 1
    if not count:
        raise ValueError("No joker left")
    x = u * (mass if mass > 0 else count)
    last = -1
    for i in range(3):
        if not used & (1 << i):
            last = i
            x -= (row[i] - (row[i - 1] if i else 0.0)) if mass > 0 else 1.0
            if x < 0:
                return i
    return last


@njit(cache=True)
def next_owners(mask, dest, slot, owners, result):
    """Keep identities only for unambiguous flow under no passing.

    With no runs, either every participant survives or some disappear.
    In the latter case only a newly occupied first is uniquely attributable.
    """
    result[:] = 12
    if dest >= 24:
        return result
    participants = 1
    occupied = 0
    for i in range(3):
        participants += (mask >> i) & 1
        occupied += (dest >> i) & 1
    if occupied == participants:
        source = -1
        for i in range(3):
            if dest & (1 << i):
                result[i] = slot if source == -1 else owners[source]
                source += 1
                while source < 3 and not mask & (1 << source):
                    source += 1
    elif dest & 1 and not mask & 1:
        result[0] = slot
    return result


GOLDEN = np.uint64(0x9E3779B97F4A7C15)


@njit(cache=True)
def splitmix(z):
    """SplitMix64 finalizer. Unsigned products wrap modulo 2**64."""
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def identity_key(fixture, half):
    """Stream for one regulation half. Never touches the engine generator."""
    return splitmix(splitmix(np.uint64(fixture) + GOLDEN) + np.uint64(half + 1) * GOLDEN)


@njit(cache=True)
def identity_uniform(key, counter):
    """Counter-based uniform on [0, 1) with 53 random bits."""
    z = splitmix(np.uint64(key) + np.uint64(counter + 1) * GOLDEN)
    return (z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def finish_draw(item, cdf, skill, shares, q, label_u, flip_u, dest_u):
    """Couple a new success probability to an already accepted TrackRun2 item.

    shares[item] gives the posterior failure and success shares. The ability
    tilt and Reach multiplier cancel within an item. They still matter when
    drawing another destination conditional on its class. Negative q audits
    the control. Return item, attempted, scored, missing-support fallback.
    """
    failure, success = shares[item, 0], shares[item, 1]
    if label_u >= failure + success:
        return item, 0, 0, 0
    scored = int(label_u >= failure)
    if q < 0:
        return item, 1, scored, 0

    # Integrate only on confirmed attempts. No per-draw array allocation.
    f = s = previous = 0.0
    for i in range(125):
        mass = (cdf[i] - previous) * skill[i]
        previous = cdf[i]
        f += mass * shares[i, 0]
        s += mass * shares[i, 1]
    if f <= 0 or s <= 0:
        return item, 1, scored, 1
    parent = s / (f + s)
    # Flip only enough outcomes to move the accepted success rate to q.
    if scored:
        if q >= parent or flip_u >= (parent - q) / parent:
            return item, 1, scored, 0
    elif q <= parent or parent >= 1 or flip_u >= (q - parent) / (1 - parent):
        return item, 1, scored, 0
    target = 1 - scored
    threshold = dest_u * (s if target else f)
    previous = cumulative = 0.0
    last = item
    for i in range(125):
        mass = (cdf[i] - previous) * skill[i] * shares[i, target]
        previous = cdf[i]
        if mass > 0:
            last = i
            cumulative += mass
            if cumulative > threshold:
                break
    return last, 1, target, 0


@njit(cache=True)
def track_owners(index, sources, cdf, state, item, slot, owners, result, key, counter):
    """Sample one joint assignment for an accepted (state, item), else use next_owners.

    Sources 1-3 inherit the previous owner of that base and 4 the batting slot. An
    unknown owner (12) stays unknown. Returns whether the lookup held the key.
    """
    start = index[state, item, 0]
    count = index[state, item, 1]
    if count == 0:
        next_owners(state % 8, item, slot, owners, result)
        return False
    u = identity_uniform(key, counter)
    row = start + count - 1
    for i in range(start, start + count - 1):
        if u < cdf[i]:
            row = i
            break
    result[:] = 12
    dest = item % 25
    if dest < 24:
        for b in range(3):
            code = sources[row, b]
            if dest & (1 << b):
                if 1 <= code <= 3:
                    result[b] = owners[code - 1]
                elif code == 4:
                    result[b] = slot
    return True


@njit(cache=True)
def advance_accept(delta, mask, item):
    success = item >= 25 or (item < 24 and (item & 7) > mask)
    return np.exp(min(0.0, delta if success else -delta))


@njit(cache=True)
def proposal_rate(probs, matchup, slot, outs, runner):
    """Optional first-base joint probabilities follow the 13 owner shifts."""
    if matchup is not None and matchup.shape[2] == 52 and outs < 3:
        return matchup[0, slot, 13 + 13 * outs + runner]
    return probs[slot, outs]


@njit(cache=True)
def first_draw(extra, r, j, outs, q, u, a):
    """Keep the original destination distribution within each recorded class."""
    intercept, slope, confirmed, _ = extra
    c = confirmed[r, j, outs]
    if a < 0 or a == c:
        return choose(intercept[r, j, outs], slope[r, j, outs], q, u)
    # Original CDF = c * conditional(q) + (1-c) * other.
    # Replacing c with a preserves the empirical joint run and base transitions.
    weight = a / c
    left, right = 0, 124
    while left < right:
        mid = (left + right) // 2
        old = intercept[r, j, outs, mid] + q * slope[r, j, outs, mid]
        other = intercept[r, j, 6 + outs, mid]
        if u < other + weight * (old - other):
            right = mid
        else:
            left = mid + 1
    return left


@njit(cache=True)
def sequence_band(appearance):
    """Separate the first three appearances, then 4–6 and 7+."""
    return appearance if appearance < 3 else (3 if appearance < 6 else 4)


@njit(cache=True)
def inning_choice(row, timing, share, u):
    """Adjust call odds and reweight available joker slots conditional on calling."""
    if timing == 1 and share[0] == 1 and share[1] == 1 and share[2] == 1:
        return np.searchsorted(row, u, side="right")
    call = row[2] * timing
    call /= 1 - row[2] + call
    if u >= call:
        return 3
    a = row[0] * share[0]
    b = (row[1] - row[0]) * share[1]
    c = (row[2] - row[1]) * share[2]
    draw = u / call * (a + b + c)
    return 0 if draw < a else (1 if draw < a + b else 2)


@njit(cache=True)
def out_accept(policy, inning, band, slot, state, item):
    if policy is None or inning != 0:
        return 1.0
    return policy[0][band, slot // 3, state, int(item % 25 // 8 > state // 8)]


@njit(cache=True)
def debit_jump(stage, remaining, offset, anchored):
    """Only debit within-half gaps in the new skip and pair experiments."""
    if stage == 4 or (stage >= 5 and not anchored):
        return offset, remaining
    gap = min(offset, remaining - 1)
    return gap, remaining - gap


@njit(cache=True)
def after_pair(stage, remaining, prior, runs):
    if runs // 2 == prior // 2:
        return remaining
    # 151 is beyond the turn loop. Stages 4 and 5 isolate pre-pair limits.
    return 151 if stage in (4, 5) else 9


@njit(cache=True)
def late_weight(late, left, state, item):
    if late is None or left > 3:
        return 1.
    dest = item % 25
    category = 2 if dest == 24 else int(dest // 8 > state // 8)
    return late[1][left-1, state, category, int(item >= 25)]


@njit(cache=True)
def turn(
    base,
    joker,
    skip,
    theta,
    cursor,
    shift,
    extra,
    probs,
    totals,
    target=2,
    available=False,
    attempt=False,
    inning=4,
    need=-1,
    rotation=False,
    pressure=None,
    skill=None,
    matchup=None,
    tracking=None,
    key=0,
    inning_policy=None,
    clock=0,
    late=None,
    finish=None,
    runner_odds=None,
):
    if finish is not None and (totals.shape[1] < 140 or skill is None or tracking is None):
        raise ValueError("Conditional scoring needs tracked audit counters")
    intercept, slope, confirmed, rate = extra
    state = 0
    used = 0
    runs = 0
    remaining = 9
    regular = 0
    opening = pressure is not None and pressure.shape[1] >= 15560 and inning < 4
    # Optional previous terminal state. The ordinary cursor still determines
    # the joker draw. Only a regular opening the next half uses this context.
    previous_state = -1
    if late is not None and cursor >= 9:
        previous_state = cursor // 9 - 1
        cursor %= 9
    resume = cursor < 0
    if resume:
        cursor = -cursor - 1
    initial_cursor = cursor
    seen_third = False
    owners = np.full(3, 12, np.int64)
    scratch = np.empty(3, np.int64)
    for appearance in range(150):
        capacity = remaining
        band = sequence_band(appearance)
        prior_cursor = cursor
        anchored = regular > 0
        jumped = 0
        before = used
        slot = -1
        u = np.random.random()
        if inning_policy is not None:
            pos = state + 24 * used
            if inning_policy[2].shape[0] == 150:
                # Availability is measured before this choice, including the
                # possibility that all three jokers have already batted.
                idx = inning_choice(joker[pos, cursor], inning_policy[2][appearance, used, 0],
                                    inning_policy[3][appearance, used, 0], u)
            else:
                idx = inning_choice(joker[pos, cursor], inning_policy[2][inning, pos, cursor],
                                    inning_policy[3][inning, pos, cursor], u)
            if idx < 3 and not used & (1 << idx):
                slot = 9 + idx
                used |= 1 << idx
        elif available and used:
            idx = available_choice(joker[state, cursor], used, u)
            if idx >= 0:
                slot = 9 + idx
                used |= 1 << idx
        else:
            for idx in range(3):
                if u < joker[state + (24 * used if joker.shape[0] > 24 else 0), cursor, idx]:
                    if not (used & (1 << idx)):
                        slot = 9 + idx
                        used |= 1 << idx
                    break
        # Once the regular order is exhausted only unused jokers can bat.
        if rotation and remaining == 0 and slot < 0:
            row = joker[state + (24 * used if joker.shape[0] > 24 else 0), cursor]
            slot = 9 + last_joker(row, used, np.random.random())
            used |= 1 << (slot - 9)
        if slot < 0:
            if (
                state % 8 == 0
                and not resume
                and not (
                    pressure is not None and inning < 4 and pressure[0, 0] > 0 and appearance == 0
                )
            ):
                u = np.random.random()
                for idx in range(9):
                    cutoff = skip[state // 8, cursor, idx]
                    # The extra rows apply only to regular openers of later
                    # regulation innings. Joker selection has already happened.
                    if skip.shape[0] == 6 and appearance == 0 and 0 < inning < 4:
                        cutoff = skip[2 + inning, cursor, idx]
                        if late is not None and previous_state >= 0:
                            cutoff = late[0][previous_state, cursor, idx]
                    if inning_policy is not None and anchored:
                        cutoff = inning_policy[1][inning, state // 8, cursor, idx]
                    if (
                        pressure is not None
                        and opening
                        and pressure[0, 6]
                        and regular < 3
                        and (regular > 0 or inning == 0)
                    ):
                        cutoff = pressure[regular, 15317 + 81 * (state // 8) + 9 * cursor + idx]
                    if u < cutoff:
                        if clock >= 4:
                            idx, remaining = debit_jump(clock, remaining, idx, anchored)
                            jumped = idx
                        elif rotation:
                            idx = min(idx, remaining - 1)
                            jumped = idx
                            # Sensitivity: keep the actual opening choice, but
                            # anchor the nine slots to the first regular drawn.
                            if not (
                                pressure is not None
                                and pressure[0, 1] > 0
                                and inning > 0
                                and appearance == 0
                            ):
                                remaining -= idx
                        cursor = (cursor + idx) % 9
                        break
            remaining -= 1
            slot = cursor
            resume = False
            cursor = (cursor + 1) % 9
        available_now = 0
        if late is not None:
            available_now = remaining + 4 - (used & 1) - ((used >> 1) & 1) - ((used >> 2) & 1)
        if inning_policy is not None and inning_policy[2].shape[0] == 150:
            # Record actual choices, including forced calls. Pack the four
            # inning x 150 appearance x eight mask x four action counts.
            action = slot - 8 if slot >= 9 else 0
            cell = ((inning * 150 + appearance) * 8 + before) * 4 + action
            totals[cell // 1600, 355 + cell % 1600] += 1
        # Audit before the current batter consumes a slot. No random draws here.
        if totals.shape[1] > 3 and state & 4:
            for i in range(3):
                free = not (before & (1 << i))
                for kind in range(2):
                    if (kind == 0 and not seen_third) or (kind == 1 and state % 8 == 4):
                        k = 3 + 3 * kind
                        totals[9 + i, k] += 1
                        totals[9 + i, k + 1] += free
                        totals[9 + i, k + 2] += slot == 9 + i
            seen_third = True
        j = max(0, min(260, round((shift + theta[slot] + 0.65) * 200)))
        r = slot // 3
        u = np.random.random()
        use_first = False
        chance = -1.0
        hold = pick = 0.0
        # Three columns per intervention, ordered by base mask and then outs.
        if state % 8 == 1 or (probs.shape[1] == 6 and state % 8 == target):
            outs = state // 8 + 3 * int(state % 8 != 1)
            q = proposal_rate(probs, matchup, slot, outs, owners[0])
            use_first = state % 8 == 1 and q >= 0
            if use_first and matchup is not None and matchup.shape[2] == 39:
                hold = matchup[0, slot, 13 + owners[0]]
                pick = matchup[0, slot, 26 + owners[0]]
            if use_first and matchup is not None and matchup.shape[2] == 91:
                # Three blocks of 13 owners each, indexed by outs.
                key_index = 13 + 13 * outs + owners[0]
                value = matchup[0, slot, key_index]
                # Negative entries encode a runner log-odds adjustment to HB3.
                if value < 0:
                    q = q / (q + (1.0 - q) * (-value))
                else:
                    q = value
                chance = matchup[0, slot, key_index + 39]
            if q < 0:
                q = rate[r, j, outs]
                item = np.searchsorted(base[r, j, state], u, side="right")
            elif hold != 0 or pick != 0:
                item = partition_draw(extra, r, j, outs, q, u, hold, pick)
            else:
                item = first_draw(extra, r, j, outs, q, u, chance)
            if outs >= probs.shape[1] - 3:
                totals[slot, 0] += 1
                totals[slot, 1] += q if attempt else confirmed[r, j, outs]
                totals[slot, 2] += confirmed[r, j, outs] * q
        else:
            item = np.searchsorted(base[r, j, state], u, side="right")
        if skill is not None and pressure is None:
            # Accept a full transition. A runner out can coexist with a
            # successful batter. Keep the existing HB3 first-base proposal.
            delta = 0.0
            mask = state % 8
            if matchup is not None and (mask == 1 or mask == 2 or mask == 4):
                b = 0 if mask == 1 else (1 if mask == 2 else 2)
                delta = matchup[b, slot, owners[b]]
                totals[slot, 116 + 2 * b] += 1
                totals[slot, 117 + 2 * b] += owners[b] < 12
            while np.random.random() >= skill[slot, state, item] * advance_accept(
                delta, mask, item
            ) * out_accept(inning_policy, inning, band, slot, state, item) * late_weight(
                late, available_now, state, item
            ):
                u = np.random.random()
                # Retry the same proposal, including its runner identity.
                if hold != 0 or pick != 0:
                    item = partition_draw(extra, r, j, state // 8, q, u, hold, pick)
                elif use_first:
                    item = first_draw(extra, r, j, state // 8, q, u, chance)
                else:
                    item = np.searchsorted(base[r, j, state], u, side="right")
        if finish is not None and skill is not None and inning < 4 and state % 8 == 4:
            # Only regulation. 0..149 are reserved for identity draws. The
            # three disjoint counter ranges leave the engine stream untouched.
            o = state // 8
            old = item
            target_p = finish[1][slot, o]
            if runner_odds is not None and 0 < target_p < 1:
                # The owner before the play, never the batter or a subsequent occupant.
                multiplier = runner_odds[owners[2]]
                if multiplier != 1.0:
                    target_p = target_p / (target_p + (1 - target_p) * multiplier)
            item, tried, scored, fallback = finish_draw(
                old, base[r, j, state], skill[slot, state], finish[0][r, o],
                target_p, identity_uniform(key, 150 + appearance),
                identity_uniform(key, 300 + appearance), identity_uniform(key, 450 + appearance),
            )
            cell = 3 * inning + o
            totals[cell, 133] += 1
            totals[cell, 134] += tried
            totals[cell, 135] += scored
            totals[cell, 136] += item != old
            totals[cell, 137] += fallback
            totals[cell, 138] += item // 25
            totals[cell, 139] += item % 25 == 24
        if pressure is not None and inning < 4:
            # Include the current batter. Skips have already consumed slots.
            left = remaining + 4 - (used & 1) - ((used >> 1) & 1) - ((used >> 2) & 1)
            # Rejection sampling retains the full joint destination draw,
            # including the HB3 override when the first base alone is occupied.
            if pressure[left, 4] > 0:
                while True:
                    category = 2 * int(item % 25 // 8 > state // 8) + int(item >= 25)
                    accept = pressure[left, category]
                    if pressure.shape[1] >= 317 and pressure[0, 2]:
                        # Six joint outcomes per state and run parity. Retain
                        # all runs and occupied bases on the accepted play.
                        outcome = 2 if item % 25 == 24 else category // 2
                        pair = int(runs % 2 + item // 25 >= 2)
                        accept = pressure[
                            left, 5 + 12 * state + 6 * (runs % 2) + 2 * outcome + pair
                        ]
                        if pressure.shape[1] >= 9317 and pressure[0, 4]:
                            accept *= pressure[left, 317 + 125 * state + item]
                        if opening and regular < 3 and slot < 9:
                            accept *= pressure[regular, 9317 + 125 * state + item]
                    # In combined models both factors apply on every retry.
                    if skill is not None:
                        accept *= skill[slot, state, item]
                    if np.random.random() < accept:
                        break
                    u = np.random.random()
                    if state % 8 == 1 and probs[slot, state // 8] >= 0:
                        item = choose(
                            intercept[r, j, state // 8],
                            slope[r, j, state // 8],
                            probs[slot, state // 8],
                            u,
                        )
                    else:
                        item = np.searchsorted(base[r, j, state], u, side="right")
            if totals.shape[1] >= 120:
                totals[left - 1, 116] += 1
                totals[left - 1, 117] += item % 25 // 8 > state // 8
                totals[left - 1, 118] += item >= 25
                totals[left - 1, 119] += item % 25 == 24
            if totals.shape[1] >= 124:
                totals[left - 1, 120] += runs % 2 + item // 25 >= 2
                totals[left - 1, 121] += state // 8 == 2
                totals[left - 1, 122] += state // 8 == 2 and item % 25 == 24
            if totals.shape[1] >= 132:
                # Terminal transitions are capped at three outs. Wounds are
                # latent labels conditional on the sampled joint destination.
                added = item % 25 // 8 - state // 8
                pos = 125 * state + item
                totals[left - 1, 124] += added >= 2
                totals[left - 1, 125] += added == 3
                totals[left - 1, 126] += added
                totals[left - 1, 127] += pressure[left, 3317 + pos]
                totals[left - 1, 128] += pressure[left, 6317 + pos]
                totals[left - 1, 129 + state // 8] += 1
            if (
                pressure.shape[1] >= 317
                and pressure[0, 3]
                and inning < 3
                and slot < 9
                and item % 25 == 24
                and np.random.random() < pressure[slot + 1, 293 + state]
            ):
                # Encode a pending regular batter across this boundary only.
                cursor = -slot - 1
                if totals.shape[1] >= 124:
                    totals[slot, 123] += 1
        if pressure is not None and opening and slot < 9:
            if regular < 3 and totals.shape[1] >= 140:
                # Count the actual first three regular appearances, regardless
                # of intervening jokers, skipped positions or run-pair resets.
                totals[regular, 132] += 1
                totals[regular, 133] += state // 8
                totals[regular, 134] += state < 8
                totals[regular, 135] += state < 8 and item % 25 >= 8
                totals[regular, 136] += pressure[regular, 12317 + 125 * state + item]
                if state % 8 == 0 and (regular or inning == 0):
                    totals[regular, 137] += 1
                    totals[regular, 138] += jumped > 0
                    totals[regular, 139] += jumped
            regular += 1
        elif inning_policy is not None and slot < 9:
            regular += 1
        # Optional regulation counters. No extra random draws.
        if inning_policy is not None:
            row = totals[slot]
            i = 155 + 10 * (5 * inning + band)
            added = item % 25 // 8 - state // 8
            row[i] += 1
            row[i+1] += state < 8
            row[i+2] += state < 8 and added > 0
            row[i+3] += added > 0
            row[i+4] += added
            row[i+5] += item % 25 == 24
            row[i+6] += item // 25
            row[i+7] += state % 8 == 0
            if anchored and slot < 9 and state % 8 == 0:
                row[i+8] += 1
                row[i+9] += slot != prior_cursor
        if matchup is not None and totals.shape[1] >= 155:
            row = totals[slot]
            row[133] += 1
            row[134] += state % 8 == 1
            if state % 8 == 0:
                row[135 + state // 8] += 1
                row[138 + state // 8] += item % 25 % 8 == 1
                row[141] += item % 25 % 2 == 1
            if appearance == 0:
                row[142 + inning] += 1
                if inning > 0 and slot < 9:
                    row[146 + (slot - initial_cursor) % 9] += 1
        if matchup is not None and totals.shape[1] == 163 and state % 8 == 1:
            record_first(totals[slot], extra, r, j, state // 8, item, q, hold, pick)
        if totals.shape[1] > 9 and inning < 4:
            totals[slot, 9 + state] += 1
            totals[slot, 33 + state] += item // 25
            totals[slot, 57 + inning] += 1
            dest = item % 25
            for b in range(3):
                if dest != 24 and dest & (1 << b) and not state & (1 << b):
                    totals[slot, 61 + b] += 1
            if state % 8 == 4:
                totals[slot, 64] += confirmed[r, j, outs]
                totals[slot, 65] += confirmed[r, j, outs] * q
        if matchup is not None:
            if tracking is not None:
                # Opt-in. Identity draws use their own stream, not np.random.
                sampled = track_owners(
                    tracking[0],
                    tracking[1],
                    tracking[2],
                    state,
                    item,
                    slot,
                    owners,
                    scratch,
                    key,
                    appearance,
                )
                after = item % 25
                for b in range(3):
                    if after < 24 and after & (1 << b):
                        totals[slot, 122 + 3 * b] += 1
                        totals[slot, 123 + 3 * b] += scratch[b] < 12
                        totals[slot, 124 + 3 * b] += not sampled
                totals[slot, 131 + int(not sampled)] += 1
            else:
                next_owners(state % 8, item, slot, owners, scratch)
            owners, scratch = scratch, owners
        if late is not None:
            row = totals[available_now-1]
            row[1983] += 1
            row[1984] += item % 25 // 8 > state // 8
            row[1985] += item % 25 == 24
            row[1986] += item >= 25
            row[1987] += runs % 2 + item // 25 >= 2
            row[1988] += slot >= 9
            row[1989] += jumped if anchored else 0
            if appearance == 0 and previous_state >= 0 and slot < 9:
                row[1990] += 1
                row[1991] += jumped == 8
            if inning < 3 and item % 25 == 24 and slot < 9:
                cursor += 9 * (state + 1)
        state = item % 25
        prior = runs
        runs += item // 25
        if rotation:
            remaining = after_pair(clock, remaining, prior, runs)
        won = need >= 0 and runs >= need
        exhausted = rotation and remaining == 0 and used == 7
        if clock >= 4:
            i = 1955 + 7 * inning
            row = totals[min(appearance, 11)]
            row[i] += 1
            row[i+1] += capacity == 0
            row[i+2] += jumped if anchored else 0
            row[i+3] += runs // 2 - prior // 2
            row[i+4] += exhausted and state != 24 and not won
            row[i+5] += exhausted and state == 24
            row[i+6] += exhausted and state != 24 and not won and prior >= 2
        if state == 24 or won or exhausted:
            if totals.shape[1] >= 116 and inning < 4:
                if won:
                    totals[inning, 114] += 1
                elif exhausted and state != 24:
                    totals[inning, 115] += 1
            if totals.shape[1] > 9 and inning < 4:
                totals[inning, 66 + min(6, runs)] += 1
                totals[inning, 73] += runs
            return runs, cursor
    raise ValueError("Unfinished half")


@njit(cache=True)
def chase_target(deficit, previous_margin, playoff):
    """Zero skips the reply. A tied period can clinch a no-points match."""
    return max(0, deficit + int(not (playoff and previous_margin > 0)))


@njit(cache=True, nogil=True)
def games(
    trials,
    seed,
    base,
    joker,
    skip,
    theta,
    effects,
    mode,
    shoot,
    extra,
    probs,
    paired=False,
    target=2,
    available=False,
    choices=None,
    audit=False,
    attempt=False,
    rule=0,
    playoffs=None,
    pressure=None,
    skills=None,
    regulation_theta=None,
    matchups=None,
    tracking=None,
    skip_decided=False,
    inning_policy=None,
    late=None,
    finish=None,
    batter_rates=None,
    runner_odds=None,
):
    """Rule 0 archives the original path. Higher levels add order, fourth and rotation.

    Optional tracking is a compiled lookup (index, sources, cdf) and requires matchups.
    """
    np.random.seed(seed)
    scores = np.zeros((len(theta), 5))
    width = (
        124
        if pressure is not None and pressure.shape[1] >= 317
        else (120 if pressure is not None else 116)
    )
    if pressure is not None and pressure.shape[1] >= 9317:
        width = 132
    if pressure is not None and pressure.shape[1] >= 15560:
        width = 140
    if matchups is not None:
        if pressure is not None or audit != 2 or skills is None:
            raise ValueError("Matchups require the audited Reach branch")
        width = 122
    if tracking is not None:
        if matchups is None:
            raise ValueError("Runner tracking requires matchups")
        width = 133
        if matchups.shape[-1] == 39:
            width = 163
        if matchups.shape[-1] == 40:
            width = 155
    if inning_policy is not None:
        if width != 155 or choices is None or audit != 2 or rule not in (2, 4, 5, 6):
            raise ValueError("Inning policy requires the tracked FourthOpen branch")
        width = 1955 if inning_policy[2].shape[0] == 150 else 355
        if rule >= 4:
            if width != 1955:
                raise ValueError("Clock requires joker availability counters")
            width += 28
    elif rule >= 4:
        raise ValueError("Clock requires the audited branch")
    if late is not None:
        if rule != 6 or width != 1983:
            raise ValueError("Late pressure needs the repeated pair clock")
        width += 9
    if runner_odds is not None:
        if (finish is None or runner_odds.shape != (len(theta), 2, 13)
                or not np.isfinite(runner_odds).all() or np.any(runner_odds <= 0)
                or np.any(runner_odds[:, :, 12] != 1)):
            raise ValueError("Invalid runner multipliers")
    if batter_rates is not None:
        if (finish is None or batter_rates.shape != (len(theta), 2, 12, 3)
                or not np.isfinite(batter_rates).all()
                or np.any(batter_rates < 0) or np.any(batter_rates > 1)):
            raise ValueError("Invalid batter scoring grid")
    if finish is not None:
        if (width != 133 or matchups is None or rule != 0 or target != 4 or attempt
                or probs.shape[3] != 6 or not paired):
            raise ValueError("Conditional scoring requires paired TrackRun2")
        if np.any(probs[:, :, :, 3:] != -1) or np.any(matchups[:, :, 2] != 0):
            raise ValueError("Conflicting third-base intervention")
        shares, rates = finish
        if shares.shape != (4, 3, 125, 2) or rates.shape != (12, 3):
            raise ValueError("Invalid conditional scoring grid")
        if (not np.isfinite(shares).all() or np.any(shares < 0)
                or np.any(shares[:, :, :, 0] + shares[:, :, :, 1] > 1 + 1e-12)
                or not np.isfinite(rates).all() or np.any(rates > 1)
                or np.any((rates < 0) & (rates != -1))):
            raise ValueError("Invalid conditional scoring probabilities")
        width = 140
    slots = np.zeros((len(theta), 2, 12, width if audit == 2 else (9 if audit else 3)))
    for k in range(len(theta)):
        home_choices = joker if choices is None else choices[k, 0]
        away_choices = joker if choices is None else choices[k, 1]
        for rep in range(trials):
            if paired:
                # Reset only between complete match draws. A longer turn cannot
                # desynchronize random numbers in every subsequent replication.
                np.random.seed(seed + k * trials + rep)
            x = np.random.randn()
            h = effects[k, 0, 0] * x
            a = effects[k, 1, 0] * x + effects[k, 1, 1] * np.random.randn()
            gap = 0
            home_runs = away_runs = 0
            if mode[k] != 2:
                for period in range(2):
                    margin = 0
                    ph = pa = 0
                    i = 0
                    j = 0
                    for inning in range(4):
                        # Balance the opening side across paired draws. The
                        # return period reverses it. Never read the actual toss.
                        away_first = rule >= 1 and (rep + period) % 2 == 1
                        for half in range(2):
                            side = 1 - half if away_first else half
                            need = -1
                            if (skip_decided or rule >= 2) and inning == 3 and half == 1:
                                deficit = ph - pa if side else pa - ph
                                need = chase_target(
                                    deficit,
                                    -gap if side else gap,
                                    playoffs is not None and playoffs[k],
                                )
                                if need == 0:
                                    break
                                if rule < 2:
                                    # Diagnostic arm: omit an unnecessary reply
                                    # but allow every started reply to finish.
                                    need = -1
                            key = np.uint64(0)
                            if tracking is not None:
                                # Chunk invariant: equals the paired replication seed.
                                key = identity_key(
                                    seed + k * trials + rep, 8 * period + 2 * inning + half
                                )
                            runs, cursor = turn(
                                base,
                                away_choices if side else home_choices,
                                skip,
                                theta[k, side]
                                if regulation_theta is None
                                else regulation_theta[k, side],
                                j if side else i,
                                a if side else h,
                                extra,
                                probs[k, side],
                                slots[k, side],
                                target,
                                available,
                                attempt,
                                inning,
                                need,
                                rule >= 3,
                                pressure,
                                None if skills is None else skills[k, side],
                                None if matchups is None else matchups[k, side],
                                tracking,
                                key,
                                inning_policy,
                                rule if rule >= 4 else 0,
                                late,
                                finish if batter_rates is None else (finish[0], batter_rates[k, side]),
                                None if runner_odds is None else runner_odds[k, side],
                            )
                            if side:
                                j = cursor
                                pa += runs
                            else:
                                i = cursor
                                ph += runs
                            scores[k, side + 1] += runs
                    margin = ph - pa
                    if audit == 2:
                        slots[k, 0, period, 74 + min(12, ph)] += 1
                        slots[k, 1, period, 74 + min(12, pa)] += 1
                        slots[k, 0, period, 87 + int(margin > 0) - int(margin < 0) + 1] += 1
                        home_runs += ph
                        away_runs += pa
                    gap += int(margin > 0) - int(margin < 0)
                if audit == 2:
                    slots[k, 0, 0, 90 + min(23, home_runs + away_runs)] += 1
            if gap == 0 and mode[k] != 1:
                scores[k, 3] += 1
                u, _ = turn(
                    base,
                    home_choices,
                    skip,
                    theta[k, 0],
                    0,
                    h,
                    extra,
                    probs[k, 0],
                    slots[k, 0],
                    target,
                    available,
                    attempt,
                )
                v, _ = turn(
                    base,
                    away_choices,
                    skip,
                    theta[k, 1],
                    0,
                    a,
                    extra,
                    probs[k, 1],
                    slots[k, 1],
                    target,
                    available,
                    attempt,
                )
                gap = u - v
            if gap == 0:
                scores[k, 4] += 1
                gap = int(np.random.random() < shoot[k]) * 2 - 1
            scores[k, 0] += gap > 0
    return scores / trials, slots / trials
