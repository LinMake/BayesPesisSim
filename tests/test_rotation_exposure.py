import unittest

import numpy as np
import pandas as pd

from pesisresearch.rotation_exposure import trace, summarize, compare, COMPONENTS, PRECEDENCE


def half(slots, runs=None, made=None, end="", source="observed", draw=0, game=1, period=0,
         inning=0, turn=0, mask=None, skip=None, year=2025):
    n = len(slots)
    runs = runs or [0] * n
    made = made or [0] * n
    outs = list(np.cumsum([0] + made[:-1]))
    mask = mask or [0] * n
    d = pd.DataFrame(dict(source=source, draw=draw, game_id=game, period=period, inning=inning,
                          turn=turn, appearance=range(1, n + 1), year=year, slot=slots,
                          runs=runs, made=made, outs=outs))
    d["s"] = 8 * d.outs + np.array(mask)
    d["end"] = [""] * (n - 1) + [end]
    if skip is not None:
        d["skip"] = skip
    return d


def three_outs(slots, at):
    """A scoreless half with outs on the given appearance numbers, the last one the third."""
    return dict(slots=slots, made=[int(k + 1 in at) for k in range(len(slots))])


class TraceTests(unittest.TestCase):
    def test_clean_rotation_reaches_exhaustion(self):
        t = trace(half(list(range(1, 13)), end="rotation_candidate"))
        self.assertEqual(t.left.tolist(), list(range(12, 0, -1)))
        self.assertEqual(t.joker_only.sum(), 3)
        self.assertEqual(t.joker_only.tolist()[-3:], [1, 1, 1])
        self.assertEqual(t.capacity.iloc[-1], 0)
        self.assertEqual(t.ending.tolist(), ["continue"] * 11 + ["exhaustion"])
        self.assertTrue(t.offset_unknown.iloc[0])
        self.assertEqual(t.end_note.iloc[-1], "")

    def test_skip_across_joker(self):
        t = trace(half([8, 10, 2]))
        self.assertEqual(t.gap.tolist(), [0, 0, 2])
        self.assertEqual(t.skipped.iloc[2], (9, 1))
        self.assertEqual(t.skip_status.tolist(), ["unknown_offset", "none", "inferred"])
        self.assertEqual(t.left.tolist(), [12, 11, 8])
        self.assertEqual(t.cursor.tolist(), [-1, 8, 8])

    def test_pair_on_last_joker_resets_regulars_only(self):
        t = trace(half(list(range(1, 13)) + [1], runs=[0] * 11 + [2, 0]))
        last_joker, nxt = t.iloc[11], t.iloc[12]
        self.assertTrue(last_joker.pair_extension and last_joker.reset)
        self.assertFalse(last_joker.exhaustion)
        self.assertEqual(last_joker.capacity, 9)
        self.assertEqual((nxt.regular, nxt.unused, nxt.left, nxt.prior), (9, 0, 9, 2))
        self.assertEqual(nxt.used, 7)
        self.assertEqual(t.ending.iloc[11], "continue")

    def test_simultaneous_third_out_and_exhaustion(self):
        slots = list(range(1, 13))
        made = [0] * 9 + [1, 1, 1]
        t = trace(half(slots, made=made, end="three_outs"))
        last = t.iloc[-1]
        self.assertTrue(last.third_out and last.exhaustion)
        self.assertEqual(last.ending, "third_out")
        # A pair on a third out still flags the overlapping extension.
        t = trace(half([1, 2], runs=[0, 2], made=[2, 1], end="three_outs"))
        self.assertTrue(t.third_out.iloc[-1] and t.reset.iloc[-1])
        self.assertEqual(t.ending.iloc[-1], "third_out")

    def test_terminal_code_alone_is_not_a_third_out(self):
        t = trace(half([1, 2], made=[1, 0], end="three_outs"))
        self.assertFalse(t.third_out.iloc[-1])
        self.assertEqual(t.ending.iloc[-1], "unresolved")
        self.assertEqual(t.end_note.iloc[-1], "code_without_third")
        # end on a non-final row is ignored
        d = half([1, 2, 3])
        d.loc[0, "end"] = "winning_turn"
        self.assertEqual(trace(d).ending.tolist(), ["continue", "continue", "unresolved"])

    def test_repeated_joker_quarantines_suffix(self):
        t = trace(half([10, 1, 10, 2], runs=[0, 2, 0, 0]))
        self.assertEqual(t.contradiction.tolist(), ["", "", "repeat_joker", ""])
        self.assertEqual(t.quarantined.tolist(), [False, False, True, True])
        self.assertEqual(t.ending.iloc[1], "quarantined")
        self.assertEqual(t.next_left.iloc[1], 0)
        # Joker usage survives the pair reset.
        self.assertEqual(t.used.iloc[2], 1)

    def test_occupied_base_gap(self):
        t = trace(half([1, 4], mask=[4, 1]))
        self.assertEqual(t.gap.iloc[1], 2)
        self.assertTrue(t.occupied_gap.iloc[1])
        self.assertFalse(t.quarantined.any())
        self.assertFalse(trace(half([1, 4], mask=[4, 0])).occupied_gap.any())

    def test_skip_annotations(self):
        t = trace(half([1, 4], skip=[np.nan, 2]))
        self.assertEqual(t.skip_status.iloc[1], "confirmed")
        t = trace(half([1, 4, 5], skip=[np.nan, 1, np.nan]))
        self.assertEqual(t.skip_status.iloc[1], "conflict")
        self.assertEqual(t.contradiction.iloc[1], "skip_conflict")
        self.assertEqual(t.quarantined.tolist(), [False, True, True])
        t = trace(half([1, 10], skip=[np.nan, 1]))
        self.assertEqual(t.contradiction.iloc[1], "skip_conflict")
        # Opening offsets cannot be verified or contradicted.
        t = trace(half([4, 5], skip=[3, 0]))
        self.assertEqual(t.skip_status.tolist(), ["unknown_offset", "none"])
        self.assertFalse(t.quarantined.any())

    def test_nullable_skip_markers(self):
        # Review: an Int64 skip column holding pd.NA raised converting to NumPy float.
        d = half([1], made=[3], end="three_outs")
        d["skip"] = pd.array([pd.NA], dtype="Int64")
        t = trace(d)
        self.assertEqual(t.skip_status.tolist(), ["unknown_offset"])
        self.assertTrue(t.offset_unknown.iloc[0] and np.isnan(t.skip.iloc[0]))
        self.assertFalse(t.quarantined.any())
        # Missing markers keep inferred/unknown semantics; given ones still confirm or conflict.
        d = half([1, 4, 6], made=[0, 0, 3], end="three_outs")
        d["skip"] = pd.array([pd.NA, pd.NA, 1], dtype="Int64")
        t = trace(d)
        self.assertEqual(t.skip_status.tolist(), ["unknown_offset", "inferred", "confirmed"])
        d["skip"] = pd.array([pd.NA, 2, 0], dtype="Int64")
        self.assertEqual(trace(d).skip_status.tolist(), ["unknown_offset", "confirmed", "conflict"])
        d["skip"] = pd.Series([pd.NA, 2, None], dtype=object)
        self.assertEqual(trace(d).skip_status.tolist(), ["unknown_offset", "confirmed", "inferred"])
        d["skip"] = pd.array([pd.NA, 9, pd.NA], dtype="Int64")
        with self.assertRaises(ValueError):
            trace(d)

    def test_play_after_third_out_and_regular_overrun(self):
        d = half([1, 2, 3], made=[0, 3, 0])
        d.loc[2, ["outs", "s"]] = [0, 0]
        t = trace(d)
        self.assertEqual(t.ending.iloc[1], "third_out")
        self.assertEqual(t.contradiction.iloc[2], "after_third")
        t = trace(half(list(range(1, 10)) + [1]))
        self.assertEqual(t.contradiction.iloc[-1], "overrun")
        d = half([1, 2, 3])
        d.loc[2, ["outs", "s"]] = [1, 8]
        self.assertEqual(trace(d).contradiction.iloc[2], "outs")

    def test_chase_ending(self):
        t = trace(half([1, 2, 3], runs=[0, 0, 1], made=[1, 0, 0], end="winning_turn",
                       inning=3, turn=1, period=1))
        self.assertTrue(t.winning_turn.iloc[-1])
        self.assertEqual(t.ending.iloc[-1], "winning_turn")
        self.assertFalse(t.unresolved.any())

    def test_draw_order_and_input_order(self):
        a = half([1, 2, 3, 4], made=[1, 1, 0, 1], source="Model", draw=0)
        b = half([5, 9, 3], made=[0, 1, 0], source="Model", draw=1)
        o = half([1, 3, 4], made=[1, 1, 1])
        d = pd.concat([a, b, o], ignore_index=True)
        shuffled = d.sample(frac=1, random_state=3).reset_index(drop=True)
        before = shuffled.copy()
        t1 = trace(d)
        t2 = trace(shuffled)
        pd.testing.assert_frame_equal(shuffled, before)
        np.testing.assert_array_equal(t2.slot.to_numpy(), shuffled.slot.to_numpy())
        key = ["source", "draw", "game_id", "period", "inning", "turn", "appearance"]
        pd.testing.assert_frame_equal(t1.sort_values(key).reset_index(drop=True),
                                      t2.sort_values(key).reset_index(drop=True))
        # Draw 1 starts its own clock: its first regular has an unknown offset.
        self.assertTrue(t1[(t1.source == "Model") & (t1.draw == 1)].offset_unknown.iloc[0])
        self.assertEqual(t1[(t1.draw == 1)].left.iloc[0], 12)

    def test_no_future_rows_in_pre_turn_counters(self):
        slots = [3, 10, 6, 7, 11, 1, 2, 12, 4]
        runs = [0, 1, 1, 0, 0, 2, 0, 0, 0]
        made = [0, 1, 0, 0, 1, 0, 0, 0, 1]
        full = trace(half(slots, runs=runs, made=made, end="three_outs"))
        pre = ["cursor", "regular", "used", "unused", "prior", "gap", "left", "joker_only"]
        for k in range(1, len(slots)):
            part = trace(half(slots[:k], runs=runs[:k], made=made[:k], end="three_outs"))
            pd.testing.assert_frame_equal(part[pre], full[pre].iloc[:k])

    def test_malformed_inputs(self):
        good = half([1, 2, 3])
        cases = []
        d = good.copy(); d.loc[2, "appearance"] = 4; cases.append(d)
        cases.append(pd.concat([good, good.iloc[[1]]]))
        d = good.copy(); d.loc[1, "s"] = 9; cases.append(d)
        d = good.copy(); d["draw"] = 1; cases.append(d)
        d = good.copy(); d.loc[0, "slot"] = 13; cases.append(d)
        d = good.copy(); d.loc[2, "year"] = 2024; cases.append(d)
        d = good.copy(); d.loc[0, "runs"] = np.nan; cases.append(d)
        d = good.copy(); d.loc[0, "slot"] = 1.5; cases.append(d)
        cases.append(good.drop(columns="end"))
        d = good.copy(); d["skip"] = [np.nan, 9, np.nan]; cases.append(d)
        for d in cases:
            with self.assertRaises(ValueError):
                trace(d)


class SummaryTests(unittest.TestCase):
    def sample(self):
        return pd.concat([
            half(list(range(1, 13)), end="rotation_candidate"),
            half([8, 10, 2, 5], made=[1, 1, 0, 1], game=2, end="three_outs"),
            half(list(range(1, 13)) + [1, 3], runs=[0] * 11 + [2, 0, 0], made=[0] * 13 + [3],
                 game=3, end="three_outs"),
            half([10, 1, 10, 2], runs=[0, 2, 0, 0], game=4),
            half([10, 10], game=5),
            half([1, 2], runs=[0, 1], end="winning_turn", game=6, inning=3, turn=1, period=1),
        ], ignore_index=True)

    def test_flow_balance(self):
        exposure, flows, exclusions = summarize(trace(self.sample()))
        e = exposure.set_index(["source", "year", "inning", "depth"])
        self.assertEqual(len(exposure), 2 * 12)
        self.assertTrue(e.entries.eq(e.turns).all())
        exits = ["step", "jump", "reset"] + PRECEDENCE
        self.assertTrue(e[exits].sum(axis=1).eq(e.turns).all())
        # Inflows and outflows match at every depth, and each half ends once.
        f = flows
        into = f[f.to_depth > 0].groupby(["inning", "to_depth"]).turns.sum()
        out = f[f.from_depth < 13].groupby(["inning", "from_depth"]).turns.sum()
        into.index.names = out.index.names = ["inning", "depth"]
        pd.testing.assert_series_equal(into.sort_index(), out.sort_index(), check_names=False)
        ends = f[f.kind.isin(PRECEDENCE)].groupby("inning").turns.sum()
        self.assertEqual(ends.tolist(), [5, 1])
        self.assertEqual(f[(f.from_depth == 13) & (f.kind == "quarantined")].turns.sum(), 0)
        z = e.loc[("observed", 2025, 0)]
        self.assertEqual(z.started.iloc[0], 5)
        self.assertEqual(z.loc[1, "exhaustion"], 1)
        self.assertEqual(z.loc[9, "revisits"], 1)
        self.assertEqual(z.loc[9, "first"], 2)
        self.assertEqual(z.loc[1, "joker_only"], 2)
        self.assertEqual(z.loc[12, "halves"], 5)
        self.assertEqual(z.loc[9, "bypassed"], 1)  # [8,10,2]: 11 -> 8
        self.assertTrue(np.isnan(e.loc[("observed", 2025, 3, 5), "out_rate"]))
        self.assertAlmostEqual(z.loc[12, "turns_per100"], 100)
        r = exclusions.set_index(["inning", "reason"])
        self.assertEqual(r.loc[(0, "repeat_joker"), "rows"], 2)
        self.assertEqual(r.loc[(0, "quarantined"), "halves"], 2)
        self.assertEqual(r.loc[(0, "skip_inferred"), "positions"], 2 + 2 + 1)

    def test_fully_quarantined_half_is_censored_at_start(self):
        t = trace(half([10, 1], skip=[1, np.nan]))
        exposure, flows, exclusions = summarize(t)
        self.assertEqual(flows.loc[flows.from_depth == 13, "kind"].tolist(), ["quarantined"])
        self.assertEqual(exposure.turns.sum(), 0)
        self.assertEqual(exposure.started.iloc[0], 1)
        self.assertIn("fully_quarantined", set(exclusions.reason))

    def test_draw_weighting_is_explicit(self):
        d = pd.concat([half([1, 2, 3], made=[1, 1, 1], source="M", draw=k) for k in (4, 7)]
                      + [half([1, 2, 3], made=[1, 1, 1])], ignore_index=True)
        e = summarize(trace(d))[0].set_index(["source", "depth"])
        self.assertEqual(e.loc[("M", 12), "turns"], 2)
        self.assertEqual(e.loc[("M", 12), "draws"], 2)
        self.assertEqual(e.loc[("M", 12), "weight"], .5)
        self.assertEqual(e.loc[("M", 12), "turns_per100"], 100)


class CompareTests(unittest.TestCase):
    def test_earlier_out_versus_jump(self):
        observed = half(**three_outs(list(range(1, 10)), {3, 6, 9}), end="three_outs")
        early = half(**three_outs(list(range(1, 7)), {2, 4, 6}), source="Early", end="three_outs")
        jump = half(**three_outs([1, 2, 3, 9], {2, 3, 4}), source="Jump", end="three_outs")
        contrast, omissions = compare(trace(pd.concat([observed, early, jump])))
        self.assertTrue(omissions.empty)
        c = contrast.set_index(["source", "inning", "depth"])
        np.testing.assert_allclose(c.residual, 0, atol=1e-12)
        self.assertEqual(c.loc[("Early", 0, 5), "delta"], -100)
        self.assertEqual(c.loc[("Early", 0, 5), "third_out"], -100)
        self.assertEqual(c.loc[("Early", 0, 5), "jump"], 0)
        self.assertEqual(c.loc[("Jump", 0, 7), "delta"], -100)
        self.assertEqual(c.loc[("Jump", 0, 7), "jump"], -100)
        self.assertEqual(c.loc[("Jump", 0, 7), "third_out"], 0)
        # Observed ends at four left; Jump ends there too; Early earlier.
        self.assertEqual(c.loc[("Jump", 0, 4), "delta"], 0)
        self.assertEqual(c.loc[("Early", 0, 4), "delta"], -100)

    def test_missing_reply_in_inning_four(self):
        keep = dict(made=[1, 1, 1], end="three_outs", inning=3, period=1)
        rows = [half([1, 2, 3], turn=0, **keep), half([1, 2, 3], turn=1, **keep)]
        for k in (0, 1):
            rows.append(half([1, 2, 3], turn=0, source="M", draw=k, **keep))
        rows.append(half([1, 2, 3], turn=1, source="M", draw=1, **keep))
        rows.append(half([1, 2], made=[1, 2], game=9, source="M", draw=0, end="three_outs"))
        contrast, omissions = compare(trace(pd.concat(rows, ignore_index=True)))
        self.assertEqual(omissions[["source", "draw", "inning", "turn", "status"]].values.tolist(),
                         [["M", 0, 3, 1, "missing"]])
        c = contrast.set_index(["inning", "depth"])
        self.assertEqual(c.loc[(3, 12), "started"], -25)
        self.assertEqual(c.loc[(3, 12), "delta"], -25)
        self.assertEqual(c.fixtures.iloc[0], 1)
        self.assertEqual(c.unmatched_fixtures.iloc[0], 1)
        self.assertEqual(list(contrast.columns[6:6 + len(COMPONENTS)]), COMPONENTS)

    def test_pair_reset_restores_exposure(self):
        observed = half(**three_outs(list(range(1, 8)), {5, 6, 7}), end="three_outs")
        observed.loc[3, "runs"] = 2
        model = half(**three_outs(list(range(1, 8)), {5, 6, 7}), source="M", end="three_outs")
        c = compare(trace(pd.concat([observed, model])))[0].set_index("depth")
        # Observed scores a pair at nine left and re-enters 12-10; M does not.
        self.assertEqual(c.loc[11, "delta"], -100)
        self.assertEqual(c.loc[11, "reset_up"] + c.loc[11, "reset_land"], -100)
        self.assertEqual(c.loc[9, "delta"], 0)
        self.assertEqual(c.loc[9, "reset_up"], -100)
        self.assertEqual(c.loc[9, "third_out"], 100)
        np.testing.assert_allclose(c.residual, 0, atol=1e-12)


    def test_no_matched_fixture_is_a_clear_error(self):
        # Review: observed game 1 and simulated game 2 raised KeyError('observed').
        d = pd.concat([half([1], made=[3], end="three_outs"),
                       half([1], made=[3], end="three_outs", source="M", game=2)])
        with self.assertRaisesRegex(ValueError, "No matched fixtures"):
            compare(trace(d))

    def test_simulated_only_stratum_is_excluded_not_zero(self):
        # Review: an inning only the simulation plays has no reference denominator.
        d = pd.concat([half([1], made=[3], end="three_outs"),
                       half([1], made=[3], end="three_outs", source="M"),
                       half([1], made=[3], end="three_outs", source="M", inning=1)])
        contrast, omissions = compare(trace(d))
        self.assertEqual(sorted(set(contrast.inning)), [0])
        self.assertEqual(len(contrast), 12)
        self.assertFalse(contrast.drop(columns="source").isna().any().any())
        np.testing.assert_allclose(contrast.residual, 0, atol=1e-12)
        # The extra half is kept and flagged as having no reference stratum.
        self.assertEqual(omissions[["source", "inning", "status", "referenced"]].values.tolist(),
                         [["M", 1, "extra", False]])
        # Downstream sums cannot report the undefined stratum as a zero difference.
        by_inning = contrast.groupby("inning").delta.sum()
        self.assertNotIn(1, by_inning.index)
        self.assertEqual(by_inning.loc[0], 0)
        with self.assertRaises(KeyError):
            contrast.set_index(["source", "inning", "depth"]).loc[("M", 1, 12)]

    def test_extra_half_in_a_referenced_stratum(self):
        # An extra half inside a stratum the reference plays is still compared.
        d = pd.concat([half([1], made=[3], end="three_outs"),
                       half([1], made=[3], end="three_outs", source="M"),
                       half([1], made=[3], end="three_outs", source="M", turn=1)])
        contrast, omissions = compare(trace(d))
        self.assertEqual(omissions[["turn", "status", "referenced"]].values.tolist(),
                         [[1, "extra", True]])
        c = contrast.set_index("depth")
        self.assertEqual(c.loc[12, "delta"], 100)
        self.assertEqual(c.loc[12, "started"], 100)
        np.testing.assert_allclose(c.residual, 0, atol=1e-12)


    def test_entire_source_without_referenced_starts(self):
        d = pd.concat([half([1], made=[3], end="three_outs"),
                       half([1], made=[3], end="three_outs", source="M", inning=1)])
        c, omissions = compare(trace(d))
        self.assertEqual(len(c), 12)
        self.assertEqual(set(c.inning), {0})
        self.assertEqual(c.loc[c.depth.eq(12), "value"].item(), 0)
        self.assertEqual(c.loc[c.depth.eq(12), "delta"].item(), -100)
        self.assertEqual(c.loc[c.depth.eq(12), "started"].item(), -100)
        np.testing.assert_allclose(c.residual, 0)
        self.assertEqual(omissions[["source", "inning", "status", "referenced"]].values.tolist(),
                         [["M", 0, "missing", True], ["M", 1, "extra", False]])

    def test_half_level_turn_period_year_comparison(self):
        rows = [half([1], made=[3], inning=3, period=1, turn=0),
                half([1], made=[3], inning=3, period=1, turn=1)]
        for draw in (0, 1):
            rows.append(half([1], made=[3], inning=3, period=1, turn=0, source="M", draw=draw))
        rows.append(half([1], made=[3], inning=3, period=1, turn=1, source="M", draw=1))
        c, omissions = compare(trace(pd.concat(rows)),
                               by=("year", "period", "inning", "turn"))
        self.assertEqual(len(c), 24)
        depth12 = c[c.depth.eq(12)].set_index("turn")
        self.assertEqual(depth12.loc[0, "delta"], 0)
        self.assertEqual(depth12.loc[1, "delta"], -50)
        self.assertEqual(depth12.loc[1, "started"], -50)
        np.testing.assert_allclose(c.residual, 0)
        self.assertEqual(omissions.status.tolist(), ["missing"])

    def test_appearance_level_fields_cannot_partition_halves(self):
        t = trace(pd.concat([half([1], made=[3]), half([1], made=[3], source="M")]))
        for by in (("inning", "outs"), ("inning", "prior"), ("inning", "inning"), ()):
            with self.subTest(by=by), self.assertRaisesRegex(ValueError, "half-level"):
                compare(t, by=by)
        pd.testing.assert_frame_equal(compare(t, by="inning")[0], compare(t)[0])

    def test_matched_fixture_year_disagreement_raises(self):
        t = trace(pd.concat([half([1], made=[3], year=2025),
                             half([1], made=[3], year=2026, source="M")]))
        with self.assertRaisesRegex(ValueError, "fixture years disagree"):
            compare(t, by=("year", "inning"))


if __name__ == "__main__":
    unittest.main()
