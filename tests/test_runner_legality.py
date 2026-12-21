import json
import unittest
from itertools import combinations, product
from pathlib import Path
import numpy as np
import pandas as pd
from pesisresearch.movement_checks import (
    EXCEPTIONS,
    IMPOSSIBLE,
    REASONS,
    audit,
    pack_sources,
    prefilter,
    row_reasons,
    validate_assignment,
)

FIXTURE = Path(__file__).resolve().parents[1] / "docs" / "tasks" / "runner-legality.json"


def oracle(mask, dest, gained=0):
    """Legal zero-run tuples: ordered subsets of participants placed on occupied bases.

    Each added out needs a participant that was not retained, so too many outs leave none.
    """
    # Front to back: runners from the highest base down, then the batter.
    order = [b for b in (3, 2, 1) if mask >> (b - 1) & 1] + [4]
    bases = [b for b in (3, 2, 1) if dest >> (b - 1) & 1]
    legal = set()
    if gained > len(order) - len(bases):
        return legal
    for kept in combinations(order, len(bases)):
        row = [0, 0, 0]
        for source, base in zip(kept, bases):
            if source != 4 and source > base:
                break
            row[base - 1] = source
        else:
            legal.add(tuple(row))
    return legal


class LegalityTests(unittest.TestCase):
    def test_zero_run_enumeration(self):
        checked = 0
        for mask, dest, outs, gained in product(range(8), range(8), range(3), range(3)):
            if outs + gained > 2:
                continue
            s, item = 8 * outs + mask, 8 * (outs + gained) + dest
            legal = oracle(mask, dest, gained)
            placed = oracle(mask, dest)
            for row in product(range(5), repeat=3):
                reasons = validate_assignment(s, item, row)
                self.assertEqual(reasons == (), row in legal, (s, item, row, reasons))
                # A technical out only turns the outs failure into a review flag.
                flagged = validate_assignment(s, item, row, technical=True)
                review = row in placed and row not in legal
                self.assertEqual(flagged == (), row in legal, (s, item, row, flagged))
                self.assertEqual(flagged == ("technical_review",), review, (s, item, row))
                if review:
                    self.assertEqual(reasons, ("excess_outs",))
                checked += 1
        self.assertEqual(checked, 8 * 8 * 6 * 125)

    def test_named_rejections(self):
        reasons = [validate_assignment(3, 13, row) for row in ([4, 0, 4], [4, 0, 3], [2, 0, 1])]
        self.assertEqual(reasons[0], ("duplicate_source",))
        self.assertEqual(reasons[1], ("origin_empty",))
        self.assertEqual(reasons[2], ("backward_move", "passing"))
        self.assertEqual(len({frozenset(r) for r in reasons}), 3)
        self.assertFalse(set(reasons[0]) & set(reasons[1]))

    def test_fixture(self):
        rows = json.loads(FIXTURE.read_text())
        for row in rows:
            sources = [row["src1"], row["src2"], row["src3"]]
            self.assertEqual(validate_assignment(row["s"], row["item"], sources), (), row)
        summary = audit(pd.DataFrame(rows))
        self.assertEqual(summary["affected_rows"], 0)
        self.assertEqual(summary["valid_impossible_rows"], 0)

    def test_scoring_and_wounds(self):
        legal = [
            (4, 26, [4, 0, 0]),  # third scores, batter to first
            (7, 100, [0, 0, 0]),  # all four participants score
            (7, 53, [4, 1, 0]),  # two runs, first and batter advance one base
            (1, 1, [4, 0, 0]),  # runner leaves without an out (wound), batter to first
            (5, 26, [4, 0, 0]),  # one scores, another leaves without an out
            (20, 49, [0, 0, 0]),  # run scores on the play that ends the half
        ]
        for s, item, row in legal:
            self.assertEqual(validate_assignment(s, item, row), (), (s, item, row))
        self.assertIn("excess_runs", validate_assignment(7, 101, [4, 0, 0]))
        self.assertIn("excess_runs", validate_assignment(0, 50, [0, 0, 0]))
        self.assertIn("excess_runs", validate_assignment(0, 3, [4, 4, 0]))

    def test_terminal_and_outs(self):
        self.assertEqual(validate_assignment(17, 24, [0, 0, 0]), ())
        self.assertEqual(validate_assignment(17, 24, [1, 0, 0]), ("terminal_not_cleared",))
        self.assertEqual(
            validate_assignment(17, 24, [-1, 0, 0]), ("terminal_not_cleared", "unresolved")
        )
        self.assertEqual(validate_assignment(9, 1, [4, 0, 0]), ("outs_decrease",))
        self.assertEqual(validate_assignment(0, 1, [0, 0, 0]), ("destination_mismatch",))
        self.assertEqual(validate_assignment(0, 0, [4, 0, 0]), ("destination_mismatch",))

    def test_unresolved(self):
        self.assertEqual(validate_assignment(3, 13, [4, 0, -1]), ("unresolved",))
        self.assertEqual(validate_assignment(3, 13, [-1, 0, -1]), ("unresolved",))
        self.assertEqual(
            validate_assignment(1, 3, [-1, 4, 0]), ("no_legal_completion", "unresolved")
        )
        self.assertEqual(
            validate_assignment(0, 1, [0, -1, 0]), ("destination_mismatch", "unresolved")
        )
        self.assertEqual(validate_assignment(3, 13, [-1, 0, 3]), ("origin_empty", "unresolved"))
        self.assertNotIn("unresolved", IMPOSSIBLE)
        self.assertEqual(set(REASONS) - IMPOSSIBLE - EXCEPTIONS, {"unresolved"})
        self.assertFalse(IMPOSSIBLE & EXCEPTIONS)
        # Exceptions are judged on completions: only a kunnari batter on third makes it legal.
        self.assertEqual(validate_assignment(0, 29, [0, 0, -1]), ("needs_evidence", "unresolved"))
        self.assertEqual(validate_assignment(0, 29, [0, 0, -1], kunnari=1), ("unresolved",))
        self.assertEqual(
            validate_assignment(0, 9, [-1, 0, 0], technical=True),
            ("technical_review", "unresolved"),
        )
        self.assertEqual(validate_assignment(0, 9, [-1, 0, 0]), ("excess_outs", "unresolved"))

    def test_bounds_before_packing(self):
        for s, item, row, code in [
            (24, 1, [4, 0, 0], "state_out_of_range"),
            (-1, 1, [4, 0, 0], "state_out_of_range"),
            (0.5, 1, [4, 0, 0], "state_out_of_range"),
            (0, 125, [0, 0, 0], "item_out_of_range"),
            (0, -1, [0, 0, 0], "item_out_of_range"),
            (0, float("nan"), [0, 0, 0], "item_out_of_range"),
            (0, 1, [5, 0, 0], "source_out_of_range"),
            (0, 1, [260, 0, 0], "source_out_of_range"),  # 260 wraps to 4 in int8
            (0, 1, [float("nan"), 0, 0], "source_out_of_range"),
            (0, 1, [True, 0, 0], "source_out_of_range"),
            (0, 1, ["4", 0, 0], "source_out_of_range"),
            (0, 1, [-2, 0, 0], "source_out_of_range"),
        ]:
            self.assertEqual(validate_assignment(s, item, row), (code,), (s, item, row))
        self.assertEqual(validate_assignment(np.int64(0), 1.0, [np.int8(4), 0.0, 0]), ())
        good = pd.DataFrame(dict(src1=[4, -1], src2=[0, 1], src3=[0, 0]))
        packed = pack_sources(good)
        self.assertEqual(packed.dtype, np.int8)
        self.assertEqual(packed.tolist(), [[4, 0, 0], [-1, 1, 0]])
        with self.assertRaises(ValueError):
            pack_sources(pd.DataFrame(dict(src1=[4, 260], src2=[0, 0], src3=[0, 0])))
        with self.assertRaises(ValueError):
            pack_sources(pd.DataFrame(dict(src1=[4, np.nan], src2=[0, 0], src3=[0, 0])))

    def test_audit_counts_and_order(self):
        rows = [
            (3, 13, [4, 0, 2], True),
            (3, 13, [2, 0, 1], True),  # two reasons, one affected row
            (3, 13, [4, 0, -1], True),
            (1, 3, [-1, 4, 0], False),
            (24, 1, [4, 0, 0], False),
            (17, 24, [0, 0, 0], True),
        ]
        frame = pd.DataFrame(
            [
                dict(year=2022, game_id=i, s=s, item=t, src1=a, src2=b, src3=c, valid=v)
                for i, (s, t, (a, b, c), v) in enumerate(rows)
            ]
        )
        summary = audit(frame)
        self.assertEqual(summary["rows"], 6)
        self.assertEqual(summary["affected_rows"], 4)
        self.assertEqual(summary["impossible_rows"], 3)
        self.assertEqual(summary["unresolved_only_rows"], 1)
        self.assertEqual(summary["valid_impossible_rows"], 1)
        self.assertEqual(summary["valid_unresolved_rows"], 1)
        self.assertEqual(list(summary["reasons"]), list(REASONS))
        self.assertEqual(sum(summary["reasons"].values()), 6)
        self.assertEqual(summary["reasons"]["unresolved"], 2)
        self.assertEqual(summary["exception_rows"], 0)
        self.assertEqual(summary["evidence_columns"], [])
        self.assertIsNone(summary["evidence_conflicts"])
        self.assertEqual(summary["reasons"]["passing"], 1)
        self.assertEqual(row_reasons(frame).iloc[1], ("backward_move", "passing"))
        rng = np.random.default_rng(0)
        for _ in range(5):
            shuffled = frame.sample(frac=1, random_state=rng.integers(1 << 30))
            self.assertEqual(audit(shuffled), summary)
            self.assertEqual(audit(shuffled.reset_index(drop=True)), summary)
        self.assertEqual(audit(frame.sort_values(["src1", "item"], ascending=False)), summary)


class EvidenceTests(unittest.TestCase):
    def test_verified_kunnari(self):
        # Empty bases, batter hits a kunnari: one run and the batter stays on third.
        self.assertEqual(validate_assignment(0, 29, [0, 0, 4], kunnari=1), ())
        # Two runners on first and second: one scores, one is out, plus the kunnari run.
        self.assertEqual(validate_assignment(3, 62, [0, 0, 4], kunnari=1), ())
        # Runner from first scores alongside the kunnari batter.
        self.assertEqual(validate_assignment(1, 54, [0, 0, 4], kunnari=1), ())
        # Evidence never waives ordinary checks.
        self.assertEqual(
            validate_assignment(3, 62, [0, 4, 4], kunnari=1),
            ("destination_mismatch", "duplicate_source"),
        )
        self.assertEqual(validate_assignment(1, 31, [0, 1, 4], kunnari=1), ("passing",))

    def test_absent_evidence(self):
        # The same tuples without a verified kunnari are legal only with evidence.
        for s, item in [(0, 29), (3, 62), (1, 54)]:
            self.assertEqual(validate_assignment(s, item, [0, 0, 4]), ("needs_evidence",))
        # The evidence cannot apply when the batter is not on third or no run is credited.
        self.assertEqual(
            validate_assignment(0, 29, [0, 0, 0]), ("destination_mismatch", "excess_runs")
        )
        self.assertEqual(
            validate_assignment(4, 26, [4, 0, 0], kunnari=1), ("kunnari_inconsistent",)
        )
        self.assertEqual(validate_assignment(2, 4, [0, 0, 4], kunnari=1), ("kunnari_inconsistent",))
        self.assertEqual(
            validate_assignment(17, 49, [0, 0, 0], kunnari=1), ("kunnari_inconsistent",)
        )

    def test_unsupported_excess_run(self):
        # Two runs from empty bases: even a kunnari supports only one.
        self.assertEqual(validate_assignment(0, 54, [0, 0, 4], kunnari=1), ("excess_runs",))
        self.assertEqual(validate_assignment(0, 54, [0, 0, 4]), ("excess_runs",))
        # Kunnari and the out-making runner from first leave no participant for a second out.
        self.assertEqual(validate_assignment(1, 70, [0, 0, 4], kunnari=1), ("excess_outs",))

    def test_technical_out(self):
        self.assertEqual(validate_assignment(0, 9, [4, 0, 0]), ("excess_outs",))
        self.assertEqual(
            validate_assignment(0, 9, [4, 0, 0], technical=True), ("technical_review",)
        )
        # An ordinary out by a departing runner needs no exception.
        self.assertEqual(validate_assignment(1, 9, [4, 0, 0]), ())
        self.assertEqual(validate_assignment(1, 9, [4, 0, 0], technical=True), ())
        # A technical flag does not cover runs.
        self.assertEqual(validate_assignment(0, 62, [0, 0, 4], 1, True), ("excess_runs",))
        self.assertEqual(
            validate_assignment(0, 37, [0, 0, 4], technical=True),
            ("needs_evidence", "technical_review"),
        )

    def test_terminal_unchanged(self):
        self.assertEqual(validate_assignment(7, 99, [0, 0, 0]), ())
        self.assertEqual(validate_assignment(3, 124, [0, 0, 0]), ("excess_runs",))
        self.assertEqual(validate_assignment(0, 24, [0, 0, 0], technical=True), ())
        self.assertEqual(validate_assignment(0, 24, [0, 0, 4], 0, True), ("terminal_not_cleared",))

    def test_evidence_bounds(self):
        for kunnari, technical in [(2, False), (-1, False), (0.5, False), (0, 2), (0, "yes")]:
            self.assertEqual(
                validate_assignment(0, 29, [0, 0, 4], kunnari, technical),
                ("evidence_out_of_range",),
            )
        self.assertEqual(validate_assignment(0, 29, [0, 0, 4], np.int8(1), np.bool_(False)), ())
        self.assertEqual(validate_assignment(0, 29, [0, 0, 4], 1.0, 0), ())

    def frame(self):
        rows = [
            # s, item, sources, kunnari, technical, evidence, valid, #1 reason
            (0, 29, [0, 0, 4], 1, False, "kunnari", True, "ok"),
            (0, 29, [0, 0, 4], 0, False, "unaligned", True, "ok"),
            (0, 29, [0, 0, 4], 0, False, "contradicted", True, "ok"),
            (0, 9, [4, 0, 0], 0, True, "none", True, "ok"),
            (1, 9, [4, 0, 0], 0, False, "none", True, "ok"),
            (0, 54, [0, 0, 4], 1, False, "kunnari", True, "ok"),
            # Excluded by #1, sources masked.
            (0, 29, [-1, -1, -1], 1, False, "kunnari", False, "runs_exceed_departures"),
            (3, 62, [-1, -1, -1], 0, False, "unaligned", False, "kunnari_unverified"),
            (0, 9, [-1, -1, -1], 0, True, "none", False, "technical_out"),
            (0, 54, [-1, -1, -1], 1, False, "kunnari", False, "runs_exceed_departures"),
            (1, 1, [-1, -1, -1], 0, False, "none", False, "unknown_runner"),
            (0, 1, [4, 0, 0], 0, False, "none", False, "censored"),
        ]
        return pd.DataFrame(
            [
                dict(
                    game_id=i, s=s, item=item, src1=a, src2=b, src3=c, kunnari=k, technical=x,
                    evidence=e, marker=e != "none", valid=v, reason=r,
                )
                for i, (s, item, (a, b, c), k, x, e, v, r) in enumerate(rows)
            ]
        )

    def test_frame_evidence(self):
        frame = self.frame()
        accepted = frame[frame.valid]
        summary = audit(accepted)
        self.assertEqual(summary["rows"], 6)
        self.assertEqual(summary["affected_rows"], 4)
        self.assertEqual(summary["impossible_rows"], 1)
        self.assertEqual(summary["exception_rows"], 3)
        self.assertEqual(summary["valid_exception_rows"], 3)
        self.assertEqual(summary["evidence_conflicts"], 0)
        by = summary["accounting_by_evidence"]
        # Absent and contradictory evidence are reported apart.
        self.assertEqual(by["needs_evidence"], {"contradicted": 1, "unaligned": 1})
        self.assertEqual(by["technical_review"], {"none": 1})
        self.assertEqual(by["excess_runs"], {"kunnari": 1})
        # Without evidence columns every kunnari row needs evidence.
        bare = audit(accepted.drop(columns=["kunnari", "technical", "evidence", "marker"]))
        self.assertEqual(bare["reasons"]["needs_evidence"], 3)
        self.assertEqual(bare["reasons"]["excess_outs"], 1)
        self.assertEqual(bare["accounting_by_evidence"]["needs_evidence"], {"missing": 3})
        self.assertIsNone(bare["evidence_conflicts"])
        # Missing values mean no evidence.
        gaps = accepted.astype({"kunnari": float, "technical": object})
        gaps.loc[gaps.index[0], "kunnari"] = np.nan
        gaps.loc[gaps.index[3], "technical"] = None
        self.assertEqual(row_reasons(gaps).iloc[0], ("needs_evidence",))
        self.assertEqual(row_reasons(gaps).iloc[3], ("excess_outs",))
        broken = accepted.assign(evidence=["kunnari", "kunnari", "none", "none", "none", "x"])
        self.assertEqual(audit(broken)["evidence_conflicts"], 3)

    def test_prefilter(self):
        frame = self.frame()
        report = prefilter(frame)
        self.assertEqual((report["rows"], report["accepted"], report["excluded"]), (12, 6, 6))
        self.assertEqual(report["excluded_masked"], 5)
        self.assertEqual(report["accepted_audit"], audit(frame[frame.valid]))
        self.assertEqual(
            report["excluded_verdicts"],
            dict(
                accept=1, feasible=2, needs_evidence=1, technical_review=1,
                kunnari_inconsistent=0, impossible=1,
            ),
        )
        groups = {(g["reason"], g["evidence"]): g for g in report["excluded_groups"]}
        # A verified kunnari excluded for runs: this checker would accept it.
        self.assertEqual(groups["runs_exceed_departures", "kunnari"]["feasible"], 1)
        self.assertEqual(groups["runs_exceed_departures", "kunnari"]["impossible"], 1)
        runs = groups["runs_exceed_departures", "kunnari"]
        self.assertEqual(runs["potential_false_exclusions"], 1)
        self.assertEqual(groups["kunnari_unverified", "unaligned"]["needs_evidence"], 1)
        self.assertEqual(groups["technical_out", "none"]["technical_review"], 1)
        # Unknown identities are not accounting claims, so feasibility is no false exclusion.
        self.assertEqual(groups["unknown_runner", "none"]["feasible"], 1)
        self.assertEqual(groups["unknown_runner", "none"]["potential_false_exclusions"], 0)
        # Unmasked sources that pass every check are potential false exclusions whatever the reason.
        self.assertEqual(groups["censored", "none"]["accept"], 1)
        self.assertEqual(report["potential_false_exclusions"], 2)
        self.assertEqual(sum(g["rows"] for g in report["excluded_groups"]), 6)
        json.dumps(report)
        shuffled = frame.sample(frac=1, random_state=1).reset_index(drop=True)
        self.assertEqual(prefilter(shuffled), report)


if __name__ == "__main__":
    unittest.main()
