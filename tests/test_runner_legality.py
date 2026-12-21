import json
import unittest
from itertools import combinations, product
from pathlib import Path
import numpy as np
import pandas as pd
from pesisresearch.movement_checks import (
    IMPOSSIBLE,
    REASONS,
    audit,
    pack_sources,
    row_reasons,
    validate_assignment,
)

FIXTURE = Path(__file__).resolve().parents[1] / "docs" / "tasks" / "runner-legality.json"


def oracle(mask, dest):
    """Legal zero-run tuples: ordered subsets of participants placed on occupied bases."""
    # Front to back: runners from the highest base down, then the batter.
    order = [b for b in (3, 2, 1) if mask >> (b - 1) & 1] + [4]
    bases = [b for b in (3, 2, 1) if dest >> (b - 1) & 1]
    legal = set()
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
            legal = oracle(mask, dest)
            for row in product(range(5), repeat=3):
                reasons = validate_assignment(s, item, row)
                self.assertEqual(reasons == (), row in legal, (s, item, row, reasons))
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
        self.assertIn("too_many_participants", validate_assignment(7, 101, [4, 0, 0]))
        self.assertIn("too_many_participants", validate_assignment(0, 50, [0, 0, 0]))
        self.assertIn("too_many_participants", validate_assignment(0, 3, [4, 4, 0]))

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
        self.assertEqual(set(REASONS) - IMPOSSIBLE, {"unresolved"})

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
        self.assertEqual(summary["reasons"]["passing"], 1)
        self.assertEqual(row_reasons(frame).iloc[1], ("backward_move", "passing"))
        rng = np.random.default_rng(0)
        for _ in range(5):
            shuffled = frame.sample(frac=1, random_state=rng.integers(1 << 30))
            self.assertEqual(audit(shuffled), summary)
            self.assertEqual(audit(shuffled.reset_index(drop=True)), summary)
        self.assertEqual(audit(frame.sort_values(["src1", "item"], ascending=False)), summary)


if __name__ == "__main__":
    unittest.main()
