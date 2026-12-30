import unittest

from experiments import workflow as w, slot_check
import publish


class SlotCheckTests(unittest.TestCase):
    def setUp(self):
        old = w.load_table(w.SLOT_ARCHIVE, w.SCHEMAS["residual"]["comparison.csv"])
        refs = {value:key for key,value in w.SLOT_REFS.items()}
        self.rows = []
        for method in ("residual","fisher"):
            for row in old:
                if row["year"].startswith("role_"):
                    continue
                values = {k:v for k,v in row.items() if k not in ("metric","strength","adjusted")}
                self.rows.append(dict(values, method=method, reference=refs[row["reference"]]))

    def test_primary(self):
        primary = w.validate_slot(self.rows)
        self.assertEqual(primary["n"], "93636")
        self.assertEqual(publish.registry_row("id","slot",primary)[8:10], ["",""])
        self.assertEqual(list(w.SCHEMAS["slot"]), ["comparison.csv"])

    def test_fail_closed(self):
        for key, value in (("plus","0.1"), ("lo","nan"), ("hi","-1"),
                           ("reference","player"), ("games","1"), ("brier_plus","0.2")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                w.validate_slot([{**self.rows[0],key:value}]+self.rows[1:])
        for rows in (self.rows[:-1],self.rows+self.rows[:1]):
            with self.assertRaises(ValueError):
                w.validate_slot(rows)

    def test_event_alignment(self):
        try:
            path = w.slot_module()
        except ValueError:
            self.skipTest("Requires pinned #36 worktree")
        self.assertTrue(path.is_file())
        panel, predictions = slot_check.smoke(slot_check.reference())
        slot_check.compare_events(panel,predictions.iloc[::-1])
        predictions.loc[predictions.index[0],"residual"] += .001
        with self.assertRaises(AssertionError):
            slot_check.compare_events(panel,predictions)
