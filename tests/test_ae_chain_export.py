import unittest

from script_utils.prona_step2_ab.repair_ae_pdb import repair, render


def atom(number, chain="A"):
    return (f"ATOM      1  P    DA {chain}{number:4d}    "
            "  20.491 -15.152 -27.787  1.00  0.00           P  ")


class ChainExportTest(unittest.TestCase):
    def test_equal_residue_numbers_on_distinct_chains(self):
        pdb, n = repair([atom(2), atom(2)], ["A:DA:1:", "b:DA:1:"], [True, True])
        self.assertEqual(n, 2)
        self.assertEqual(pdb.count("TER"), 2)
        self.assertIn("DA b   1", pdb)

    def test_gap_and_legacy_negative_overflow(self):
        ids = ["Z:DA:1:", "Z:DA:2233:", "a:DA:1:"]
        pdb, n = repair([atom(2), atom(0, "B"), atom(-2232, "B")], ids, [True]*3)
        self.assertEqual(n, 2)
        self.assertEqual(pdb, render([[atom(i)] for i in range(1, 4)], ids)[0])
        for line in pdb.splitlines():
            if line.startswith("ATOM"):
                self.assertEqual(line[30:], atom(1)[30:])

    def test_ambiguous_missing_residue(self):
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            repair([atom(2)], ["A:DA:1:", "B:DA:1:"], [True, True])

    def test_missing_chain_no_fabricated_atoms(self):
        pdb, n = repair([atom(2)], ["A:DA:1:", "B:DA:1:"], [False, True])
        self.assertEqual(n, 1)
        self.assertIn("DA B   1", pdb)
        self.assertEqual(pdb.count("ATOM"), 1)
