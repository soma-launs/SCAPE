import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from research.check_inputs import check_study
from research.observer_v3_study.score3 import paired


class ReproductionTests(unittest.TestCase):
    def test_missing_session_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            (data / "worlds.json").write_text('{"t01": {}}', encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, r"t01_OBS/run\.json"):
                check_study(data, ("OBS",), 1, 1)

    def test_small_sign_flip_probability_keeps_precision(self):
        stats = paired([Fraction(1)] * 23, [Fraction(0)] * 23)
        self.assertEqual(stats["sign_flip_p"], 2 / 2**23)
