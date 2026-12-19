import unittest

from clickcaptcha.trainer.jobs import (
    parse_compare_selection,
    parse_optional_seed_list,
    parse_seed_list,
)


class ParseCompareSelectionTest(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(
            parse_compare_selection(None, None), ("crnn,bilstm", "0,1")
        )

    def test_gru_seed(self):
        self.assertEqual(
            parse_compare_selection(" gru ", " 1 "), ("gru", "1")
        )

    def test_deduplicates_arches_and_validates(self):
        self.assertEqual(
            parse_compare_selection("gru,crnn,gru", "0,2"),
            ("gru,crnn", "0,2"),
        )
        for arches, seeds in (
            ("unknown", "0"),
            ("", "0"),
            ("gru", "x"),
            ("gru", "1,2,3,4,5"),
            ("gru", "-1"),
        ):
            with self.subTest(arches=arches, seeds=seeds):
                with self.assertRaises(ValueError):
                    parse_compare_selection(arches, seeds)


    def test_optional_seed_lists(self):
        self.assertIsNone(parse_optional_seed_list(None, "split_seeds"))
        self.assertIsNone(parse_optional_seed_list("  ", "split_seeds"))
        self.assertEqual(parse_optional_seed_list("0,1", "split_seeds"), "0,1")
        self.assertEqual(parse_seed_list(" 2 , 3 ", "init_seeds"), "2,3")
        with self.assertRaises(ValueError):
            parse_optional_seed_list("bad", "split_seeds")


if __name__ == "__main__":
    unittest.main()
