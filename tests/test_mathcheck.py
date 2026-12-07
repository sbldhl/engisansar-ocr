import unittest

from worker.mathcheck import find_math_flags, looks_mathematical, reasons_for


class MathCheck(unittest.TestCase):
    def test_clean_equations_and_plain_text_are_not_flagged(self):
        for line in ["Q = A V", "σ = P / A = 50 × 10^3 / 0.002", "Define the term hydraulic jump.", "Q = 0.35 m3/s"]:
            self.assertEqual(reasons_for(line), [], line)

    def test_each_kind_of_damage_is_named(self):
        cases = {
            "τ = (F / A": "brackets do not match",
            "x = 2 + (3 ]": "brackets do not match",
            "V = A1 V1 =": "ends with an operator",
            "= 5 x 10": "starts with an operator",
            "A = pi r^": "superscript or subscript has no content",
            "Q = l0 L/s": "look-alike",
            "L = 3 . 5 m": "decimal point",
            "E = m c�": "unreadable",
        }
        for line, needle in cases.items():
            self.assertTrue(any(needle in r for r in reasons_for(line)), f"{line!r}: {reasons_for(line)}")

    def test_low_page_confidence_only_matters_for_mathematical_lines(self):
        self.assertTrue(any("confident" in r for r in reasons_for("Q = A V", 60.0)))
        self.assertEqual(reasons_for("Explain the term.", 60.0), [])
        self.assertEqual(reasons_for("Q = A V", 90.0), [])

    def test_only_uncertain_lines_are_returned_with_original_text_and_nothing_is_changed(self):
        lines = ["1. Find the flow.", "Q = l0 L/s", "(a) Define head loss.", "h = f L V^2 / (2 g D"]
        before = list(lines)
        flags = find_math_flags(lines)
        self.assertEqual(lines, before, "input untouched")
        self.assertEqual([f["line"] for f in flags], [1, 3])
        self.assertEqual([f["text"] for f in flags], ["Q = l0 L/s", "h = f L V^2 / (2 g D"], "original text kept, digits and units not edited")

    def test_looks_mathematical(self):
        self.assertTrue(looks_mathematical("∫ x dx"))
        self.assertFalse(looks_mathematical("Explain the term."))


if __name__ == "__main__":
    unittest.main()
