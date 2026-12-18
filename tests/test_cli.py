import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from recsys_gap.__main__ import main
from recsys_gap.demo import run_demo


class TestCLI(unittest.TestCase):
    def run_cli(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(argv)
        return code, out.getvalue()

    def test_demo_shows_inversion(self):
        text = run_demo()
        self.assertIn("Offline winner: popularity", text)
        self.assertIn("Online winner: user-cf", text)
        self.assertIn("anti-predictive", text)

    def test_gap_command(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "experiments.csv"
            path.write_text(
                "name,offline,online\n"
                "base,0.40,0.100\n"
                "v2,0.44,0.098\n"
                "v3,0.47,0.095\n"
                "v4,0.51,0.090\n"
            )
            code, out = self.run_cli(["gap", str(path), "--baseline", "base"])
        self.assertEqual(code, 0)
        self.assertIn("anti-predictive", out)
        self.assertIn("DISAGREES", out)

    def test_gap_command_bad_csv_returns_2(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "experiments.csv"
            path.write_text("name,offline\nbase,0.4\n")
            with contextlib.redirect_stderr(io.StringIO()):
                code, _ = self.run_cli(["gap", str(path)])
        self.assertEqual(code, 2)

    def test_evaluate_command(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "interactions.csv"
            lines = ["user,item,rating,timestamp"]
            for u in range(20):
                for j in range(10):
                    lines.append(f"u{u},i{(u + j) % 15},{3 + (j % 3)},{u * 10 + j}")
            path.write_text("\n".join(lines) + "\n")
            code, out = self.run_cli(["evaluate", str(path)])
        self.assertEqual(code, 0)
        self.assertIn("popularity", out)
        self.assertIn("user-cf", out)


if __name__ == "__main__":
    unittest.main()
