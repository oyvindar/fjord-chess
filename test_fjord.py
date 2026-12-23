import chess, chess.engine, unittest, sys
from pathlib import Path
from unittest.mock import patch
import fjord as f


class Tester(unittest.TestCase):
    def test_brett(self):
        x = f.board_to_tensor(chess.Board())
        self.assertEqual(x.shape, (18, 8, 8))
        self.assertEqual(x[:12].sum(), 32)

    def test_taktikk(self):
        b = chess.Board()
        for s in "Nc3 Nf6 f4 Nc6 g4 Nxg4 Nf3 Nxh2 Nxh2 e6 d4 Nxd4 Qxd4 Rb8".split():
            b.push_san(s)
        self.assertEqual(b.san(f.dybdesok(b, 1)[1]), "Qxg7")
        self.assertEqual(b.san(f.dybdesok(b, 1, 1)[1]), "Qxa7")

    def test_tabell(self):
        b = chess.Board()
        tab = {}
        tall = dict(nett=0, treff=0)
        for d in [2, 1]:
            f.tt_sok(b, d, -10, 0, tab, tall)
            self.assertAlmostEqual(
                f.tt_sok(b, d, -10, 10, tab, tall), f.dybdesok(b, d)[0], places=6
            )

    def test_avbrudd(self):
        b = chess.Board()

        def kontroll(frist):
            if b.ply() == 6:
                raise f.TidenUte

        with patch.object(f, "sjekk", kontroll):
            with self.assertRaises(f.TidenUte):
                f.dybdesok(b, 6)
        self.assertFalse(b.move_stack)
        self.assertEqual(b.fen(), chess.STARTING_FEN)

    def test_uci(self):
        motor = chess.engine.SimpleEngine.popen_uci(
            [sys.executable, str(Path(f.__file__).resolve())], timeout=60
        )
        try:
            b = chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
            b.push(motor.play(b, chess.engine.Limit(depth=1)).move)
            self.assertTrue(b.is_checkmate())
        finally:
            motor.quit()


if __name__ == "__main__":
    unittest.main()
