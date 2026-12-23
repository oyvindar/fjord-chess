"""Spill fra terminalen. Koordinater eller engelsk SAN."""

import argparse
import uuid
from pathlib import Path
import chess.pgn
from fjord import iterativ


def spill(svart=False, tid=0.5):
    b = chess.Board()
    fil = Path("parti_" + uuid.uuid4().hex[:8] + ".pgn")
    while True:
        print(b)
        if b.is_game_over():
            print("Resultat", b.result())
            break
        if b.turn != svart:
            s = input("Ditt trekk (e4, e2e4, angre eller stopp) > ").strip()
            if s == "stopp":
                break
            if s == "angre":
                if len(b.move_stack) >= 2:
                    b.pop()
                    b.pop()
                continue
            try:
                t = b.parse_san(s)
                if t not in b.legal_moves:
                    raise ValueError()
            except ValueError:
                print("Ulovlig trekk")
                continue
        else:
            t, logg = iterativ(b, tid)
            print("Fjord", b.san(t), "dybde", len(logg))
        b.push(t)
    parti = chess.pgn.Game.from_board(b)
    parti.headers["White"] = "Fjord" if svart else "Du"
    parti.headers["Black"] = "Du" if svart else "Fjord"
    fil.write_text(str(parti) + "\n", encoding="utf8")
    print("Lagret", fil)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--svart", action="store_true")
    p.add_argument("--tid", type=float, default=0.5)
    args = p.parse_args()
    spill(args.svart, args.tid)
