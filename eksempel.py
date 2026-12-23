"""Gjenskap dronningfellen i README og sammenlign søkemetoder."""
from pathlib import Path
import chess
import chess.svg
from fjord import dybdesok, modeller

b = chess.Board()
for san in "Nc3 Nf6 f4 Nc6 g4 Nxg4 Nf3 Nxh2 Nxh2 e6 d4 Nxd4 Qxd4 Rb8".split():
    b.push_san(san)
print(b.fen())
print("Parametere", sum(p.numel() for p in modeller["sf"].parameters()))
for d, q in [(1, None), (1, 1), (2, None), (3, None)]:
    verdi, trekk, tall = dybdesok(b, d, q)
    print(d, q, b.san(trekk), round(verdi, 6), tall)

for san in ["Qxg7", "Bxg7"]:
    b.push_san(san)
    v = dybdesok(b, 0)[0]
    print(san, "fra hvits perspektiv", v if b.turn else -v)
b.pop()
b.pop()
p = Path(__file__).parent / "docs" / "dronningfellen.svg"
p.write_text(chess.svg.board(b, size=340, arrows=[
    chess.svg.Arrow(chess.D4, chess.G7, color="red"),
    chess.svg.Arrow(chess.F8, chess.G7, color="blue"),
]), encoding="utf8")
