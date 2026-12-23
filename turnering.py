"""Fargebyttet Q1-turnering med CSV- og PGN-eksport."""

from pathlib import Path

import argparse, sys, time, torch, chess, chess.pgn, numpy as np, pandas as pd, math
from fjord import dybdesok, iterativ, device

p = argparse.ArgumentParser()
p.add_argument("--par", type=int, default=6)
p.add_argument("--dybde", type=int, default=1)
p.add_argument("--tid", type=float)
args = p.parse_args()
SEKUNDER = args.tid  # Sett til 0.25 for lik tid per trekk
DYBDE = args.dybde
ANTALL_PAR = args.par
MAKS_HALVTREKK = 180
aapninger = [
    ("Italiensk", "e4 e5 Nf3 Nc6 Bc4 Bc5"),
    ("Siciliansk", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6"),
    ("Dronninggambit", "d4 d5 c4 e6 Nc3 Nf6"),
    ("Caro-Kann", "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5"),
    ("Engelsk", "c4 e5 Nc3 Nf6 g3 d5"),
    ("Fransk", "e4 e6 d4 d5 e5 c5"),
    ("Spansk", "e4 e5 Nf3 Nc6 Bb5 a6"),
    ("Slavisk", "d4 d5 c4 c6 Nf3 Nf6"),
    ("Skotsk", "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Bc5"),
    ("Nimzoindisk", "d4 Nf6 c4 e6 Nc3 Bb4"),
    ("Skandinavisk", "e4 d5 exd5 Qxd5 Nc3 Qa5"),
    ("Kongeindisk", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6"),
]
assert 1 <= ANTALL_PAR <= len(aapninger) and DYBDE >= 1
A, B = "Fjord uten QS", "Fjord Q1"


def startbrett(s):
    b = chess.Board()
    for trekk in s.split():
        b.push_san(trekk)
    return b


assert len({startbrett(s).fen() for _, s in aapninger}) == len(aapninger)
b = startbrett("Nc3 Nf6 f4 Nc6 g4 Nxg4 Nf3 Nxh2 Nxh2 e6 d4 Nxd4 Qxd4 Rb8")
for q in [None, 1]:
    v, t, _ = dybdesok(b, 1, q)
    print("Dronningfellen", q, b.san(t), round(v, 4))


def parti(n, navn, linje, q_hvit):
    b = startbrett(linje)
    data = []
    for i in range(MAKS_HALVTREKK):
        if b.is_game_over(claim_draw=False):
            break
        bruker_q = b.turn == q_hvit
        start = b.fen(), list(b.move_stack)
        t0 = time.perf_counter()
        q = 1 if bruker_q else None
        if SEKUNDER is None:
            d = DYBDE
            v, t, ant = dybdesok(b, d, q)
        else:
            t, historikk = iterativ(b, SEKUNDER, q=q)
            if not historikk:
                raise RuntimeError(
                    "Ingen fullført dybde. Øk SEKUNDER og start turneringen på nytt."
                )
            d = len(historikk)
            v = historikk[-1]["verdi"]
            ant = {k: sum(h[k] for h in historikk) for k in ("nett", "noder")}
        dt = time.perf_counter() - t0
        assert (b.fen(), b.move_stack) == start and t in b.legal_moves
        data.append(
            dict(
                parti=n,
                ply=b.ply() + 1,
                variant=B if bruker_q else A,
                dybde=d,
                san=b.san(t),
                verdi=v,
                sek=dt,
                **ant
            )
        )
        b.push(t)
    slutt = b.outcome(claim_draw=False)
    grunn = slutt.termination.name if slutt else "Trekkgrense"
    resultat = slutt.result() if slutt else "1/2-1/2"
    poeng = 0.5 if not slutt or slutt.winner is None else float(slutt.winner == q_hvit)
    g = chess.pgn.Game.from_board(b)
    g.headers.update(
        Event="Fjord Q1 vs basis",
        Round=str(n),
        Opening=navn,
        White=B if q_hvit else A,
        Black=A if q_hvit else B,
        Result=resultat,
        Termination="normal" if slutt else "adjudication",
        EndReason=grunn,
        Depth=str(DYBDE if SEKUNDER is None else "iterative"),
        Budget=str(SEKUNDER),
    )
    rad = dict(
        parti=n,
        aapning=navn,
        Q1="hvit" if q_hvit else "svart",
        resultat=resultat,
        poeng=poeng,
        grunn=grunn,
        halvtrekk=len(data),
    )
    return rad, data, str(g)


import tempfile

mappe = Path(tempfile.mkdtemp(prefix="fjord40_", dir="."))
rader, trekk, spill = [], [], []
for navn, linje in aapninger[:ANTALL_PAR]:
    for side in (True, False):
        rad, logg, pgn = parti(len(rader) + 1, navn, linje, side)
        rader.append(rad)
        trekk.extend(logg)
        spill.append(pgn)
        pd.DataFrame(rader).to_csv(mappe / "partier.csv", index=False)
        pd.DataFrame(trekk).to_csv(mappe / "trekk.csv", index=False)
        (mappe / "fjord.pgn").write_text("\n\n".join(spill) + "\n", encoding="utf8")
        print(rad, flush=True)

df = pd.read_csv(mappe / "partier.csv")
logg = pd.read_csv(mappe / "trekk.csv")
with (mappe / "fjord.pgn").open(encoding="utf8") as p:
    for rad in df.itertuples():
        game = chess.pgn.read_game(p)
        assert game and not game.errors and game.headers["Result"] == rad.resultat
        sluttbrett = game.end().board()
        if rad.grunn != "Trekkgrense":
            assert sluttbrett.result() == rad.resultat
        poeng_hvit = {"1-0": 1, "0-1": 0, "1/2-1/2": 0.5}[rad.resultat]
        assert rad.poeng == (
            poeng_hvit if game.headers["White"] == B else 1 - poeng_hvit
        )
    assert chess.pgn.read_game(p) is None
assert len(df) == 2 * ANTALL_PAR and df.groupby("aapning").Q1.nunique().eq(2).all()
print(df.to_string(index=False))
print(logg.groupby("variant")[["sek", "nett", "noder"]].mean())
print("Poengandel Q1", df.poeng.mean())
print("Avgjort ved trekkgrense", sum(df.grunn == "Trekkgrense"))

p = df.poeng.mean()
print(
    "Relativ Elo",
    round(400 * math.log10(p / (1 - p)), 1) if 0 < p < 1 else "ingen endelig verdi",
)
par = df.groupby("aapning").poeng.sum()
print(par)
w, l = int((par > 1).sum()), int((par < 1).sum())
n = w + l
if n:
    print(
        "Tosidig fortegnstest",
        min(1, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2**n),
    )
else:
    print("Alle par er uavgjort")

import shutil, json

(mappe / "innstillinger.json").write_text(
    json.dumps(
        dict(
            dybde=DYBDE if SEKUNDER is None else None,
            sekunder=SEKUNDER,
            grense=MAKS_HALVTREKK,
            aapninger=aapninger[:ANTALL_PAR],
            torch=torch.__version__,
            chess=chess.__version__,
            device=str(device),
        ),
        indent=2,
    )
)
arkiv = shutil.make_archive(str(mappe.resolve()), "zip", mappe)
print(arkiv)
if "google.colab" in sys.modules:
    from google.colab import files

    files.download(arkiv)
