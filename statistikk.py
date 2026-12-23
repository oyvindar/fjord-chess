"""Oppgave 40. Kjør med en partier.csv fra turnering.py."""

import argparse, math
import numpy as np
import pandas as pd
from statistics import NormalDist
from grunnlag import bootstrap


def elo(p):
    if p == 1:
        return math.inf
    if p == 0:
        return -math.inf
    return 400 * math.log10(p / (1 - p))


def forventet(delta):
    return 1 / (1 + 10 ** (-delta / 400))


def planlegg(p, margin=50):
    # Bernoulli-modell uten remis for uavhengige partier.
    gamma = math.log(10) / 400
    return math.ceil(
        (NormalDist().inv_cdf(0.975) / (margin * gamma)) ** 2 / (p * (1 - p))
    )


def analyser(fil):
    df = pd.read_csv(fil)
    assert df.poeng.isin([0, 0.5, 1]).all()
    par = df.groupby("aapning")
    assert par.size().eq(2).all() and par.Q1.nunique().eq(2).all()
    p = df.poeng.mean()
    print("Seire, remis, tap", [(df.poeng == x).sum().item() for x in [1.0, 0.5, 0.0]])
    print(
        "Poengandel", p, "relativ Elo", elo(p) if 0 < p < 1 else "ingen endelig verdi"
    )
    data = par.poeng.mean().to_numpy()
    if np.ptp(data) > 0:
        print("Beskrivende 95 % bootstrapintervall per åpningspar", bootstrap(data))
    else:
        print("Alle par har samme score. Bootstrap kan ikke vise usikkerheten her.")
    if 0.5 not in df.poeng.values:
        print("Pedagogisk modell med uavhengige partier. Fargepar kan være avhengige.")
        w = df.poeng.sum()
        l = len(df) - w
        fra_prior = np.random.default_rng(42).beta(w + 1, l + 1, 100000)
        print("Elo av posteriorgjennomsnittet", elo((w + 1) / (w + l + 2)))
        print(
            "95 % troverdighetsintervall i denne modellen",
            [elo(x) for x in np.quantile(fra_prior, [0.025, 0.975])],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fil")
    analyser(p.parse_args().fil)
