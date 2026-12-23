"""Tren hybridnettet fra de lagrede stillingene i oppgave 32."""

import argparse, zipfile, tempfile
from pathlib import Path
import torch, chess, numpy as np, pandas as pd
from torch.utils.data import DataLoader
from fjord import SjakkNett, board_to_tensor, device

parser = argparse.ArgumentParser()
parser.add_argument("--epoker", type=int, default=8)
parser.add_argument("--prove", action="store_true")
args = parser.parse_args()
SEED = 42
MODUS = "prøve" if args.prove else "stor"
epoker = 1 if args.prove else args.epoker
assert epoker >= 1
with zipfile.ZipFile(
    Path(__file__).parent / "modeller" / "Stockfish_stor_5000_1797980792.zip"
) as fil:
    df = pd.read_csv(fil.open("stillinger.csv"))
if args.prove:
    df = df.groupby("gruppe").head(256).reset_index(drop=True)
assert df.groupby("game_id").gruppe.nunique().max() == 1
out = Path(tempfile.mkdtemp(prefix="trening_", dir="."))
print(out.resolve())
X = torch.from_numpy(np.stack([board_to_tensor(chess.Board(f)) for f in df.fen]))
tr = np.flatnonzero(df.gruppe == "trening")
va = np.flatnonzero(df.gruppe == "validering")
v = df.iloc[va].copy()
counts = X[va, :12].sum((2, 3)).numpy()
v["material"] = np.tanh(
    (counts[:, :5] - counts[:, 6:11]) @ np.array([1, 3, 3, 5, 9]) / 7.5646
)
print(
    "Materialmodell",
    {a: float(np.mean((v.material - v[a]) ** 2)) for a in ["sf", "resultat"]},
)
logg = []


def tren(maal):
    torch.manual_seed(SEED)
    m = SjakkNett(0.3, True).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=1e-4)
    y = torch.tensor(df[maal].to_numpy(), dtype=torch.float32)
    loader = DataLoader(
        tr,
        batch_size=64 if MODUS == "prøve" else 256,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    for ep in range(1, epoker + 1):
        m.train()
        for i in loader:
            opt.zero_grad(set_to_none=True)
            pred = m(X[i].float().to(device)).flatten()
            loss = (pred - y[i].to(device)).square().mean()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            p = (
                torch.cat(
                    [
                        m(X[i].float().to(device)).cpu()
                        for i in DataLoader(va, batch_size=256)
                    ]
                )
                .numpy()
                .ravel()
            )
        assert np.isfinite(p).all()
        logg.append(
            dict(
                maal=maal,
                epoke=ep,
                mse_sf=np.mean((p - v.sf) ** 2),
                mse_resultat=np.mean((p - v.resultat) ** 2),
            )
        )
        print(logg[-1])
    v["pred_" + maal] = p
    torch.save(m.state_dict(), out / f"{maal}.pt")


for maal in ["resultat", "sf"]:
    tren(maal)
pd.DataFrame(logg).to_csv(out / "historikk.csv", index=False)
v.to_csv(out / "prediksjoner.csv", index=False)
