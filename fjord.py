import os, chess, numpy as np, sys, zipfile, io, threading
from pathlib import Path

stop = threading.Event()
z = zipfile.ZipFile(
    Path(__file__).parent / "modeller" / "Stockfish_stor_5000_1797980792.zip"
)
import torch
from torch import nn
from torch.utils.data import DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cpu":
    torch.set_num_threads(min(4, torch.get_num_threads()))
torch.set_num_threads(1)


def board_to_tensor(board):
    x = np.zeros((18, 8, 8), dtype=np.uint8)
    for sq, p in board.piece_map().items():
        k = p.piece_type - 1 + 6 * int(not p.color)
        x[k, 7 - sq // 8, sq % 8] = 1
    flags = [board.turn]
    for side in (chess.WHITE, chess.BLACK):
        flags += [
            board.has_kingside_castling_rights(side),
            board.has_queenside_castling_rights(side),
        ]
    x[12:17] = np.array(flags)[:, None, None]
    s = board.ep_square
    if s is not None:
        x[17, 7 - s // 8, s % 8] = 1
    return x


class Blokk(nn.Module):
    def __init__(self, skip):
        super().__init__()
        self.skip = skip
        self.f = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
        )

    def forward(self, x):
        y = self.f(x)
        return x + y if self.skip else y


class SjakkNett(nn.Module):
    def __init__(self, p, skip):
        super().__init__()
        self.register_buffer("verdier", torch.tensor([1.0, 3.0, 3.0, 5.0, 9.0]))
        self.stamme = nn.Sequential(
            nn.Conv2d(18, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU()
        )
        self.blokker = nn.Sequential(*(Blokk(skip) for _ in range(4)))
        self.hode = nn.Sequential(
            nn.Conv2d(32, 4, 1, bias=False),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.hode[-1].weight)
        nn.init.zeros_(self.hode[-1].bias)

    def forward(self, x):
        mat = (x[:, :5] - x[:, 6:11]).sum((2, 3)) @ self.verdier
        r = self.hode(self.blokker(self.stamme(x)))
        return torch.tanh(mat[:, None] / 7.5646 + r)


modeller = {}
for navn in ["sf"]:
    m = SjakkNett(0.3, True)
    m.load_state_dict(
        torch.load(
            os.getenv("FJORD_VEKTER") or io.BytesIO(z.read(navn + ".pt")),
            map_location="cpu",
            weights_only=True,
        )
    )
    modeller[navn] = m.to(device).eval()


@torch.inference_mode()
def vurder(brett, navn="sf"):
    x = np.stack([board_to_tensor(b) for b in brett])
    return (
        modeller[navn](torch.from_numpy(x).float().to(device)).flatten().cpu().numpy()
    )


z.close()
import time, math


def terminal_value(b):
    utfall = b.outcome(claim_draw=False)
    if utfall is None:
        return None
    if utfall.winner is None:
        return 0.0
    return 2.0 if utfall.winner == b.turn else -2.0


class TidenUte(Exception):
    pass


def sjekk(frist):
    if stop.is_set() or time.perf_counter() >= frist:
        raise TidenUte


def qs(b, q, alfa=-math.inf, beta=math.inf, tall=None, steg=0, frist=math.inf):
    sjekk(frist)
    if tall is None:
        tall = dict(nett=0, noder=0)
    tall["noder"] += 1
    slutt = terminal_value(b)
    if slutt is not None:
        return slutt
    if steg >= 64:
        raise RuntimeError("Svært lang sjakksekvens")
    sjakk = b.is_check()
    if sjakk:
        best = -math.inf
        trekk = list(b.legal_moves)
    else:
        tall["nett"] += 1
        best = float(vurder([b])[0]) * (1 if b.turn else -1)
        if q == 0 or best >= beta:
            return best
        alfa = max(alfa, best)
        trekk = [t for t in b.legal_moves if b.is_capture(t) or t.promotion]
    for t in trekk:
        b.push(t)
        try:
            v = -qs(b, q if sjakk else q - 1, -beta, -alfa, tall, steg + 1, frist)
        finally:
            b.pop()
        best = max(best, v)
        alfa = max(alfa, best)
        if alfa >= beta:
            break
    return best


def dybdesok(b, d, q=None, frist=math.inf, hint=None):
    # None betyr vanlig statisk evaluering. q=0 tillater fortsatt sjakksvar.
    tall = dict(nett=0, noder=0)

    def neg(k, a, beta):
        sjekk(frist)
        if k == 0 and q is not None:
            return qs(b, q, a, beta, tall, frist=frist), None
        tall["noder"] += 1
        slutt = terminal_value(b)
        if slutt is not None:
            return slutt, None
        if k == 0:
            tall["nett"] += 1
            return float(vurder([b])[0]) * (1 if b.turn else -1), None
        trekk = sorted(
            b.legal_moves,
            key=lambda t: (
                k == d and t == hint,
                bool(t.promotion),
                b.is_capture(t),
                b.gives_check(t),
            ),
            reverse=True,
        )
        best, valgt = -math.inf, None
        for t in trekk:
            b.push(t)
            try:
                v = -neg(k - 1, -beta, -a)[0]
            finally:
                b.pop()
            if v > best:
                best, valgt = v, t
            a = max(a, best)
            if a >= beta:
                break
        return best, valgt

    v, t = neg(d, -math.inf, math.inf)
    sjekk(frist)
    return v, t, tall


def iterativ(b, sekunder=1.0, maks=8, q=1, bruk_hint=True):
    start = time.perf_counter()
    frist = start + sekunder
    if terminal_value(b) is not None:
        return None, []
    valgt = next(iter(b.legal_moves))
    logg = []
    for d in range(1, maks + 1):
        hint = valgt if bruk_hint and logg else None
        t0 = time.perf_counter()
        try:
            v, t, ant = dybdesok(b, d, q, frist, hint)
        except TidenUte:
            break
        valgt = t
        logg.append(
            dict(
                dybde=d,
                trekk=b.san(t),
                verdi=v,
                sekunder=time.perf_counter() - t0,
                **ant,
            )
        )
    return valgt, logg


def klassifiser(v, alfa, beta):
    if v <= alfa:
        return "UPPER"
    if v >= beta:
        return "LOWER"
    return "EXACT"


def tt_sok(b, d, alfa, beta, tabell, tall):
    slutt = terminal_value(b)
    if slutt is not None:
        return slutt
    # Én rot, én modell. Behold historien siden siste slag eller bondetrekk.
    h = b.halfmove_clock
    spor = tuple(t.uci() for t in b.move_stack[-h:]) if h else ()
    key = (b.fen(en_passant="fen"), spor, d)
    if key in tabell:
        v, flagg = tabell[key]
        if flagg == "LOWER":
            alfa = max(alfa, v)
        if flagg == "UPPER":
            beta = min(beta, v)
        if flagg == "EXACT" or alfa >= beta:
            tall["treff"] += 1
            return v
    if d == 0:
        tall["nett"] += 1
        v = float(vurder([b])[0]) * (1 if b.turn else -1)
        tabell[key] = (v, "EXACT")
        return v
    a0 = alfa
    best = -math.inf
    trekk = sorted(
        b.legal_moves,
        key=lambda t: (bool(t.promotion), b.is_capture(t), b.gives_check(t)),
        reverse=True,
    )
    for t in trekk:
        b.push(t)
        try:
            v = -tt_sok(b, d - 1, -beta, -alfa, tabell, tall)
        finally:
            b.pop()
        best = max(best, v)
        alfa = max(alfa, best)
        if alfa >= beta:
            break
    tabell[key] = (best, klassifiser(best, a0, beta))
    return best


def send(s):
    print(s, flush=True)


def position(args):
    first = args.index("moves") if "moves" in args else len(args)
    if args[0] == "startpos":
        b = chess.Board()
    elif args[0] == "fen":
        b = chess.Board(" ".join(args[1:first]))
    else:
        raise ValueError("Ukjent stilling")
    for move in args[first + 1 :]:
        b.push_uci(move)
    return b


def think(b, args):
    def number(key, default):
        return int(args[args.index(key) + 1]) if key in args else default

    side = "w" if b.turn else "b"
    cap = number("depth", 64)
    if "movetime" in args:
        sec = max(0, (number("movetime", 500) - 10) / 1000)
    elif side + "time" in args:
        remain = max(0, number(side + "time", 0) - 100)
        sec = (
            min(
                remain,
                remain / max(1, number("movestogo", 30))
                + 0.7 * number(side + "inc", 0),
            )
            / 1000
        )
    else:
        sec = math.inf if "infinite" in args or "depth" in args else 1.0
    try:
        move, log = iterativ(b, sec, cap, q=1)
        if log:
            last = log[-1]
            send(f"info depth {len(log)} pv {move.uci()}")
            send(
                f"info string verdi {last['verdi']:.5f} nett {sum(x['nett'] for x in log)}"
            )
        send("bestmove " + (move.uci() if move else "0000"))
    except Exception as exc:
        send("info string feil " + str(exc))
        send("bestmove 0000")


def main():
    worker = None
    b = chess.Board()
    for line in sys.stdin:
        parts = line.split()
        if not parts:
            continue
        cmd, *args = parts
        if cmd in ("quit", "ucinewgame", "position", "stop", "go") and worker:
            stop.set()
            worker.join()
            worker = None
        if cmd == "uci":
            send("id name Fjord 0.1")
            send("id author Øyvind")
            send("uciok")
        elif cmd == "isready":
            send("readyok")
        elif cmd == "quit":
            break
        elif cmd == "ucinewgame":
            b = chess.Board()
        elif cmd == "position":
            try:
                b = position(args)
            except (ValueError, IndexError) as exc:
                send("info string feil " + str(exc))
        elif cmd == "go":
            stop.clear()
            worker = threading.Thread(target=think, args=(b.copy(), args))
            worker.start()
    stop.set()


if __name__ == "__main__":
    main()
