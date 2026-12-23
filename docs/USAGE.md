# Playing and training Fjord

## Play in Google Colab

Download [Fjord_Spill.ipynb](../Fjord_Spill.ipynb), open it in Colab and run all cells. Its weights are embedded. The original interface uses Norwegian labels.

| Control | Action |
|---|---|
| Ditt trekk | Enter a move in coordinate notation or English SAN, such as `e2e4` or `Nf3` |
| Spill trekk | Submit your move |
| Angre | Undo the most recent pair of moves |
| Hvit / Svart | Select White or Black |
| Nytt parti | Start a game using the selected side and time |
| Stopp og lagre | Save and close the engine |

If widgets are unavailable, enter a move in the section 4 fallback cell and run just that cell for each move. Download PGN files from the file panel before closing the session. After stopping, rerun sections 2 and 3 to play again.

## Install locally

Extract the entire archive or clone the repository. Open a terminal in the directory containing `fjord.py`. The initial installation requires internet access. Once dependencies are installed, local play and training on the bundled positions work offline.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe spill.py
```

### Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python spill.py
```

In other commands use your environment's Python executable. Play Black with `python spill.py --svart --tid 2`. The terminal board always faces White. Type `angre` to undo or `stopp` to end the game and save a PGN.

## Command reference

| Task | Command |
|---|---|
| Run the NumPy exercises | `python grunnlag.py` |
| Start the UCI engine | `python fjord.py` |
| Smoke-test training | `python tren.py --prove` |
| Train both models | `python tren.py --epoker 8` |
| Play six opening pairs | `python turnering.py --par 6 --dybde 1` |
| Allow 250 ms per move | `python turnering.py --par 12 --tid 0.25` |
| Analyse recorded games | `python statistikk.py resultater/dybde1/partier.csv` |

## Train and evaluate

Keep the ZIP file in [modeller](../modeller/) under its original name. It contains the training data, configuration, validation predictions and two model checkpoints. The default engine loads sf.pt.

1. Run `python tren.py --prove` for one short training pass with up to 256 examples per split.
2. Run `python tren.py --epoker 8` to train both models. Outputs go to a new directory beginning with `trening_`.
3. To load compatible weights in PowerShell set `$env:FJORD_VEKTER = "C:\path\to\sf.pt"`. Use `Remove-Item Env:FJORD_VEKTER` to restore the default. On Linux or macOS use `FJORD_VEKTER=/path/to/sf.pt python spill.py`. The standalone Colab notebook always uses the embedded model.
4. Run `python turnering.py --par 2 --tid 0.25` to play four timed games. Increase the time if the engine cannot complete one iteration. Use `--dybde 1` instead of the time flag for fixed-depth play.
5. Pass the resulting CSV to `python statistikk.py path/to/partier.csv`. Opening pairs are resampled together. The optional Bayesian example assumes independent games without draws.

The historical notebooks include their own setup cells. Some download extra data or require Stockfish. Notebook 32 covers data generation from raw games. The training script uses the saved labels and requires no separate Stockfish installation.

Return to the [project overview](../README.md) or read the [Norwegian setup guide](BRUK.md).
