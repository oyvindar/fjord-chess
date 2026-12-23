# Experiments

[Fjord](../README.md) · [All guides](../README.md#documentation) · [Previous · Statistical analysis](statistical_analysis.md) · [Next · References and code map](references.md)

**What changes when we change the training target or the search?** The first experiment holds the architecture fixed and changes the labels. The second keeps the trained weights fixed and changes search. The [statistical analysis](statistical_analysis.md) explains the uncertainty in both comparisons.

## Data and validation

The games come from the [January 2013 Lichess archive](https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst). [Notebook 32](../notebooks/Sjakk_32_Stockfish.ipynb) samples positions and records evaluations from White's perspective. See the [configuration](../resultater/oppsett.json) and [training history](../resultater/historikk.csv).

- **Game outcome.** $`Y`$ is −1 for a Black win, 0 for a draw and 1 for a White win. Its expectation is the probability of a White win minus the probability of a Black win.
- **Teacher score.** Stockfish 16 searches with a budget of 5,000 nodes per position. For a centipawn score $`u`$ the target is $`\tanh(u/400)`$. Mate scores use the sign of the reported mate distance. This scale is independent of the Elo formula.
- **Data split.** Splitting by game keeps neighbouring positions with the same outcome together. The archive contains 80,000 training positions and 10,000 validation positions. We used the validation set during development, so it cannot serve as a final holdout.

Both runs share the initial weights and batch order. AdamW uses a learning rate of 0.001, weight decay of 0.0001 and a batch size of 256 in the full run. The table reports the last of eight epochs.

| Training target | MSE against Stockfish | MSE against game outcomes |
|---|---:|---:|
| Game outcomes | 0.18197 | 0.79418 |
| Stockfish | 0.13796 | 0.78110 |

Compare models within each column. At epoch eight, Stockfish supervision reduced error against the teacher by about 24.2%. Playing strength requires a separate experiment.

## Search experiment

### What did Q1 change?

Both variants use the same weights. They exchange colours in each opening. Q1 extends tactical lines while the baseline stops at the ordinary depth limit. The tournament calls search functions directly. A game that reaches 180 plies after the opening is adjudicated a draw. None of these 16 games hit that limit.

| Setting | Q1 wins / draws / losses | Baseline time per move | Q1 time per move | Records |
|---|---:|---:|---:|---|
| Depth 1, six pairs | 12 / 0 / 0 | 13.57 ms | 42.61 ms | [CSV](../resultater/dybde1/partier.csv) · [PGN](../resultater/dybde1/fjord.pgn) |
| 250 ms, two pairs | 4 / 0 / 0 | 250.71 ms | 250.62 ms | [CSV](../resultater/tid_250ms/partier.csv) · [PGN](../resultater/tid_250ms/fjord.pgn) |

At fixed depth Q1 took 3.14 times as long per move. Under equal time limits the baseline completed 2.07 main plies on average, compared with 1.50 for Q1. The [move log](../resultater/tid_250ms/trekk.csv) counts network calls from completed iterations only. Wall time also includes interrupted work.

**Limits of the evidence.** The openings were hand-picked. The two timed openings also appear in the fixed-depth experiment. Pooling the games as 16 independent observations would ignore both the shared openings and the different budgets. Fjord has no external Elo calibration yet.

## Reproduce the runs

Run these commands from the repository root with the bundled weights and no override in `FJORD_VEKTER`. The two tournament commands follow the archived configurations. Each run creates a new output directory.

```bash
python turnering.py --par 6 --dybde 1
python turnering.py --par 2 --tid 0.25
python statistikk.py resultater/dybde1/partier.csv
python statistikk.py resultater/tid_250ms/partier.csv
```

The analysis commands read the archived runs. Substitute the newly generated CSV paths to analyse your own games. Timed searches can reach different depths on different hardware.

| Run | Settings | Per-move records |
|---|---|---|
| Fixed depth | [Openings and parameters](../resultater/dybde1/innstillinger.json) | [Move log](../resultater/dybde1/trekk.csv) |
| Equal time | [Openings and parameters](../resultater/tid_250ms/innstillinger.json) | [Move log](../resultater/tid_250ms/trekk.csv) |

For the training comparison run `python tren.py --epoker 8`. The script writes new checkpoints and a validation history. The original experiment used the [recorded environment](../resultater/oppsett.json).

---

[Fjord](../README.md) · [All guides](../README.md#documentation) · [Previous · Statistical analysis](statistical_analysis.md) · [Next · References and code map](references.md)
