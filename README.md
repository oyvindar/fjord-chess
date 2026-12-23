# Fjord Chess Engine

Fjord is a playable Python chess engine that combines a **96,137-parameter residual network** with alpha–beta search. It learns to evaluate positions from Stockfish and chooses moves by searching the game tree. The trained weights ship with the project.

[Play in a notebook](Fjord_Spill.ipynb) · [Quick start](#quick-start) · [Engine source](fjord.py) · [Documentation](#documentation) · [Game records](resultater/)

## Can three extra evaluations save a queen?

![White can capture on g7 with the queen. The black bishop on f8 guards g7.](docs/dronningfellen.svg)

White to move. The network scores `8. Qxg7` at **+0.7696** for White. After `8...Bxg7` the score drops to **−0.4779**. Both scores come from the same network. The difference is where the search stops.

| Search | Move chosen | Root score | Network calls |
|---|---|---:|---:|
| Depth 1 | Qxg7 | +0.7696 | 43 |
| Depth 1 with Q1 | Qxa7 | +0.5601 | 46 |
| Depth 2 | Be3 | +0.6201 | 157 |
| Depth 3 | Ng4 | +0.6962 | 1,444 |

Depth counts half-moves, or *plies*. Q1 extends the search by one optional capture or promotion and allows legal replies to checks. In this position, three additional network calls were enough to avoid the trap. Each row reports the score of the move that search selected. Scores are evaluations, not win probabilities.

**What the experiments show.** [Training on Stockfish scores](docs/experiments.md#data-and-validation) reduced validation error against Stockfish by 24.2% compared with training on game outcomes. In a separate [search experiment](docs/experiments.md#what-did-q1-change), Q1 won all 12 fixed-depth games and all four timed games against the same model without tactical extensions. The small opening set limits what we can conclude about playing strength.

## Quick start

**Play in Colab.** Download [Fjord_Spill.ipynb](Fjord_Spill.ipynb), open it in Google Colab and run all cells. Enter `e2e4` in **Ditt trekk** and click **Spill trekk**. If the controls are missing, use the fallback cell in section 4. The notebook includes the weights. Its controls and the original teaching notebooks are in Norwegian.

**Run locally.** From the repository root, use a Python 3.12 virtual environment. See [setup instructions](docs/USAGE.md) for Windows, macOS and Linux.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python eksempel.py
python spill.py --tid 1
```

## Documentation

| Guide | Question |
|---|---|
| [Mathematical foundations](docs/mathematics.md) | What can five piece counts tell us, and what information do they lose? |
| [Neural networks](docs/neural_networks.md) | How does a board tensor become a position score? |
| [Search algorithms](docs/search_algorithms.md) | How does the engine decide which moves to examine? |
| [Statistical analysis](docs/statistical_analysis.md) | How much uncertainty is there in the reported results? |
| [Experiments](docs/experiments.md) | What changes when we change the training target or the search? |
| [References and code map](docs/references.md) | Where do the methods, data and implementation come from? |

See [the usage guide](docs/USAGE.md) for training, terminal play and model selection. [Current limitations](docs/search_algorithms.md#communicating-with-the-engine) include draw claims and support for chess variants.
