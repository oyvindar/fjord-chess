# References and code map

[Fjord](../README.md) · [All guides](../README.md#documentation) · [Previous · Experiments](experiments.md)

**Where do the methods, data and implementation come from?** The papers below describe methods used in the project. All reported measurements come from the [Fjord experiments](experiments.md).

## Training and architecture

- He, Zhang, Ren and Sun. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). Residual connections in [the evaluator](neural_networks.md#the-deployed-model).
- Ioffe and Szegedy. [Batch Normalization](https://arxiv.org/abs/1502.03167). Channel statistics in the convolutional blocks.
- Srivastava et al. [Dropout](https://jmlr.org/papers/v15/srivastava14a.html). Regularisation in the prediction head.
- Kingma and Ba. [Adam](https://arxiv.org/abs/1412.6980). First and second moment estimates.
- Loshchilov and Hutter. [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). The [AdamW update](neural_networks.md#dropout-batch-normalisation-and-adamw).

## Search and inference

- Knuth and Moore. [An Analysis of Alpha-Beta Pruning](https://doi.org/10.1016/0004-3702%2875%2990019-3). [Leaf counts under ideal ordering](search_algorithms.md#how-many-leaves-must-we-evaluate).
- Efron. [Bootstrap Methods: Another Look at the Jackknife](https://doi.org/10.1214/aos/1176344552). [Resampling whole games](statistical_analysis.md#paired-bootstrap).

## Data provenance

The [Lichess open database](https://database.lichess.org/) supplied the January 2013 games. The [run configuration](../resultater/oppsett.json) identifies the archive, Stockfish version, node budget and training environment. [Notebook 32](../notebooks/Sjakk_32_Stockfish.ipynb) contains the sampling and labelling code.

## Code map

| Topic | Implementation |
|---|---|
| Checkmate, baseline models and CNN | [01](../notebooks/Sjakk_01.ipynb) · [CNN](../notebooks/Sjakk_CNN_Colab.ipynb) · [NumPy](../grunnlag.py) |
| Hybrid model, ResNet and teacher scores | [29](../notebooks/Sjakk_29_Hybrid.ipynb) · [31](../notebooks/Sjakk_31_ResNet.ipynb) · [32](../notebooks/Sjakk_32_Stockfish.ipynb) |
| Move selection, search and caching | [33–34](../notebooks/Sjakk_34_Trekkvalg.ipynb) · [35](../notebooks/Sjakk_35_AlphaBeta.ipynb) · [36](../notebooks/Sjakk_36_Transposisjoner.ipynb) |
| Tactics and time management | [37](../notebooks/Sjakk_37_Quiescence.ipynb) · [38](../notebooks/Sjakk_38_Iterativ_fordypning.ipynb) |
| UCI and interactive play | [39 UCI](../notebooks/Sjakk_39_UCI.ipynb) · [39 with controls](../notebooks/Sjakk_39_Spill.ipynb) · [Terminal](../spill.py) |
| Experiments | [40](../notebooks/Sjakk_40_Turnering.ipynb) · [Results](../resultater/) · [Earlier runs](../eksperimenter/) |
| Verification | [Tests](../test_fjord.py) · [CI workflow](../.github/workflows/test.yml) |

---

[Fjord](../README.md) · [All guides](../README.md#documentation) · [Previous · Experiments](experiments.md)
