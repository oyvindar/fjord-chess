# Fjord Chess Engine

Fjord is a playable Python chess engine that combines a **96,137-parameter residual network** with alpha–beta search. It learns to evaluate positions from Stockfish and chooses moves by searching the game tree. The trained weights ship with the project.

[Play in a notebook](Fjord_Spill.ipynb) · [Quick start](#quick-start) · [Engine source](fjord.py) · [Mathematics](#mathematical-guide) · [Game records](resultater/)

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

**What the experiments show.** Training on Stockfish scores reduced validation error against Stockfish by 24.2% compared with training on game outcomes. In a separate [search experiment](#tournaments-and-statistics), Q1 won all 12 fixed-depth games and all four timed games against the same model without tactical extensions. The small opening set limits what we can conclude about playing strength.

## Quick start

**Play in Colab.** Download [Fjord_Spill.ipynb](Fjord_Spill.ipynb), open it in Google Colab and run all cells. Enter `e2e4` in **Ditt trekk** and click **Spill trekk**. If the controls are missing, use the fallback cell in section 4. The notebook includes the weights. Its controls and the original teaching notebooks are in Norwegian.

**Run locally.** From the repository root, use a Python 3.12 virtual environment. See [setup instructions](docs/USAGE.md) for Windows, macOS and Linux.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python eksempel.py
python spill.py --tid 1
```

| Task | Command |
|---|---|
| Run the NumPy exercises | `python grunnlag.py` |
| Start the UCI engine | `python fjord.py` |
| Smoke-test training | `python tren.py --prove` |
| Train both models | `python tren.py --epoker 8` |
| Play six opening pairs | `python turnering.py --par 6 --dybde 1` |
| Allow 250 ms per move | `python turnering.py --par 12 --tid 0.25` |
| Analyse recorded games | `python statistikk.py resultater/dybde1/partier.csv` |

## Mathematical guide

Start with the five numbers used to count material, then follow how the model learns, searches and manages its clock. The [code map](#code-map-and-limitations) links the derivations to the original notebooks.

| Question | Sections |
|---|---|
| What can the model learn from a position? | [Representation](#positions-and-information) · [Regression](#from-material-to-regression) |
| How does training work? | [Gradients](#differentiation-and-training) · [Residual CNN](#convolutions-and-residual-networks) · [Validation](#data-and-validation) |
| How does the engine choose a move? | [Negamax](#negamax-and-pruning) · [Caching and tactics](#caching-and-tactical-search) · [Time management](#time-management-and-optimisation) |
| How strong is it? | [Tournaments and statistics](#tournaments-and-statistics) |

## Positions and information

A position $s$ includes piece placement, the side to move and the state needed to apply the rules. In the learning examples, observations are rows, $N$ is the sample size and $d$ is the number of features. In the search sections, $d$ denotes remaining depth.

### From five material differences to 18 planes

Let $m(s)$ count White's pieces minus Black's in the order pawn, knight, bishop, rook and queen. The simplest evaluator is

$$
M(s)=m(s)^\top w,\qquad w=(1,3,3,5,9)^\top.
$$

An extra white queen adds nine points. The rules handle kings separately. To recognise a pin or a fork we also need the squares the pieces occupy.

| Plane in `board_to_tensor` | Meaning | Encoding |
|---|---|---|
| 0–5 | White P, N, B, R, Q, K | One on each occupied square of that type |
| 6–11 | Black pieces in the same order | Same convention |
| 12 | White to move | 64 identical bits |
| 13–16 | White kingside, White queenside, Black kingside, Black queenside castling rights | 64 identical bits per right |
| 17 | En passant target | At most one active square |

For piece type $t$ from 1 to 6 and White indicator $u$, the channel index is $t-1+6(1-u)$. With zero-based coordinates, the row is $7-\mathrm{rank}$ and the column is $\mathrm{file}$. After `e4` the pawn moves from $(6,4)$ to $(4,4)$ on plane 0. Plane 12 clears and plane 17 marks e3, even when Black has no legal en passant capture.

For one tensor $X$, each square satisfies $\sum_{c=0}^{11}X_{cij}\leq 1$. The first 12 planes sum to 32 in the starting position. The following check also recovers the five material differences.

```python
assert np.all(X[:12].sum(axis=0) <= 1)
m = (X[:5].astype(float) - X[6:11]).sum(axis=(1, 2))
```

Cast before subtracting to prevent unsigned integer wraparound. A batch of 256 boards has shape $(256,18,8,8)$ and occupies 1.125 MiB as `float32`. Flattening each position preserves the batch axis and produces 1,152 features, compared with 768 for piece planes alone.

### What information does material discard?

Suppose two equally likely positions share the same material vector but have targets $+1$ and $-1$. A deterministic evaluator must give them the same score $a$. Its mean squared error satisfies

$$
\tfrac{1}{2}(a-1)^2+\tfrac{1}{2}(a+1)^2=a^2+1\geq1.
$$

This is a simple case of Bayes risk. Let $Z=\phi(S)$ be a representation and $\mu(Z)=\mathbb{E}[Y\mid Z]$. Expand the square around $\mu$. The cross term vanishes because the conditional mean of the residual is zero.

$$
\mathbb{E}[(Y-f(Z))^2]=\mathbb{E}[\mathrm{Var}(Y\mid Z)]+\mathbb{E}[(\mu(Z)-f(Z))^2].
$$

Material $M_0=m(S)$ is a deterministic function of the board tensor $X$. Applying the law of total variance gives

$$
R^*(M_0)-R^*(X)=\mathbb{E}[\mathrm{Var}(\mathbb{E}[Y\mid X]\mid M_0)]\geq0.
$$

The inequality is strict if the expected target varies within a material group with positive probability. Extra information can lower the best achievable error. A larger model can still generalise poorly with limited training data. Estimating group means and evaluating them on the same observations gives an optimistic estimate of the error, especially for singleton groups.

## From material to regression

[The NumPy exercise](grunnlag.py) generates synthetic material differences and estimates the known piece values. Here $X$ is the design matrix and the scale is $c=10$.

$$
Z=Xw+b,\qquad A=\tanh(Z/c),\qquad L=\frac{1}{N}\lVert A-Y\rVert_2^2.
$$

A positive bias shifts the score towards White. For paired examples $(x,y)$ and $(-x,-y)$, the bias gradients cancel at $b=0$. The slope of the activation peaks at zero and approaches zero in saturation.

$$
G_Z=\frac{2}{Nc}(A-Y)\odot(1-A^2),\qquad
\nabla_w L=X^\top G_Z,\qquad \partial_b L=\mathbf1^\top G_Z.
$$

Gradient descent updates $\theta\gets\theta-\eta\nabla L$. With $x=2$, $y=1$, $w=0.1$, $b=0$, $c=1$ and $\eta=0.1$, the prediction is about 0.1974. The weight and bias gradients are approximately −3.0855 and −1.5427. One step reduces the loss from about 0.6442 to 0.0629.

### When can we solve for the weights directly?

Assume $Y=\tanh((Xw^*+\varepsilon)/c)$ with known scale. For each target in $(-1,1)$, the inverse gives $r=c\,\mathrm{arctanh}(Y)=Xw^*+\varepsilon$. Full column rank makes the Gram matrix positive definite, so

$$
\widehat w=(X^\top X)^{-1}X^\top r
=w^*+(X^\top X)^{-1}X^\top\varepsilon.
$$

If $\mathbb{E}[\varepsilon\mid X]=0$ and $\mathrm{Cov}(\varepsilon\mid X)=\sigma^2I$, linearity and $\mathrm{Cov}(Au)=A\,\mathrm{Cov}(u)A^\top$ give

$$
\mathbb{E}[\widehat w\mid X]=w^*,\qquad
\mathrm{Cov}(\widehat w\mid X)=\sigma^2(X^\top X)^{-1}.
$$

Use `np.linalg.lstsq` in code. Near the endpoints the inverse amplifies rounding errors by $c/(1-Y^2)$. Decisive game results at exactly $\pm1$ have no finite inverse. Minimising squared error in $r$ and in $Y$ assigns different importance to residuals. In general $\mathbb{E}[\tanh U]\ne\tanh(\mathbb{E}[U])$, although symmetry around zero gives equality even at positive variance.

## Differentiation and training

### One hidden layer from scratch

A model with $d$ inputs, $h$ hidden units and $k$ outputs has $dh+h+hk+k$ parameters. The exercise with $(d,h,k)=(5,8,1)$ has 57. Without a hidden activation, the two affine layers collapse to $W=W_1W_2$ and $b=b_1W_2+b_2$.

$$
Z_1=XW_1+b_1,\quad H=\tanh Z_1,\quad Z_2=HW_2+b_2,\quad A=\tanh(Z_2/c).
$$

For $L=\lVert A-Y\rVert_F^2/N$, set $G_i=\partial L/\partial Z_i$. The chain rule gives

$$
\begin{aligned}
G_2&=\tfrac{2}{Nc}(A-Y)\odot(1-A^2), &
\nabla_{W_2}L&=H^\top G_2,\\
G_1&=(G_2W_2^\top)\odot(1-H^2), &
\nabla_{W_1}L&=X^\top G_1.
\end{aligned}
$$

Bias gradients sum over the batch axis, giving $\mathbf1^\top G_i$. Averaging over all $Nk$ elements would introduce another factor of $1/k$. Compute every gradient before updating the weights. All-zero initialisation makes $H$ and $G_1$ zero. The output bias can still change. Random weights break this symmetry.

For a linear layer, put $R=XW-Y$. The differential $dL=2\mathrm{tr}(R^\top X\,dW)/N$ identifies $2X^\top R/N$ as the gradient under the Frobenius inner product.

### Gradient checks and automatic differentiation

The central difference for parameter $j$ is

$$
D_j(h)=\frac{L(\theta+he_j)-L(\theta-he_j)}{2h}.
$$

The first-order error terms cancel. Balancing truncation and rounding in $C_1h^2+C_2\epsilon/h$ gives $h^*=(C_2\epsilon/(2C_1))^{1/3}$. With unit constants and double precision, this is about $4.81\cdot10^{-6}$. Compare gradients using $\lVert g-D\rVert_F/(\lVert g\rVert_F+\lVert D\rVert_F+10^{-12})$. Avoid ReLU kinks during the check.

Central differences require $2P$ forward passes for $P$ parameters. Backpropagation uses one forward and one backward pass. The cost of each pass still depends on model size.

For $F(x,y)=(x^2+y,xy,\sin x)$ and $v=(1,2,3)$, `backward(v)` computes $J_F^\top v=\nabla(v^\top F)$. At $(1,2)$ this is $(6+3\cos 1,3)$. Gradients accumulate, so the training loop clears them before each update.

For a second-order example, take $f=x^4+x^2y^2+y^4$. Its Hessian and determinant are

$$
H_f=\begin{pmatrix}12x^2+2y^2&4xy\\4xy&2x^2+12y^2\end{pmatrix},
\quad\det H_f=24x^4+132x^2y^2+24y^4.
$$

Both diagonal entries and the determinant are nonnegative. This proves convexity for this example. The chess network's training objective has no such guarantee.

### Mini-batches and equal weighting by game

At fixed parameters, let $g_i=\nabla\ell_i$ and $\Sigma=N^{-1}\sum_i(g_i-\bar g)(g_i-\bar g)^\top$. The mean of $B$ independent uniform draws has expectation $\bar g$ and covariance $\Sigma/B$. Without replacement the cross-covariance between different draws is $-\Sigma/(N-1)$. Summing the $B$ diagonal terms and $B(B-1)$ cross terms gives

$$
\mathrm{Cov}(\widehat g_B)=\frac{N-B}{N-1}\frac{\Sigma}{B}.
$$

The variance vanishes at $B=N$. This calculation assumes fixed gradients. In a shuffled epoch the parameters change after each batch, so the next gradient depends on previous updates.

To give each game the same total weight, assign each position $\alpha_i=1/n_{g(i)}$, where $n_g$ counts retained positions in game $g$. For $S=\sum_i\alpha_i$ and independent uniform draws with replacement,

$$
L=\frac{1}{S}\sum_i\alpha_i\ell_i,\qquad
\widehat g=\frac{N}{BS}\sum_{j=1}^B\alpha_{I_j}g_{I_j}.
$$

Each summand has expectation $S\nabla L/N$. Dividing by the sum of the sampled weights can introduce bias. With $B=1$, weights $(1,3)$ and gradients $(0,4)$, the expected estimate is 2, whereas the target is 3. The early notebooks explore equal game weights. [The current training script](tren.py) uses mean squared error per sampled position.

### Dropout, batch normalisation and AdamW

With independent masks $M_j\sim\mathrm{Bernoulli}(1-p)$, define $\tilde x_j=M_jx_j/(1-p)$. Then $\mathbb{E}[\tilde x_j]=x_j$ and its variance is $px_j^2/(1-p)$. In linear regression the bias–variance identity gives

$$
\mathbb{E} L_\mathrm{drop}=\frac{\lVert Y-Xw\rVert^2}{N}
+\frac{p}{1-p}\sum_j w_j^2\left(\frac{1}{N}\sum_i x_{ij}^2\right).
$$

If every feature has empirical second moment 1, the penalty is ridge regularisation with coefficient $p/(1-p)$ under this loss convention. Nonlinear hidden layers break the simple equivalence.

Batch normalisation applies $\gamma(x-\mu)/\sqrt{v+\epsilon}+\beta$ per channel. Training estimates moments from the batch. During inference `eval()` uses running statistics and disables dropout.

AdamW maintains $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ and $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$. Dividing by $1-\beta_1^t$ and $1-\beta_2^t$ corrects for zero initialisation. With decoupled weight decay the update becomes

$$
\theta_t=(1-\eta\lambda)\theta_{t-1}-\eta\,\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.
$$

## Convolutions and residual networks

### How can a filter detect a knight fork?

A filter across multiple input channels computes cross-correlation. Let $s$ denote stride and $p$ zero padding. Values outside the board are zero.

$$
Z_{fij}=b_f+\sum_{c,m,n}K_{fcmn}X_{c,si+m-p,sj+n-p}.
$$

The number of output rows is $\lfloor(H+2p-k_h)/s\rfloor+1$, with the analogous formula for columns. A $3\times3$ filter with unit stride produces a $6\times6$ map without padding. With $p=1$ the output keeps all eight rows and columns. A $1\times1$ filter applies the same affine transformation $Wx_{ij}+b$ to the channels at each square.

ReLU computes $\max(0,z)$. Its derivative is 1 for positive inputs and 0 for negative inputs. At zero we choose the subgradient 0. Two small detectors illustrate what this operation can represent.

- A vertical filter $(1,1)^\top$ with bias $-1$ on the white pawn plane detects two white pawns on adjacent ranks of the same file.
- A $5\times5$ filter puts a unit weight on a white knight in the centre, a black king two rows up and one column left, and a black queen two rows up and one column right. Bias $-2$ followed by ReLU yields 1 only when all three match. [The NumPy example](grunnlag.py) checks e4, d6 and f6. Other orientations require different patterns.

### From a linear operator to backpropagation

Without bias, $T_K$ is linear in the input. Adding a bias makes it affine. For a filter with rows $(a,b)$ and $(c,d)$ and a flattened $3\times3$ input in row-major order, the matrix is

$$
M_K=\begin{pmatrix}
a&b&0&c&d&0&0&0&0\\
0&a&b&0&c&d&0&0&0\\
0&0&0&a&b&0&c&d&0\\
0&0&0&0&a&b&0&c&d
\end{pmatrix}.
$$

There are 20 structural zeros and four shared parameters. Let $G=\nabla_Z L$. Reindexing the Frobenius inner product $\langle T_KX,G\rangle_F$ with $r=i+m$ and $q=j+n$ gives the gradients for unit stride and no padding.

$$
\begin{aligned}
(\nabla_X L)_{crq}&=(T_K^*G)_{crq}=\sum_{f,m,n}K_{fcmn}G_{f,r-m,q-n},\\
(\nabla_K L)_{fcmn}&=\sum_{i,j}G_{fij}X_{c,i+m,j+n},\qquad
(\nabla_b L)_f=\sum_{i,j}G_{fij}.
\end{aligned}
$$

Here $G$ is zero outside its domain. Each shared weight receives contributions from all spatial positions and, during batch training, all examples.

### The deployed model

Ten successive local derivatives of 0.2 with unit weights scale the gradient by $0.2^{10}=1.024\cdot10^{-7}$. A residual block $y=x+F(x)$ has Jacobian $I+J_F$. The identity term gives the gradient a direct path through the addition. Fjord applies ReLU inside each block and leaves the sum unactivated.

| Stage | Output per board | Trainable parameters |
|---|---|---:|
| 18 → 32 convolution and batch normalisation | 32 × 8 × 8 | 5,248 |
| Four blocks with two convolutions and two normalisations each | 32 × 8 × 8 | 74,240 |
| 1 × 1 convolution from 32 channels to 4, with normalisation | 4 × 8 × 8 | 136 |
| Flatten and fully connected layer | 64 | 16,448 |
| Dropout at 0.3 and output layer | 1 | 65 |
| **Total** | | **96,137** |

A convolution without bias has $C_{\mathrm{out}}C_{\mathrm{in}}k_hk_w$ weights. Batch normalisation adds two trainable values per channel. Nine $3\times3$ layers give a theoretical receptive field of width $1+9(3-1)=19$, bounded by the board. Flattening preserves square identity for the final layers.

$$
V_\theta(s)=\tanh\left(\frac{M(s)}{7.5646}+f_\theta(X_s)\right).
$$

The final layer starts with zero weights and bias, so the initial prediction comes entirely from material. Training learns a correction before the final tanh. Piece values stay fixed. See the [hybrid model](notebooks/Sjakk_29_Hybrid.ipynb) and [residual experiment](notebooks/Sjakk_31_ResNet.ipynb).

## Data and validation

The games come from the [January 2013 Lichess archive](https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst). [Notebook 32](notebooks/Sjakk_32_Stockfish.ipynb) samples positions and records evaluations from White's perspective. See the [configuration](resultater/oppsett.json) and [training history](resultater/historikk.csv).

- **Game outcome.** $Y$ is −1 for a Black win, 0 for a draw and 1 for a White win. Its expectation is the probability of a White win minus the probability of a Black win.
- **Teacher score.** Stockfish 16 searches with a budget of 5,000 nodes per position. For a centipawn score $u$ the target is $\tanh(u/400)$. Mate scores use the sign of the reported mate distance. This scale is independent of the Elo formula.
- **Data split.** Splitting by game keeps neighbouring positions with the same outcome together. The archive contains 80,000 training positions and 10,000 validation positions. We used the validation set during development, so it cannot serve as a final holdout.

Both runs share the initial weights and batch order. AdamW uses a learning rate of 0.001, weight decay of 0.0001 and a batch size of 256 in the full run. The table reports the last of eight epochs.

| Training target | MSE against Stockfish | MSE against game outcomes |
|---|---:|---:|
| Game outcomes | 0.18197 | 0.79418 |
| Stockfish | 0.13796 | 0.78110 |

Compare models within each column. At epoch eight, Stockfish supervision reduced error against the teacher by about 24.2%. Playing strength requires a separate experiment.

### Paired bootstrap

Let $D_g$ be the mean squared error of A minus that of B in game $g$. Draw $G$ entire games with replacement and calculate $\bar D^*$ per replicate. The 2.5th and 97.5th percentiles form a percentile interval. Positive differences favour B.

$$
P(g\text{ omitted})=(1-1/G)^G\to e^{-1},\qquad
\mathrm{Var}^*(\bar D^*)=\frac{1}{G^2}\sum_g(D_g-\bar D)^2.
$$

On average, about 63.2% of the games appear at least once in a large bootstrap sample. With independent games and finite variance, standard error scales as $1/\sqrt G$. Reducing uncertainty tenfold requires roughly a hundred times as many games.

## Negamax and pruning

### From White's perspective to the side to move

Define $c(s)=1$ for White to move and $-1$ for Black. Minimax $V_d$ maximises for White and minimises for Black. Let $N_d=c(s)V_d$. For any legal move $a$, write $s'=T(s,a)$. Since $c(s')=-c(s)$ and $-\min x=\max(-x)$, induction on depth gives

$$
N_0(s)=c(s)V_\theta(s),\qquad
N_d(s)=\max_{a\in A(s)}[-N_{d-1}(T(s,a))].
$$

Each candidate's value is the negative of its child's score. Only an optimal move attains the parent's value. Terminal checks precede depth checks. Draws score 0 and checkmate against the side to move scores $-2$, outside the network's range. The engine gives every forced mate the same winning score regardless of distance.

### Why is a cutoff safe?

At a MAX node, additional moves can only raise the maximum or leave it unchanged. Once a candidate reaches $\beta$, a MIN ancestor already has an alternative at least as good for MIN. The argument reverses at a MIN node with threshold $\alpha$. Negating scores reverses the order, so Negamax passes $(-\beta,-\alpha)$ to its child.

Each row below is a MIN node with two MAX children. The root chooses the largest row value.

| Node | Leaf pairs | Exact value | What the search learns in order A, B, C |
|---|---|---:|---|
| A | (3,5), (6,9) | 5 | Seeing 6 makes 9 unnecessary |
| B | (1,2), (0,−1) | 0 | The first pair proves an upper bound of 2 |
| C | (7,4), (8,6) | 7 | Seeing 8 makes 6 unnecessary |

The root score is 7 after reading 8 of 12 leaves. Ordering the rows C, A, B takes 7 leaves. Fjord prioritises promotions, captures and checks. Sorting costs time and can increase the number of nodes in some positions.

### How many leaves must we evaluate?

In a full, perfectly ordered tree, $P_d,C_d,A_d$ count leaves below principal variation, cut and all nodes. Each count starts at 1 for depth zero.

$$
P_d=P_{d-1}+(b-1)C_{d-1},\qquad C_d=A_{d-1},\qquad A_d=bC_{d-1}.
$$

Thus $C_d=b^{\lfloor d/2\rfloor}$. Summing even and odd terms separately gives

$$
P_d=b^{\lceil d/2\rceil}+b^{\lfloor d/2\rfloor}-1.
$$

At $b=35,d=8$ the ideal count is 3,001,249 leaves versus 2,251,875,390,625 for exhaustive search. Worst-case work remains of order $b^d$.

## Caching and tactical search

### What can we reuse?

The move orders `Nf3 Nf6 g3` and `g3 Nf6 Nf3` produce identical network inputs but different half-move clocks. After checking terminal rules, a fixed network in evaluation mode can reuse the static score. A subtree's value can also depend on depth, repetition history and proximity to an automatic draw.

[Notebook 36](notebooks/Sjakk_36_Transposisjoner.ipynb) explores both caches. The reference function `tt_sok` uses a conservative key containing the FEN, moves since the last pawn move or capture, and remaining depth. Start a fresh table when changing the root or model. Classify a returned value $v$ against the window $(\alpha_0,\beta_0)$ after lookup and before the move loop.

| Condition | Guarantee | Action on the next lookup |
|---|---|---|
| $v\leq\alpha_0$ | UPPER, $N_d\leq v$ | $\beta\gets\min(\beta,v)$ |
| $v\geq\beta_0$ | LOWER, $N_d\geq v$ | $\alpha\gets\max(\alpha,v)$ |
| Otherwise | EXACT, $N_d=v$ | Return immediately |

If $\alpha\geq\beta$ after tightening the window, the bound suffices for a cutoff. Node B above illustrates why storing 2 as exact would be wrong when the true value is 0.

A million tensor keys take 1,152 MB as `uint8` or 144 MB packed into bits. A million 64-bit fingerprints take 8 MB, with a risk of collisions. These estimates exclude the stored values and table overhead.

### Amdahl's law

If neural inference consumes a fraction $p$ of total time and the cache saves a fraction $h$ of those evaluations, neglecting lookup cost gives $T_{\mathrm{new}}/T=(1-p)+(1-h)p=1-ph$. The speedup is $1/(1-ph)$. At $p=0.95$ and $h=0.5$ it is about 1.90, approaching 20 as $h$ approaches 1.

### When should search stop?

The horizon effect appears when the evaluator sees a position halfway through an exchange. Let $E=c(s)V_\theta(s)$ and let $C(s)$ contain captures and promotions. Outside check in nonterminal positions, use $Q_0=E$. For $k>0$,

$$
Q_k(s)=\max\left(\{E(s)\}\cup\{-Q_{k-1}(T(s,a)):a\in C(s)\}\right).
$$

The *stand pat* score allows the search to stop at the current evaluation without choosing a specific quiet move. By construction $Q_k\ge E$, so $E\ge\beta$ permits a cutoff. In zugzwang every legal move may worsen the position.

In check, `qs` examines legal evasions without spending an optional tactical step. Stand pat is unavailable. Terminal checks always come first. A safety guard aborts at 64 recursive steps. Setting `q=None` disables the extension, whereas `q=0` still searches evasions.

Ignoring pruning and forced replies, the number of static evaluations at main depth $d$, tactical branching factor $c>1$ and budget $q$ is

$$
b^d\sum_{j=0}^q c^j=b^d\frac{c^{q+1}-1}{c-1}.
$$

With $b=35,c=4,d=q=3$, we get 3,644,375 evaluations including stand pat, with 2,744,000 leaves on the deepest level. Ordinary depth 6 would require 1,838,265,625 leaves.

### Why can deeper tactical search lower the score?

In the simplified recurrence without checks, define $\mathcal{T} f$ by substituting $f$ for $Q_{k-1}$. Negation gives $f\leq g\Rightarrow\mathcal{T} f\geq\mathcal{T} g$, so $\mathcal{T}^2$ preserves order. From $Q_0\leq Q_2\leq Q_1$ we obtain

$$
Q_0\leq Q_2\leq Q_4\leq\cdots\leq Q_5\leq Q_3\leq Q_1.
$$

A capture and recapture with static scores $(0,-1,-1)$ yield root values $(0,1,0)$. On a finite acyclic tree, the even and odd sequences meet once the entire tree is covered. The difference between two maxima is bounded by the largest componentwise difference, so $\lVert\mathcal{T}f-\mathcal{T}g\rVert_\infty\leq\lVert f-g\rVert_\infty$. This shows non-expansiveness. A general contraction argument would require a constant strictly below 1.

## Time management and optimisation

### Iterative deepening

Search depths 1, 2, 3 and beyond in order. Only a completed iteration may replace the current move. A legal fallback is available before the first iteration finishes. On timeout the engine raises `TidenUte`. Each `finally` block undoes its move as the stack unwinds. Returning zero on timeout would inject a fictitious draw into the search.

For a complete tree, the ratio of cumulative leaf counts to the cost of the final iteration is

$$
\frac{\sum_{k=1}^d b^k}{b^d}=\frac{b}{b-1}(1-b^{-d})\longrightarrow\frac b{b-1}.
$$

The asymptotic overhead is $1/(b-1)$, or 2.94% at $b=35$ and 100% at $b=2$. Searching the previous best move first can help or hurt pruning. In the queen trap, direct depth 3 without Q took 1,444 calls. Iterative deepening took 1,644 calls, rising to 1,666 when trying the previous best root move first.

Assume $N_d\approx Cb_{\mathrm{eff}}^d$. We estimate growth with $N_d/N_{d-1}$. The counts 43, 157 and 1,444 yield a geometric mean of $\sqrt{1444/43}\approx5.795$. This predicts 8,368 calls at depth 4. We observed 9,796. Effective branching varies both by depth and by position.

### Will the next iteration finish?

As a modelling exercise, assume $T_k=Cb^k\exp(\varepsilon_k)$ with independent zero-mean Gaussian noise of variance $\sigma^2$ on the log scale. Then $y_k=\log T_k=x_k^\top\beta+\varepsilon_k$, where $x_k=(1,k)^\top$ and $\beta=(\log C,\log b)^\top$. The earlier least-squares estimator applies.

$$
\mathbb{E}[T_*]=e^{x_*^\top\beta+\sigma^2/2},\qquad
P(T_*\le R)=\Phi\left(\frac{\log R-x_*^\top\beta}{\sigma}\right).
$$

With known parameters, a 95% chance of finishing requires $R\geq\exp(x_*^\top\beta+1.645\sigma)$. With $n>2$ observations, a fixed design and estimated residual standard deviation $s$, the one-sided 95% prediction limit is

$$
U=\exp\left(x_*^\top\widehat\beta+t_{0.95,n-2}s\sqrt{1+x_*^\top(X^\top X)^{-1}x_*}\right).
$$

The 1 under the square root accounts for the next observation's own noise. Few completed depths, dependent observations and interrupted searches can make these estimates unreliable. The deployed engine uses a deadline.

### Clocks with increment

Given time remaining $T_k$, an estimate of $n$ moves left to play and increment $I$, the idealised budget is $t_k=T_k/n+\lambda I$. After the move,

$$
T_{k+1}=(1-1/n)T_k+(1-\lambda)I,\qquad
T_k=T^*+(T_0-T^*)(1-1/n)^k,\quad T^*=n(1-\lambda)I.
$$

With $T_0=180,n=30,I=2,\lambda=0.7$, the first budget is 7.4 seconds and the fixed point is 18 seconds. For constant $n>1$, the deviation decays geometrically. The UCI implementation reserves a safety margin and caps the budget at the time available before the increment arrives.

### Allocating time to difficult moves

For positive weights $a_i$ and budget $T>0$, maximise $\sum_i a_i\log(1+t_i)$ subject to $\sum_i t_i\leq T$ and $t_i\geq0$. The Hessian is diagonal with entries $-a_i/(1+t_i)^2$. Strict concavity implies a unique optimum.

$$
\mathcal{L}=\sum_i a_i\log(1+t_i)-\lambda(\sum_i t_i-T)+\sum_i\mu_i t_i.
$$

The Karush–Kuhn–Tucker conditions require stationarity $a_i/(1+t_i)-\lambda+\mu_i=0$, nonnegative multipliers, feasibility and complementary slackness $\mu_i t_i=0$ and $\lambda(\sum_i t_i-T)=0$. Increasing utility means the optimum uses the entire budget.

$$
t_i^*=\max(0,a_i/\lambda-1),\qquad \sum_i t_i^*=T.
$$

For $(1,2,5,10)$ and 60 seconds, $\lambda=18/64$ gives allocations $(23,55,151,311)/9$ seconds. Changes in the best move across depths could help estimate $a_i$. This allocation rule remains a design exercise.

## Tournaments and statistics

### What did Q1 change?

Both variants use the same weights. They exchange colours in each opening. Q1 extends tactical lines while the baseline stops at the ordinary depth limit. The tournament calls search functions directly. A game that reaches 180 plies after the opening is adjudicated a draw. None of these 16 games hit that limit.

| Setting | Q1 wins / draws / losses | Baseline time per move | Q1 time per move | Records |
|---|---:|---:|---:|---|
| Depth 1, six pairs | 12 / 0 / 0 | 13.57 ms | 42.61 ms | [CSV](resultater/dybde1/partier.csv) · [PGN](resultater/dybde1/fjord.pgn) |
| 250 ms, two pairs | 4 / 0 / 0 | 250.71 ms | 250.62 ms | [CSV](resultater/tid_250ms/partier.csv) · [PGN](resultater/tid_250ms/fjord.pgn) |

At fixed depth Q1 used 3.14 times as much time per move. Under equal time limits the baseline completed 2.07 main plies on average, compared with 1.50 for Q1. The [move log](resultater/tid_250ms/trekk.csv) counts network calls from completed iterations only. Wall time also includes interrupted work.

**Limits of the evidence.** The openings were hand-picked. The two timed openings also appear in the fixed-depth experiment. Pooling the games as 16 independent observations would ignore both the shared openings and the different budgets. Fjord has no external Elo calibration yet.

### From points to Elo

Let $W,D,L$ denote Q1's wins, draws and losses. The observed score fraction is $\hat p=(W+D/2)/(W+D+L)$. Define $\Delta=R_{\mathrm{Q1}}-R_{\mathrm{base}}$ and $\gamma=\ln(10)/400$. The logistic Elo model gives

$$
p=\frac{1}{1+10^{-\Delta/400}}=\frac{1}{1+e^{-\gamma\Delta}},
\quad\frac{p}{1-p}=10^{\Delta/400},
\quad\Delta=400\log_{10}\frac{p}{1-p}.
$$

Changing sides gives $p(-\Delta)=1-p(\Delta)$. Score fractions of 0.50, 0.60, 0.75, 0.90 and 0.99 imply differences of approximately 0, 70, 191, 382 and 798 Elo. At either endpoint the inverse has no finite value. A perfect observed score therefore yields no finite plug-in rating difference.

### Maximum likelihood and Fisher information

For a simple uncertainty model, assume independent games with no draws. Then $Y_i\sim\mathrm{Bernoulli}(p)$, $W=\sum_iY_i$ and $N=W+L$. The likelihood is proportional to $p^W(1-p)^{N-W}$. Since $p'=\gamma p(1-p)$,

$$
\begin{aligned}
\ell&=W\log p+(N-W)\log(1-p),\\
\ell'&=\gamma(W-Np),\\
\ell''&=-N\gamma^2p(1-p).
\end{aligned}
$$

For $0<W<N$ the log-likelihood has a unique maximum at $\hat p=W/N$. With $W=N$ it increases for every finite $\Delta$. Fisher information is $\mathcal{I}=-\mathbb{E}\ell''=N\gamma^2p(1-p)$. The Cramér–Rao bound for regular unbiased estimators is $\mathrm{Var}(\widehat\Delta)\geq1/\mathcal{I}$. In the interior, the maximum likelihood estimator has approximate standard error

$$
\mathrm{SE}\approx\frac{1}{\gamma\sqrt{Np(1-p)}}.
$$

A 95% interval with an approximate margin of 50 Elo requires $N\geq(1.96/(50\gamma))^2/[p(1-p)]$. Information per game peaks at $p=0.5$, which favours evenly matched opponents. The normal approximation can be poor near the endpoints.

### How much evidence do six opening pairs provide?

Under a null model of independent decisive pairs with equally likely directions, the chance that Q1 wins all six pairs is $2^{-6}=0.015625$. A two-sided sign test gives 0.03125. Two wins in two pairs give 0.5, illustrating the limited resolution of the smaller experiment. Neither experiment sampled randomly from a defined population of openings.

[The analysis script](statistikk.py) resamples whole opening pairs. When every pair has the same score, all bootstrap replicates are identical. Such an interval cannot capture uncertainty about unseen openings.

### A Bayesian example with a perfect score

Under the simplified Bernoulli model, a uniform $\mathrm{Beta}(1,1)$ prior and likelihood $p^W(1-p)^L$ yield

$$
p\mid W,L\sim\mathrm{Beta}(W+1,L+1),\qquad
\mathbb{E}[p\mid W,L]=\frac{W+1}{W+L+2}.
$$

After 12 wins the posterior mean score is $13/14$. Transforming it gives about 446 Elo. The cumulative distribution function of $\mathrm{Beta}(13,1)$ is $p^{13}$, so the central 95% interval runs from $0.025^{1/13}$ to $0.975^{1/13}$. Transforming the endpoints gives approximately 194 to 1,084 Elo. This wide interval illustrates uncertainty under the assumed model. It does not establish an external rating for Fjord.

Log-odds are nonlinear. Writing $\psi$ for the logarithmic derivative of the gamma function, the posterior mean of the rating difference itself is

$$
\mathbb{E}[\Delta\mid W,L]=\frac{400}{\ln10}[\psi(W+1)-\psi(L+1)].
$$

This follows by differentiating the logarithm of the beta integral with respect to both shape parameters and subtracting. For 12 wins and no losses, the result is about 539 Elo. The difference from 446 illustrates why transforming a mean and averaging a transformation give different answers.

## Code map and limitations

| Topic | Implementation |
|---|---|
| Checkmate, baseline models and CNN | [01](notebooks/Sjakk_01.ipynb) · [CNN](notebooks/Sjakk_CNN_Colab.ipynb) · [NumPy](grunnlag.py) |
| Hybrid model, ResNet and teacher scores | [29](notebooks/Sjakk_29_Hybrid.ipynb) · [31](notebooks/Sjakk_31_ResNet.ipynb) · [32](notebooks/Sjakk_32_Stockfish.ipynb) |
| Move selection, search and caching | [33–34](notebooks/Sjakk_34_Trekkvalg.ipynb) · [35](notebooks/Sjakk_35_AlphaBeta.ipynb) · [36](notebooks/Sjakk_36_Transposisjoner.ipynb) |
| Tactics and time management | [37](notebooks/Sjakk_37_Quiescence.ipynb) · [38](notebooks/Sjakk_38_Iterativ_fordypning.ipynb) |
| UCI and interactive play | [39 UCI](notebooks/Sjakk_39_UCI.ipynb) · [39 with controls](notebooks/Sjakk_39_Spill.ipynb) · [Terminal](spill.py) |
| Experiments | [40](notebooks/Sjakk_40_Turnering.ipynb) · [Results](resultater/) · [Earlier runs](eksperimenter/) |
| Verification | [Tests](test_fjord.py) · [CI workflow](.github/workflows/test.yml) |

**UCI.** Start `python fjord.py` as a separate process. Write `uci`, `isready`, `position startpos moves e2e4` and `go movetime 500` on separate lines. Watch for `uciok`, `readyok` and `bestmove`. Moves use coordinate notation. The engine flushes its output so the client can read replies immediately. The main thread can receive `stop` while a worker searches a board copy. A shared `Event` signals cancellation and `join` waits for cleanup.

**Scope.** Timed play uses Q1 and iterative deepening. The transposition table is a separate experiment. Fjord handles automatic draws but does not claim draws by threefold repetition or the 50-move rule. Pondering and Chess960 are unsupported. See the [usage guide](docs/USAGE.md) to load different weights or repeat the experiments.
