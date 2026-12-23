# Mathematical foundations

[Fjord](../README.md) · [All guides](../README.md#documentation) · [Next · Neural networks](neural_networks.md)

**What can five piece counts tell us, and what information do they lose?** Run `python grunnlag.py` from the repository root to recover piece values and check the gradients. The [next chapter](neural_networks.md) uses these derivatives to train a network.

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

[The NumPy exercise](../grunnlag.py) generates synthetic material differences and estimates the known piece values. Here $X$ is the design matrix and the scale is $c=10$.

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

## Gradients and numerical checks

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

---

[Fjord](../README.md) · [All guides](../README.md#documentation) · [Next · Neural networks](neural_networks.md)
