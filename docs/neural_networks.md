# Neural networks

[Fjord](../README.md) · [All guides](../README.md#documentation) · [Previous · Mathematical foundations](mathematics.md) · [Next · Search algorithms](search_algorithms.md)

**How does a board tensor become a position score?** Follow the data from [board encoding](mathematics.md#from-five-material-differences-to-18-planes) through the residual blocks in [fjord.py](../fjord.py). The [training script](../tren.py) uses AdamW and the two targets compared in [Experiments](experiments.md#data-and-validation).

## Training the model

### Mini-batches and equal weighting by game

At fixed parameters, let $`g_{i}=\nabla\ell_{i}`$ and $`\Sigma=N^{-1}\sum_{i}(g_{i}-\bar g)(g_{i}-\bar g)^{\top}`$. The mean of $`B`$ independent uniform draws has expectation $`\bar g`$ and covariance $`\Sigma/B`$. Without replacement the cross-covariance between different draws is $`-\Sigma/(N-1)`$. Summing the $`B`$ diagonal terms and $`B(B-1)`$ cross terms gives

```math
\mathrm{Cov}(\widehat g_{B})=\frac{N-B}{N-1}\frac{\Sigma}{B}.
```

The variance vanishes at $`B=N`$. This calculation assumes fixed gradients. In a shuffled epoch the parameters change after each batch, so the next gradient depends on previous updates.

To give each game the same total weight, assign each position $`\alpha_{i}=1/n_{g(i)}`$, where $`n_{g}`$ counts retained positions in game $`g`$. For $`S=\sum_{i}\alpha_{i}`$ and independent uniform draws with replacement,

```math
L=\frac{1}{S}\sum_{i}\alpha_{i}\ell_{i},\qquad
\widehat g=\frac{N}{BS}\sum_{j=1}^{B}\alpha_{I_{j}}g_{I_{j}}.
```

Each summand has expectation $`S\nabla L/N`$. Dividing by the sum of the sampled weights can introduce bias. With $`B=1`$, weights $`(1,3)`$ and gradients $`(0,4)`$, the expected estimate is 2, whereas the target is 3. The early notebooks explore equal game weights. [The current training script](../tren.py) uses mean squared error per sampled position.

### Dropout, batch normalisation and AdamW

With independent masks $`M_{j}\sim\mathrm{Bernoulli}(1-p)`$, define $`\tilde x_{j}=M_{j}x_{j}/(1-p)`$. Then $`\mathbb{E}[\tilde x_{j}]=x_{j}`$ and its variance is $`px_{j}^{2}/(1-p)`$. In linear regression the bias–variance identity gives

```math
\mathbb{E} L_{\mathrm{drop}}=\frac{\lVert Y-Xw\rVert^{2}}{N}
+\frac{p}{1-p}\sum_{j} w_{j}^{2}\left(\frac{1}{N}\sum_{i} x_{ij}^{2}\right).
```

If every feature has empirical second moment 1, the penalty is ridge regularisation with coefficient $`p/(1-p)`$ under this loss convention. Nonlinear hidden layers break the simple equivalence.

Batch normalisation applies $`\gamma(x-\mu)/\sqrt{v+\epsilon}+\beta`$ per channel. Training estimates moments from the batch. During inference `eval()` uses running statistics and disables dropout.

AdamW maintains $`m_{t}=\beta_{1}m_{t-1}+(1-\beta_{1})g_{t}`$ and $`v_{t}=\beta_{2}v_{t-1}+(1-\beta_{2})g_{t}^{2}`$. Dividing by $`1-\beta_{1}^{t}`$ and $`1-\beta_{2}^{t}`$ corrects for zero initialisation. With decoupled weight decay the update becomes

```math
\theta_{t}=(1-\eta\lambda)\theta_{t-1}-\eta\,\frac{\widehat m_{t}}{\sqrt{\widehat v_{t}}+\epsilon}.
```

## Convolutions and residual networks

### How can a filter detect a knight fork?

A filter across multiple input channels computes cross-correlation. Let $`s`$ denote stride and $`p`$ zero padding. Values outside the board are zero.

```math
Z_{fij}=b_{f}+\sum_{c,m,n}K_{fcmn}X_{c,si+m-p,sj+n-p}.
```

The number of output rows is $`\lfloor(H+2p-k_{h})/s\rfloor+1`$, with the analogous formula for columns. A $`3\times3`$ filter with unit stride produces a $`6\times6`$ map without padding. With $`p=1`$ the output keeps all eight rows and columns. A $`1\times1`$ filter applies the same affine transformation $`Wx_{ij}+b`$ to the channels at each square.

ReLU computes $`\max(0,z)`$. Its derivative is 1 for positive inputs and 0 for negative inputs. At zero we choose the subgradient 0. Two small detectors illustrate what this operation can represent.

- A vertical filter $`(1,1)^{\top}`$ with bias $`-1`$ on the white pawn plane detects two white pawns on adjacent ranks of the same file.
- A $`5\times5`$ filter puts a unit weight on a white knight in the centre, a black king two rows up and one column left, and a black queen two rows up and one column right. Bias $`-2`$ followed by ReLU yields 1 only when all three match. [The NumPy example](../grunnlag.py) checks e4, d6 and f6. Other orientations require different patterns.

### From a linear operator to backpropagation

Without bias, $`T_{K}`$ is linear in the input. Adding a bias makes it affine. For a filter with rows $`(a,b)`$ and $`(c,d)`$ and a flattened $`3\times3`$ input in row-major order, the matrix is

```math
M_{K}=\begin{pmatrix}
a&b&0&c&d&0&0&0&0\\
0&a&b&0&c&d&0&0&0\\
0&0&0&a&b&0&c&d&0\\
0&0&0&0&a&b&0&c&d
\end{pmatrix}.
```

There are 20 structural zeros and four shared parameters. Let $`G=\nabla_{Z} L`$. Reindexing the Frobenius inner product $`\langle T_{K}X,G\rangle_{F}`$ with $`r=i+m`$ and $`q=j+n`$ gives the gradients for unit stride and no padding.

```math
\begin{aligned}
(\nabla_{X} L)_{crq}&=(T_{K}^{\ast}G)_{crq}=\sum_{f,m,n}K_{fcmn}G_{f,r-m,q-n},\\
(\nabla_{K} L)_{fcmn}&=\sum_{i,j}G_{fij}X_{c,i+m,j+n},\qquad
(\nabla_{b} L)_{f}=\sum_{i,j}G_{fij}.
\end{aligned}
```

Here $`G`$ is zero outside its domain. Each shared weight receives contributions from all spatial positions and, during batch training, all examples.

### The deployed model

Ten successive local derivatives of 0.2 with unit weights scale the gradient by $`0.2^{10}=1.024\cdot10^{-7}`$. A residual block $`y=x+F(x)`$ has Jacobian $`I+J_{F}`$. The identity term gives the gradient a direct path through the addition. Fjord applies ReLU inside each block and leaves the sum unactivated.

| Stage | Output per board | Trainable parameters |
|---|---|---:|
| 18 → 32 convolution and batch normalisation | 32 × 8 × 8 | 5,248 |
| Four blocks with two convolutions and two normalisations each | 32 × 8 × 8 | 74,240 |
| 1 × 1 convolution from 32 channels to 4, with normalisation | 4 × 8 × 8 | 136 |
| Flatten and fully connected layer | 64 | 16,448 |
| Dropout at 0.3 and output layer | 1 | 65 |
| **Total** | | **96,137** |

A convolution without bias has $`C_{\mathrm{out}}C_{\mathrm{in}}k_{h}k_{w}`$ weights. Batch normalisation adds two trainable values per channel. Nine $`3\times3`$ layers give a theoretical receptive field of width $`1+9(3-1)=19`$, bounded by the board. Flattening preserves square identity for the final layers.

```math
V_{\theta}(s)=\tanh\left(\frac{M(s)}{7.5646}+f_{\theta}(X_{s})\right).
```

The final layer starts with zero weights and bias, so the initial prediction comes entirely from material. Training learns a correction before the final tanh. Piece values stay fixed. See the [hybrid model](../notebooks/Sjakk_29_Hybrid.ipynb) and [residual experiment](../notebooks/Sjakk_31_ResNet.ipynb).

---

[Fjord](../README.md) · [All guides](../README.md#documentation) · [Previous · Mathematical foundations](mathematics.md) · [Next · Search algorithms](search_algorithms.md)
