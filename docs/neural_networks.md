# Neural networks

[Fjord](../README.md) · [All guides](../README.md#documentation) · [Previous · Mathematical foundations](mathematics.md) · [Next · Search algorithms](search_algorithms.md)

**How does a board tensor become a position score?** Follow the data from [board encoding](mathematics.md#from-five-material-differences-to-18-planes) through the residual blocks in [fjord.py](../fjord.py). The [training script](../tren.py) uses AdamW and the two targets compared in [Experiments](experiments.md#data-and-validation).

## Training the model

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

Each summand has expectation $S\nabla L/N$. Dividing by the sum of the sampled weights can introduce bias. With $B=1$, weights $(1,3)$ and gradients $(0,4)$, the expected estimate is 2, whereas the target is 3. The early notebooks explore equal game weights. [The current training script](../tren.py) uses mean squared error per sampled position.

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
- A $5\times5$ filter puts a unit weight on a white knight in the centre, a black king two rows up and one column left, and a black queen two rows up and one column right. Bias $-2$ followed by ReLU yields 1 only when all three match. [The NumPy example](../grunnlag.py) checks e4, d6 and f6. Other orientations require different patterns.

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

The final layer starts with zero weights and bias, so the initial prediction comes entirely from material. Training learns a correction before the final tanh. Piece values stay fixed. See the [hybrid model](../notebooks/Sjakk_29_Hybrid.ipynb) and [residual experiment](../notebooks/Sjakk_31_ResNet.ipynb).

---

[Fjord](../README.md) · [All guides](../README.md#documentation) · [Previous · Mathematical foundations](mathematics.md) · [Next · Search algorithms](search_algorithms.md)
