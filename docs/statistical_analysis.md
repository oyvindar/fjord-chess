# Statistical analysis

[Fjord](../README.md) · [All guides](../README.md#documentation) · [Previous · Search algorithms](search_algorithms.md) · [Next · Experiments](experiments.md)

**How much uncertainty is there in the reported results?** For context, see the [experimental design](experiments.md) and [measured scores](experiments.md#what-did-q1-change). The bootstrap below compares errors by game. For engine matches, the resampling unit is an opening pair.

## Validation uncertainty

### Paired bootstrap

Let $D_g$ be the mean squared error of A minus that of B in game $g$. Draw $G$ entire games with replacement and calculate $\bar D^*$ per replicate. The 2.5th and 97.5th percentiles form a percentile interval. Positive differences favour B.

$$
P(g\text{ omitted})=(1-1/G)^G\to e^{-1},\qquad
\mathrm{Var}^{\ast}(\bar D^{\ast})=\frac{1}{G^2}\sum_g(D_g-\bar D)^2.
$$

On average, about 63.2% of the games appear at least once in a large bootstrap sample. With independent games and finite variance, standard error scales as $1/\sqrt G$. Reducing uncertainty tenfold requires roughly a hundred times as many games.

## Time management and optimisation

### Will the next iteration finish?

As a modelling exercise, assume $T_k=Cb^k\exp(\varepsilon_k)$ with independent zero-mean Gaussian noise of variance $\sigma^2$ on the log scale. Then $y_k=\log T_k=x_k^\top\beta+\varepsilon_k$, where $x_k=(1,k)^\top$ and $\beta=(\log C,\log b)^\top$. Apply the [least-squares estimator](mathematics.md#when-can-we-solve-for-the-weights-directly) to the log times.

$$
\mathbb{E}[T_\ast]=e^{x_*^\top\beta+\sigma^2/2},\qquad
P(T_\ast\le R)=\Phi\left(\frac{\log R-x_*^\top\beta}{\sigma}\right).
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

## Rating differences and uncertainty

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

[The analysis script](../statistikk.py) resamples whole opening pairs. When every pair has the same score, all bootstrap replicates are identical. Such an interval cannot capture uncertainty about unseen openings.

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

---

[Fjord](../README.md) · [All guides](../README.md#documentation) · [Previous · Search algorithms](search_algorithms.md) · [Next · Experiments](experiments.md)
