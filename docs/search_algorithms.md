# Search algorithms

[Fjord](../README.md) · [All guides](../README.md#documentation) · [Previous · Neural networks](neural_networks.md) · [Next · Statistical analysis](statistical_analysis.md)

**How does the engine decide which moves to examine?** Run [the queen trap](../eksempel.py) with `python eksempel.py`. The evaluation in [the deployed model](neural_networks.md#the-deployed-model) is from White’s perspective. Search changes the sign when Black is to move.

## Negamax and pruning

### From White's perspective to the side to move

Define $`c(s)=1`$ for White to move and $`-1`$ for Black. Minimax $`V_{d}`$ maximises for White and minimises for Black. Let $`N_{d}=c(s)V_{d}`$. For any legal move $`a`$, write $`s'=T(s,a)`$. Since $`c(s')=-c(s)`$ and $`-\min x=\max(-x)`$, induction on depth gives

```math
N_{0}(s)=c(s)V_{\theta}(s),\qquad
N_{d}(s)=\max_{a\in A(s)}[-N_{d-1}(T(s,a))].
```

Each candidate's value is the negative of its child's score. Only an optimal move attains the parent's value. Terminal checks precede depth checks. Draws score 0 and checkmate against the side to move scores $`-2`$, outside the network's range. The engine gives every forced mate the same winning score regardless of distance.

### Why is a cutoff safe?

At a MAX node, additional moves can only raise the maximum or leave it unchanged. Once a candidate reaches $`\beta`$, a MIN ancestor already has an alternative at least as good for MIN. The argument reverses at a MIN node with threshold $`\alpha`$. Negating scores reverses the order, so Negamax passes $`(-\beta,-\alpha)`$ to its child.

Each row below is a MIN node with two MAX children. The root chooses the largest row value.

| Node | Leaf pairs | Exact value | What the search learns in order A, B, C |
|---|---|---:|---|
| A | (3,5), (6,9) | 5 | Seeing 6 makes 9 unnecessary |
| B | (1,2), (0,−1) | 0 | The first pair proves an upper bound of 2 |
| C | (7,4), (8,6) | 7 | Seeing 8 makes 6 unnecessary |

The root score is 7 after reading 8 of 12 leaves. Ordering the rows C, A, B takes 7 leaves. Fjord prioritises promotions, captures and checks. Sorting costs time and can increase the number of nodes in some positions.

### How many leaves must we evaluate?

In a full, perfectly ordered tree, $`P_{d},C_{d},A_{d}`$ count leaves below principal variation, cut and all nodes. Each count starts at 1 for depth zero.

```math
P_{d}=P_{d-1}+(b-1)C_{d-1},\qquad C_{d}=A_{d-1},\qquad A_{d}=bC_{d-1}.
```

Thus $`C_{d}=b^{\lfloor d/2\rfloor}`$. Summing even and odd terms separately gives

```math
P_{d}=b^{\lceil d/2\rceil}+b^{\lfloor d/2\rfloor}-1.
```

At $`b=35,d=8`$ the ideal count is 3,001,249 leaves versus 2,251,875,390,625 for exhaustive search. Worst-case work remains of order $`b^{d}`$.

## Caching and tactical search

### What can we reuse?

The move orders `Nf3 Nf6 g3` and `g3 Nf6 Nf3` produce identical network inputs but different half-move clocks. After checking terminal rules, a fixed network in evaluation mode can reuse the static score. A subtree's value can also depend on depth, repetition history and proximity to an automatic draw.

[Notebook 36](../notebooks/Sjakk_36_Transposisjoner.ipynb) explores both caches. The reference function `tt_sok` uses a conservative key containing the FEN, moves since the last pawn move or capture, and remaining depth. Start a fresh table when changing the root or model. Classify a returned value $`v`$ against the window $`(\alpha_{0},\beta_{0})`$ after lookup and before the move loop.

| Condition | Guarantee | Action on the next lookup |
|---|---|---|
| $`v\leq\alpha_{0}`$ | UPPER, $`N_{d}\leq v`$ | $`\beta\gets\min(\beta,v)`$ |
| $`v\geq\beta_{0}`$ | LOWER, $`N_{d}\geq v`$ | $`\alpha\gets\max(\alpha,v)`$ |
| Otherwise | EXACT, $`N_{d}=v`$ | Return immediately |

If $`\alpha\geq\beta`$ after tightening the window, the bound suffices for a cutoff. Node B above illustrates why storing 2 as exact would be wrong when the true value is 0.

A million tensor keys take 1,152 MB as `uint8` or 144 MB packed into bits. A million 64-bit fingerprints take 8 MB, with a risk of collisions. These estimates exclude the stored values and table overhead.

### Amdahl's law

If neural inference consumes a fraction $`p`$ of total time and the cache saves a fraction $`h`$ of those evaluations, neglecting lookup cost gives $`T_{\mathrm{new}}/T=(1-p)+(1-h)p=1-ph`$. The speedup is $`1/(1-ph)`$. At $`p=0.95`$ and $`h=0.5`$ it is about 1.90, approaching 20 as $`h`$ approaches 1.

### When should search stop?

The horizon effect appears when the evaluator sees a position halfway through an exchange. Let $`E=c(s)V_{\theta}(s)`$ and let $`C(s)`$ contain captures and promotions. Outside check in nonterminal positions, use $`Q_{0}=E`$. For $`k>0`$,

```math
Q_{k}(s)=\max\left(\{E(s)\}\cup\{-Q_{k-1}(T(s,a)):a\in C(s)\}\right).
```

The *stand pat* score allows the search to stop at the current evaluation without choosing a specific quiet move. By construction $`Q_{k}\ge E`$, so $`E\ge\beta`$ permits a cutoff. In zugzwang every legal move may worsen the position.

In check, `qs` examines legal evasions without spending an optional tactical step. Stand pat is unavailable. Terminal checks always come first. A safety guard aborts at 64 recursive steps. Setting `q=None` disables the extension, whereas `q=0` still searches evasions.

Ignoring pruning and forced replies, the number of static evaluations at main depth $`d`$, tactical branching factor $`c>1`$ and budget $`q`$ is

```math
b^{d}\sum_{j=0}^{q} c^{j}=b^{d}\frac{c^{q+1}-1}{c-1}.
```

With $`b=35,c=4,d=q=3`$, we get 3,644,375 evaluations including stand pat, with 2,744,000 leaves on the deepest level. Ordinary depth 6 would require 1,838,265,625 leaves.

### Why can deeper tactical search lower the score?

In the simplified recurrence without checks, define $`\mathcal{T} f`$ by substituting $`f`$ for $`Q_{k-1}`$. Negation gives $`f\leq g\Rightarrow\mathcal{T} f\geq\mathcal{T} g`$, so $`\mathcal{T}^{2}`$ preserves order. From $`Q_{0}\leq Q_{2}\leq Q_{1}`$ we obtain

```math
Q_{0}\leq Q_{2}\leq Q_{4}\leq\cdots\leq Q_{5}\leq Q_{3}\leq Q_{1}.
```

A capture and recapture with static scores $`(0,-1,-1)`$ yield root values $`(0,1,0)`$. On a finite acyclic tree, the even and odd sequences meet once the entire tree is covered. The difference between two maxima is bounded by the largest componentwise difference, so $`\lVert\mathcal{T}f-\mathcal{T}g\rVert_{\infty}\leq\lVert f-g\rVert_{\infty}`$. This shows non-expansiveness. A general contraction argument would require a constant strictly below 1.

## Time management and optimisation

### Iterative deepening

Search depths 1, 2, 3 and beyond in order. Only a completed iteration may replace the current move. A legal fallback is available before the first iteration finishes. On timeout the engine raises `TidenUte`. Each `finally` block undoes its move as the stack unwinds. Returning zero on timeout would inject a fictitious draw into the search.

For a complete tree, the ratio of cumulative leaf counts to the cost of the final iteration is

```math
\frac{\sum_{k=1}^{d} b^{k}}{b^{d}}=\frac{b}{b-1}(1-b^{-d})\longrightarrow\frac b{b-1}.
```

The asymptotic overhead is $`1/(b-1)`$, or 2.94% at $`b=35`$ and 100% at $`b=2`$. Searching the previous best move first can help or hurt pruning. In the queen trap, direct depth 3 without Q took 1,444 calls. Iterative deepening took 1,644 calls, rising to 1,666 when trying the previous best root move first.

Assume $`N_{d}\approx Cb_{\mathrm{eff}}^{d}`$. We estimate growth with $`N_{d}/N_{d-1}`$. The counts 43, 157 and 1,444 yield a geometric mean of $`\sqrt{1444/43}\approx5.795`$. This predicts 8,368 calls at depth 4. We observed 9,796. Effective branching varies both by depth and by position.

See [the timing model](statistical_analysis.md#will-the-next-iteration-finish) for an alternative to a fixed deadline.

## Communicating with the engine

**UCI.** Start `python fjord.py` as a separate process. Write `uci`, `isready`, `position startpos moves e2e4` and `go movetime 500` on separate lines. Watch for `uciok`, `readyok` and `bestmove`. Moves use coordinate notation. The engine flushes its output so the client can read replies immediately. The main thread can receive `stop` while a worker searches a board copy. A shared `Event` signals cancellation and `join` waits for cleanup.

**Scope.** Timed play uses Q1 and iterative deepening. The transposition table is a separate experiment. Fjord handles automatic draws but does not claim draws by threefold repetition or the 50-move rule. Pondering and Chess960 are unsupported. See the [usage guide](USAGE.md) to load different weights or repeat the experiments.

---

[Fjord](../README.md) · [All guides](../README.md#documentation) · [Previous · Neural networks](neural_networks.md) · [Next · Statistical analysis](statistical_analysis.md)
