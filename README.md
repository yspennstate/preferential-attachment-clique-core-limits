# Early clique cores survive: an integrable limit representation and an environment obstruction in negative-offset preferential attachment

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Summary
This repository contains the LaTeX manuscript, vector figures, and standalone Python verification script (`verify.py`) establishing the $L^1$ clique-core limit representation and Beta-environment obstruction for $r$-clique counts ($4 \le r \le m + 1$) in sequential negative-offset affine preferential attachment ($m \ge 3$, $-m < \delta < 0$):
1. **Core representation:** $L^1$ convergence $K_{r,n}/H_n \to L_r = (m)_{\underline{k}} \sum_{|S|=k} C(S) \prod_{i \in S} Z_i$ when $k\beta \le 1$ with explicit core-truncation rate $O(M^{-(r-3)\beta})$, and almost-sure / $L^1$ convergence to an unbounded integer-valued limit when $k\beta > 1$.
2. **Residual early-edge obstruction:** Varying row~$3$ alone yields a strictly concave quadratic dependence on $M_{13}$, proving $L_r$ is not $\cB$-measurable.
3. **Single-index Beta series analysis:** Identification of the Dey--Terlov Open Question~8.5 series as a non-atomic power sum $c_k^{-1}\sum_{i=1}^\infty Z_i^k$, ruling it out in the bounded-count regime $k\beta > 1$ and obstructing coupling-level equality for $k\beta \le 1$.

## Contents
- `main.tex` / `main.pdf` — self-contained manuscript.
- `figures/phase_and_obstruction.pdf`, `figures/finite_n_comparison.pdf` — vector figures.
- `verify.py` — standalone reproducible verification script (`python verify.py`, seed `1760398`, `rc=0`).
