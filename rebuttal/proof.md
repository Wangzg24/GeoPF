In the paper, we have theoretically proven that the three points are not collinear. Next, we will provide more evidence of this non-collinearity.

**First**, we extend the rank test in Section 6.6 to four task settings, where the rank is always 2, indicating no degeneration. 

**Moreover**, across all task settings (1000 episodes), cross-domain scenarios (FewRel1.0/SemEval), and early/middle/late training statistics (Table 1), the minimum normalized triangle area (MA = $\min(\frac{\sqrt{\rVert a \rVert^2 \rVert b \rVert^2-(a^{\top}b)^2}} {\rVert a \rVert \rVert b \rVert + \varepsilon})$, where $a$ and $b$ are edge vectors.) and the minimum singular value of the edge matrix (MS = $\sigma_{\min}(M = [a^{\top}, b^{\top}]^{\top})$ ) are both significantly greater than 0, while the backoff trigger probability (MA < 1e-6) remains 0. This shows that the backoff mechanism isn’t the source of GCLP’s gains, but only an implementation-level stability safeguard. 

Table 1: MA/MS under different random seeds (S).
|Model|3-way-1-shot|5-way-1-shot|7-way-1-shot|9-way-1-shot|
|-|-|-|-|-|
|S1|0.87/10.23|0.87/9.23|0.86/9.89|0.90/8.13|
|S2|0.86/10.25|0.89/9.21|0.86/9.86|0.90/8.09|
|S3|0.87/10.27|0.87/9.24|0.86/9.92|0.91/8.09|
|S3-SemEval|0.86/10.32|0.88/9.25|0.87/9.96|0.89/8.07|
|S3-Early|0.74/12.46|0.76/12.87|0.75/12.35|0.8/12.15|
|S3-Middle|0.81/11.56|0.83/10.53|0.82/11.23|0.86/9.97|
|S3-Late|0.89/10.28|0.88/9.27|0.89/9.95|0.92/8.11|

**Further**, we determined the shape of the triangle by: $a^2 + b^2 > c^2$ being an acute triangle, $a^2 + b^2 = c^2$ being a right triangle, and $a^2 + b^2 < c^2$ being an obtuse triangle, where $a^2$, $b^2$, and $c^2$ are the squares of the three sides after sorting. The results show that, under the four OSC task settings, the triangle formed by the three feature sources is always an acute triangle.

**Finally**, under two random seeds (1000 episodes) per task, we force 10 degenerate iterations and observe the same accuracy as without degeneration, indicating that this treatment doesn’t significantly impair performance.
