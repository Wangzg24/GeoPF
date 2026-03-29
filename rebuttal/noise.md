We theoretically demonstrate that when external information is lightly perturbed (the most likely source of noise in reality) and the three-point configuration is non-degenerate, the prototype perturbation is locally bounded and less likely to be directly dominated by a noisy external source.

**Proposition: Local stability of the entity-anchored geometric prototype under external noise.**

Let
```math
e_1=s_i^{global}-s_i^{entity},\qquad
e_2=r_i-s_i^{entity},
```

and let the class prototype be defined by (the Eq. (8) in the paper)
```math
C_i = s_i^{entity}+c_xu+c_yv,
```
where

```math
u=\frac{e_1}{\|e_1\|_2},\qquad
v=\frac{e_2-\langle e_2,u\rangle u}{\|e_2-\langle e_2,u\rangle u\|_2},
```

```math
c_x=\frac{a}{2},\qquad
c_y=\frac{b^2+c^2-ab}{2c},
```
with
```math
a=\|e_1\|_2,\qquad
b=\langle e_2,u\rangle,\qquad
c=\langle e_2,v\rangle .
```

Assume that only the external-information feature is perturbed:
```math
\tilde r_i = r_i+\varepsilon,
\qquad
\tilde e_2=e_2+\varepsilon,
```
while $\(s_i^{entity}\)$ and $\(s_i^{global}\)$ remain fixed. If the three-point configuration is non-degenerate (which has been proved), i.e.
```math
|c| \ge \delta > 0,
```
then there exists a constant ($L_{\delta}>0$), depending only on the local geometric condition number, such that for sufficiently small ($\|\varepsilon\|_2$),

```math
\|C_i(\tilde r_i)-C_i(r_i)\|_2 \le L_{\delta} \|\varepsilon\|_2
```

Therefore, under mild external perturbations and away from degeneracy, the GCLP prototype is locally stable with respect to noise on the external-information source.

**Proof**

Since $\(s_i^{entity}\)$ and $\(s_i^{global}\)$ are fixed, the perturbation enters the prototype only through

```math
e_2 \mapsto \tilde e_2=e_2+\varepsilon.
```

In particular, the anchor term $\(s_i^{entity}\)$ is unchanged. Moreover, $\(c_x=a/2\)$ depends only on

```math
a=\|e_1\|_2=\|s_i^{global}-s_i^{entity}\|_2,
```
so $\(c_x\)$ is invariant to perturbations on $\(r_i\)$.

Hence the prototype perturbation is entirely induced by the geometric correction term:

```math
C_i(\tilde r_i)-C_i(r_i)=
c_x(\tilde u-u)+\tilde c_y \tilde v-c_y v.
```

Because $\(e_1\)$ is fixed, we have $\(\tilde u=u\)$, and thus

```math
C_i(\tilde r_i)-C_i(r_i)=\tilde c_y \tilde v-c_y v.
```

Now consider the mapping

```math
F(e_2)=c_y(e_2)\,v(e_2).
```

When $\(|c|\ge \delta>0\)$, the denominator in $\(c_y\)$ is bounded away from zero, and the Gram structure induced by $\((e_1,e_2)\)$ remains well-conditioned. Therefore, $\(F\)$ is locally Lipschitz on this non-degenerate region. Consequently, there exists $\(L_\delta>0\)$ such that

```math
\|F(\tilde e_2)-F(e_2)\|_2
\le
L_{\delta} \|\tilde e_2-e_2\|_2 =
L_{\delta} \|\varepsilon\|_2
,
```
which yields

```math
\|C_i(\tilde r_i)-C_i(r_i)\|_2
\le
L_\delta \|\varepsilon\|_2 
```
This proves the local boundedness of the prototype perturbation.
