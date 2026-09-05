## (a)
$$
p = \sigma(\theta) = \frac{1}{1+e^{-\theta}}, 
e^{-\theta} = \frac{1}{p} - 1 
$$
$$
\begin{aligned}
Z_i &= r(A_i) \nabla_\theta \log \pi_\theta(A_i) \\
&= r(A_i) \frac{\nabla_\theta \pi_\theta(A_i)}{\pi_\theta(A_i)}
\end{aligned}
$$
$$
\nabla_\theta \pi_\theta(A=1) = \frac{e^{-\theta}}{(1+e^{-\theta})^{2}}
$$
$$
\begin{aligned}
\mathbb{E}[Z] &=p(A=1)Z(A=1) + p(A=0)Z(A=0) \\
&=p*Z(A=1) \\
&= p - p^2
\end{aligned} 
$$
$$
\begin{aligned}
\mathbb{E}[Z^2] &= p(A=1)[Z(A=1)]^2 + p(A=0)[Z(A=0)]^2 \\
&= p(A=1)[Z(A=1)]^2 \\ 
&= \frac{(\frac{1}{p}-1)^2}{(\frac{1}{p})^3}
\end{aligned}
$$
$$
\begin{aligned}
Var_{base} &= \frac{\mathbb{E}[Z^2] - \mathbb{E}^2[Z]}{n} \\
&= \frac{p(1-p)^3}{n}
\end{aligned}
$$
## (b)
$$
p(A=1) = p = \frac{1}{1+e^{-\theta}}, p(A=0) = 1-p = \frac{e^{-\theta}}{1+e^{-\theta}}
$$
$$
Z_i = [r(A_i)-b]\frac{\nabla_\theta \pi_\theta(A_i)}{\pi_\theta(A_i)}
$$
$$
Z(A=1) = (1-b)\frac{\nabla_\theta p(A=1)}{p(A=1)}=(1-b)\frac{e^{-\theta}}{1+e^{-\theta}}
$$
$$
Z(A=0) = -b\frac{\nabla_\theta p(A=0)}{p(A=0)} = b\frac{1}{1+e^{-\theta}}
$$
$$
\begin{aligned}
\mathbb{E}[Z] &= p(A=1)Z(A=1) + p(A=0)Z(A=0) \\
&= \frac{e^{-\theta}}{(1+e^{-\theta})^2} \\
&= p-p^2
\end{aligned}
$$
$$
\begin{aligned}
\mathbb{E}[Z^2] &= p(A=1)[Z(A=1)]^2 + p(A=0)[Z(A=0)]^2 \\
&= \frac{(1-b)^2e^{-2\theta} + b^2e^{-\theta}}{(1+e^{-\theta})^3} \\
&= (1-b)^2(p^3-2p^2+p) + b^2(-p^3+p^2)
\end{aligned}
$$
$$
\begin{aligned}
Var_b &= \frac{\mathbb{E}[Z^2] - \mathbb{E}^2[Z]}{n} \\
&= \frac{b^2(-p^2+p)+2b(-p^3+2p^2-p)+p(1-p)^3}{n} \\
&= \frac{p(1-p)(1-p-b)^2}{n}
\end{aligned}
$$
## (c)
$$
\begin{aligned}
\text{If } b=p, Var_b &= \frac{p(1-p)(1-2p)^2}{n}\\
&=Var_{base}(\frac{1-2p}{1-p})^2 \\
\end{aligned}
$$
$$
\begin{cases}
0<p<2/3, &Var_b < Var_{base} \\
p = 2/3, &Var_b = Var_{base} \\
2/3<p<1, &Var_b > Var_{base}
\end{cases}
$$