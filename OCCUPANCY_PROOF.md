# A lower bound on quiet occupation from one early launch

Run `python analysis/occupancy_bound.py` from the repository root to verify the geometric inequalities and all three probability thresholds with [integer and rational arithmetic](analysis/occupancy_bound.py). The proof uses no simulated histories.

## Statement

Fix the shifted power law $h(t)\propto (t-5)_+^5$, the repository’s flat cosmology, today’s observer, and expansion speed $v=1/2$. Suppose quiet and grabby labels are independent with quiet probability $q$. All accepted launches in the observer’s past light cone must be quiet for the evidence $E$ of empty skies. Potential launches form the stated Poisson process with mean $\mu$ in that cone.

If $q\ge10^{-4}$, then the probability of being outside quiet territory conditional on $E$ is below $10^{-5}$ for every $\mu\ge400$, below $10^{-29}$ for every $\mu\ge1000$ and below $10^{-382}$ for every $\mu\ge10000$. These are upper limits on a probability, in units where one means certainty. They are conservative. There is no assertion of a sharp threshold at 400.

## Proof

Use comoving coordinates with the observer at the origin and use conformal time $\eta$. Put $R(t)=\eta(t_0)-\eta(t)$. A potential launch at comoving displacement $x$ and time $t$ is in the observer’s backward expansion cone $\Gamma$ when $|x|\le vR(t)$. This cone occupies fraction $V=v^3$ of the total launch intensity. Its complement within the past light cone will be called the shell. Write $\nu$ for the launch intensity measure normalized over the past light cone, so the mean number of potential launches in a set $D$ is $\mu\nu(D)$.

Transitivity follows by adding the two travel-time inequalities and using the triangle inequality. Every predecessor of a point in $\Gamma$ lies in $\Gamma$. A candidate succeeds exactly when it has no earlier potential predecessor. Indeed, any suppressed predecessor has an accepted ancestor that can reach the same point. The process has finitely many points in the light cone almost surely, and ties have probability zero.

Pick time $t_*$ at scale factor 0.51. Let $A$ be the backward expansion cone of the center at $t_*$, and let $B$ be the part of $\Gamma$ at scale factors at least 0.70767. They are disjoint. Let $f=\nu(A)$ and $b=\nu(B)$. For any date $t$ represented in $B$ the enclosure below ensures $2R(t)\le R(t_*)$. A launch in $A$ can reach the center by $t_*$. Its remaining travel distance to date $t$ is at least $v[R(t_*)-R(t)]\ge vR(t)$. Thus **every point of A precedes every point of B**.

Let $C$ be the probability that a history drawn on the shell alone has no successful grabby launch. If $\Gamma$ is nonempty, its first birth has no predecessor and a launch reaches the observer by today. If $\Gamma$ is empty, the observer is outside. Consequently

$$P(E,\mathrm{outside}) = C\exp(-\mu V).$$

Take the same shell event and impose exactly one potential launch in $A$, require that one to be quiet, leave $B$ unrestricted, and require no potential launches in the remainder $\Gamma\setminus(A\cup B)$. The launch in $A$ succeeds, and every potential launch in $B$ is blocked. No shell candidate that was previously suppressed can become accepted, since its old potential predecessor still exists. Hence the observer is inside and sees empty skies. Independence of Poisson counts on disjoint sets gives

$$
P(E,\mathrm{inside}) \ge C\,[\mu q f\, e^{-\mu f}]\,e^{-\mu(V-b-f)}
= C \mu q f\, e^{-\mu(V-b)} .
$$

Since $C\ge \exp[-\mu(1-V)]>0$, division is legitimate. In particular

$$
\boxed{P(\mathrm{outside}\mid E)\le \frac{1}{1+\mu q f\exp(\mu b)}} .
$$

This does not assume monotonicity of the true conditional probability in either parameter. The right-hand side is decreasing in each, which is sufficient.

## One-sided enclosures

Take $a$ to be the scale factor, equal to one today, and let $T$ be the Hubble time in Gyr. The cosmology gives

$$
\frac{d\eta}{da} = \frac{T}{\sqrt{0.000092+0.315a+0.684908a^4}},
\qquad \frac{dt}{da}=a\frac{d\eta}{da}.
$$

The conformal derivative decreases. Divide $[0,1]$ into $N=100000$ equal cells. Integer square roots of exact rational expressions give the floor of $10^{17}(d\eta/da)/N$ at each endpoint. Each conformal increment is bounded below using the right endpoint and above using the left endpoint plus one unit of the last place. Multiplying these bounds by the lower and upper scale factors, respectively, and rounding outwards encloses the time increments. Forward and backward sums enclose cosmic time and the remaining comoving light distance.

Let $D=\int (t-5)_+^5 R(t)^3 dt$. After cancelling the common factors, the fractions used in the proof are

$$
f=\frac{1}{8D}\int_0^{t_*}(t-5)_+^5 [\eta(t_*)-\eta(t)]^3dt,
\qquad
b=\frac{1}{8D}\int_{a(t)\ge0.70767}(t-5)_+^5 R(t)^3dt.
$$

All factors are nonnegative. For the denominator use upper cell masses, with the largest time, largest radius and upper time increment. For either numerator use the smallest time, smallest radius and lower time increment. The radius to $t_*$ uses a sum of the same lower conformal increments within the early interval. The code finds the first grid point where twice the upper remaining distance is at most the lower remaining distance at $a_*=0.51$. It is 0.70767.

The enclosed lower values are about $2.2074966\times10^{-9}$ and $0.09034038$. The program checks $f\ge 2\times10^{-9}$ and $b\ge 0.09$ by rational comparison. A final integer check uses $\sum_{j=0}^{12}1/j!<e$ raised to powers 36, 90 and 900. Floating point is used only for the human-readable CSV.

A separate ordinary integration gives $R(0.51)\approx10.77094$ and $2R(0.70767)\approx10.77036$ Gly, where the arguments here are scale factors. It gives $f\approx2.21736\times10^{-9}$ and $b\approx0.09043831$, as expected.

## Limitations

This argument applies to conditional occupation under the specified model. It does not establish that the chosen values of $\mu$ and $q$ have appreciable posterior mass. The same geometry can be used for other emergence curves after recomputing the two intensity fractions. The quoted numerical limits are for the main shifted Hanson curve only. At $\mu=100$ and $q=0.0001$ this construction is weak. The near-certainty estimate there remains a separate rare-event calculation.

See also the [general occupation bound](OCCUPANCY.md) and the related [inside-source construction for Cook](original/cook_grid/geometry.py).
