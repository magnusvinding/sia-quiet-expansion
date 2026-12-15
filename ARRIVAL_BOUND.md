# A fixed-parameter check on rare arrivals

Consider the shifted Hanson curve with μ = 30, v = 0.5 and q = 0.1. Write E for empty skies and J for our location having been reached. Under E, the first expansion to reach us is quiet. T measures its arrival in conformal time from the onset of emergence at cosmic age 5 Gyr. A cosmic age requires a separate time conversion.

Run `python -O -m analysis.arrival_bound` to check the following inequalities using [integer arithmetic](analysis/arrival_bound.py).

| Quantity | Bound |
| --- | ---: |
| P(E, J, K = 1) | > 6 × 10⁻¹² |
| P(E, J) | > 2.8 × 10⁻¹¹ |
| Conditional mean of T given E and J | < 9.4 |

A diagnostic run of the fast probe with 100,000 draws gave a joint probability of 9.42 × 10⁻¹³ and a mean arrival coordinate of 11.68. Both violate these bounds. No simulated correction fired in that batch. The bounds apply to this fixed point only. For the impact of missing rare histories on the integrated posterior, see [rare-launch bounds](CALCULATIONS.md#rare-launch-bounds).

## Why the bounds work

Let ν be the normalized spacetime distribution of a potential launch in our past light cone. Quiet and loud candidates form independent Poisson processes of intensities 3ν and 27ν. Let B(x) be the ν-mass of the portion of the light cone that candidate x can reach. Let I denote candidates whose expansion front can reach the observer by today. Then ν(I) = v³ = 1/8. T(x) is the arrival coordinate for a candidate x in I.

For any realization Q of the quiet candidates, let U be the ν-mass of their combined forward cones. The conditional empty-sky probability is exp(−27 + 27U). Indeed, every loud candidate must be reached by an earlier quiet candidate. A blocked candidate's cone is contained in the cone of its blocker by equal-speed transitivity. Therefore it is legitimate to include every quiet candidate in this union. On E and J the first arrival is the minimum T(x) over quiet candidates in I, up to ties of probability zero.

A history with exactly one successful launch at x in I must have that launch be quiet and every other candidate inside its forward cone. Its integrated contribution to P(E and J) is

$$3 e^{-30} \int_I e^{30B(x)} \, d\nu(x).$$

Even this single contribution exceeds 6 × 10⁻¹². A stronger lower bound allows quiet candidates outside I and demands exactly one quiet candidate inside I. For a subset A of I define

$$H(A)=3\int_A e^{27 B(x)}\,d\nu(x), \qquad M=3\int_{I^c}(e^{27 B(x)}-1)\,d\nu(x).$$

Write A for arrivals by t and L for arrivals later than t, so A and L partition I. Put C = exp(−27 − 3/8). Requiring the unique quiet candidate in I to belong to A and using U ≥ B(x) gives

$$P(E,J,T\le t) \ge C H(A).$$

Taking A = I gives the lower bound on the full joint probability. For a late arrival there must be no quiet candidates in A and at least one in L. The union mass U is at most the sum of the individual B values. Exponentiating turns that sum into a product. For independent Poisson points of intensity 3ν on a set D, the expectation of the product of f(x) is exp(3 ∫_D (f − 1) dν), as follows by conditioning on the point count. Using f(x) = exp(27B(x)), the outside candidates contribute a factor exp(M), while the sum over one or more points in L contributes exp(H(L)) − 1 after the no-point factor for I is extracted. Thus

$$P(E,J,T>t) \le C e^M (e^{H(L)}-1).$$

The conditional survival probability is the late mass divided by early plus late mass. It increases with late mass and decreases with early mass. The common factor C cancels. An upper bound is therefore

$$\frac{e^M (e^{H(L)}-1)}{H(A)+e^M (e^{H(L)}-1)}.$$

Integrating this survival probability from zero to the present conformal coordinate gives the conditional mean. On each interval of width 0.05 the program uses the bound at the left endpoint, since survival is nonincreasing.

## Numerical enclosures

The calculation uses the [cosmology enclosures](analysis/occupancy_bound.py) at 100,001 mesh boundaries, grouping every 100 adjacent intervals into a slab. The time increments are bounded as well as the cumulative times. This justifies taking differences of the increasing convex primitive max(time − 5, 0)⁶ to bound the time-integrated emergence intensity. The common factors 1/6 and 4π/3 cancel. Each slab uses 256 radial bins with weights given by differences in the cube of the radius fraction.

For each birth cell and each later slab, the relevant volume is the intersection of the light-cone ball and the expansion ball. It increases with each radius and decreases with the separation of the centers. The program brackets all three inputs, sums the corresponding lower and upper volumes and divides by the opposite bound on total mass. A slab containing the birth itself is included in full for the upper bound and omitted for the lower bound. If a candidate's arrival interval straddles the threshold, the entire cell counts toward the upper late mass and none toward the lower early mass.

All exponentials have nonnegative arguments after rearrangement. The program uses 1 + 1/n ≤ exp(1/n) ≤ n/(n − 1) at n = 4,000 with outward rounding. When a late-mass exponent exceeds the tabulated range the program simply uses the trivial upper bound 1 for survival. Floating point is used only to display the final bounds.
