from pathlib import Path
import json
import math
import html
import sys

ROOT=Path(__file__).resolve().parent
SUP=str.maketrans('0123456789-','⁰¹²³⁴⁵⁶⁷⁸⁹⁻')
def sci_log(log10):
    if log10<3:
        z=10**log10
        if z<1.01:return f'{z:.4f}'
        if z<10:return f'{z:.3f}'
        return f'{z:.3g}'
    n=math.floor(log10);m=10**(log10-n)
    return f'{m:.3g} × 10'+str(n).translate(SUP)
def boost(r):
    if r['q']==0:return '1'
    if 'display_lower_power10' in r:return '≥10'+str(r['display_lower_power10']).translate(SUP)+'†'
    return sci_log(r['log10_boost_estimate'])
def occupation(r):
    z=100*r['PQ']
    if z==0:return '0%'
    if z>=99.99:return '≈100%'
    if z<.1:return f'{z:.3g}%'
    return f'{z:.2f}%'
def meta(g):
    return [f"{g['mu']:g}",f"{g['EK']:.4g}",f"{g['median_launch_Gyr']:.2f}",
        '>99.9999%' if g['mu']>=1000 else (f"{g['claimed']*100:.4f}%" if g['mu']==100 else f"{g['claimed']*100:.2f}%")]
def mdtable(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---:']*len(headers))+'|']+['| '+' | '.join(row)+' |' for row in rows])
def htable(headers,rows):
    return '<div class="table-wrap"><table><thead><tr>'+''.join('<th>'+html.escape(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(c))+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def main():
    d=json.loads((ROOT/'results.json').read_text(encoding="utf-8"));cfg=d['config'];qs=cfg['q_values'];lookup={(r['mu'],r['q']):r for r in d['results']}
    qh=[f'{100*q:g}%' for q in qs]
    headers=['μ','Expected actual launches','Median launch date (Gyr)','Space claimed today']+qh
    br=[];pr=[]
    for g in d['geometry']:
        br.append(meta(g)+[boost(lookup[g['mu'],q]) for q in qs])
        pr.append([f"{g['mu']:g}"]+[occupation(lookup[g['mu'],q]) for q in qs])
    text='''# Shifted first run: results

The specified model uses a 5 Gyr shifted power law, p = 1 and v = 0.5.
There are no priors over μ or q in these tables. κ = 74.5448 Gly³ Gyr, so
μ = 74.5448A for p = 1.

## Update factor relative to all-grabby expansion at the same μ

q is the percentage of expansionists that are quiet. The factor is W(q)/W(0).
The three geometric columns describe histories before conditioning on empty
skies. Launches are counted within our past light cone. The median pools
actual launches across histories; it does not average per-history medians.

'''+mdtable(headers,br)+'''

† Conservative numerical lower bounds. Seven dense, low-q cells are not
stable enough to quote as point estimates. These bounds have at least 95%
simultaneous Monte Carlo coverage under the specified numerical model.
They are deliberately conservative; they are not posterior probabilities.
Other entries are rounded estimates or exact endpoints.

## Probability of quiet occupation given our evidence and these parameters

'''+mdtable(['μ']+qh,pr)+'''

≈100% denotes rounding, not exact certainty. At q = 1 the probability is
exactly the space-claimed fraction in the first table. The small residual
unoccupied weights and numerical methods are recorded in results.json.

These are fixed-parameter comparisons. A large boost at high μ compares two
equally crowded universes; it does not establish that high μ is probable.
The later analysis must combine absolute observer weights with priors to
infer a posterior over μ and q.
'''
    (ROOT/'tables.md').write_text(text, encoding="utf-8")
    inputs=[[f"{g['mu']:g}",f"{g['A']:.9g}",f"{g['EK']:.9g}",f"{g['median_launch_Gyr']:.9g}"] for g in d['geometry']]
    diagnostics=[]
    for r in d['results']:
        if 'display_lower_power10' in r:
            bs=r['batch_logS'];vals=[(r['mu']+x)/math.log(10) for x in bs]
            diagnostics.append([f"{r['mu']:g}",f"{100*r['q']:g}%",f"{r['log10_boost_estimate']:.2f}",
                f"{min(vals):.2f}–{max(vals):.2f}",str(r['display_lower_power10'])])
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Shifted first run — SIA and quiet expansion</title>
<style>body{font-family:system-ui,-apple-system,sans-serif;color:#17252a;background:#f7f8f6;margin:0;line-height:1.55}main{max-width:1550px;margin:auto;padding:36px 28px}h1{font-size:30px;line-height:1.2;margin-bottom:12px}h2{font-size:21px;margin-top:36px}p{max-width:1050px}.lede{font-size:18px}.note{background:#edf2ef;border-left:4px solid #427b67;padding:13px 18px}.table-wrap{overflow-x:auto;background:white;border:1px solid #d9e1dc;border-radius:7px;margin:16px 0}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:11px 13px;border-bottom:1px solid #e4e9e5;text-align:right;white-space:nowrap}th{background:#eaf0ec;font-size:13px}td{font-size:14px}tbody tr:nth-child(even){background:#f8faf8}th:first-child,td:first-child{text-align:left}code{font-size:.95em}summary{cursor:pointer;font-weight:650}footer{font-size:13px;color:#53645b;border-top:1px solid #ccd6d0;margin-top:36px;padding-top:15px}@media print{body{background:white}main{padding:5mm}.table-wrap{overflow:visible}th,td{font-size:9px;padding:5px}h2{break-after:avoid}@page{size:A4 landscape;margin:12mm}}</style>
<main><h1>Shifted first run: SIA and quiet expansion</h1>
<p class="lede">The requested six emergence levels and nine quiet fractions, with the expected launch count, median launch date and present claimed fraction.</p>
<p><b>Fixed settings:</b> h(t) = ((t − 5)/(t₀ − 5))⁵ after 5 Gyr and zero before; p = 1; v = 0.5. No priors over μ or q. μ = 74.5448A, with A per Gly³ per Gyr.</p>
<h2>1. Update factor relative to all-grabby expansion at the same μ</h2>
<p>Each q column gives W(q)/W(0). The left columns are unconditioned geometric properties. “Actual launches” means unsuppressed origins in our past light cone. The median pools these launches across histories; it is measured in Gyr after the Big Bang.</p>'''+htable(headers,br)+'''
<p class="note"><b>† Seven entries are conservative lower bounds.</b> Rare histories dominate these cells, and point estimates changed substantially with sampling effort. The displayed bounds have at least 95% simultaneous Monte Carlo coverage under the numerical model. Other entries are rounded estimates or exact endpoints.</p>
<h2>2. Probability of quiet occupation</h2>
<p>Probability that we are inside quiet territory, conditional on our modeled evidence and the specified μ and q. The geometric columns from the first table still apply.</p>'''+htable(['μ']+qh,pr)+'''
<p>≈100% indicates rounding, not exact certainty. At q = 1 this probability equals the claimed fraction. For μ = 0.1, 1 and 10, the all-quiet probabilities are 1.2422%, 11.7503% and 71.3495%. For μ = 100 the value is 99.999627%.</p>
<p><b>Interpretation:</b> a large factor at high μ compares two equally crowded universes. It does not establish a posterior over emergence levels or quiet fractions. That requires the later prior-weighted analysis using absolute W values.</p>
<h2>Numerical specification and checks</h2>
<p>Time is measured in Gyr and comoving distance in Gly. The flat matter+radiation+Λ cosmology uses H₀ = 67.4 km/s/Mpc, Ωₘ = 0.315, Ωᵣ = 0.000092 and ΩΛ = 0.684908. With a = 1 today, the derived age is 13.7906925241 Gyr. This is the rounded Planck-2018 approximation used for the conversion above.</p>
<p>The claimed fraction is exactly 1 − exp(−μ/8). Actual launch counts and median dates are obtained by deterministic integration of the Poisson void probability for each origin’s backward expansion cone. Ordinary simulations reproduce those integrals. At q = 0, the empty-sky factor is exactly exp(−μ); at q = 1 it is exactly 1.</p>
<p>About 11 million ordinary and importance-sampled histories were run, alongside sequential Monte Carlo calculations for rare histories. The code checks predecessor counts by full recomputation, compares independent sampling settings, checks analytic first-origin lower bounds, and checks the zero-speed Poisson limit. Full settings and outputs are included in the replication package.</p>
<details><summary>How the conservative lower bounds are obtained</summary>
<p>For the seven marked cells, the production temperature schedules were fixed using independent pilot runs. The sequential Monte Carlo normalizer is a nonnegative unbiased estimator Ŝ of S = E[qᴷ]; mutation steps preserve the target distribution. Averaging independent normalizers preserves unbiasedness.</p>
<p>Markov’s inequality gives P(S &lt; αŜ) ≤ α. Taking α = 0.05/7 and applying the union bound gives at least 95% simultaneous coverage for all seven lower bounds. The displayed powers of ten are rounded downward. This remains conservative even when rare-event variance is large. It is a statement about numerical sampling, not about uncertainty in the physical assumptions.</p>
<p>The provisional point estimates below are included for auditability. They should not be quoted as precise estimates in the essay; differences between the production batches do not capture all of the instability observed in more intensive pilot runs. At μ = 10,000 and q = 1%, an intensive pilot produced an estimate about 49 orders of magnitude above the basic production estimate. This discrepancy is the reason for reporting lower bounds, rather than relying on small within-run error bars.</p>'''+htable(['μ','q','Provisional log₁₀ update','Production-batch range','Displayed lower power of 10'],diagnostics)+'''</details>
<details><summary>Emergence levels in physical units</summary>'''+htable(['μ','A (Gly⁻³ Gyr⁻¹)','E[K]','Median date (Gyr)'],inputs)+'''</details>
<footer>Prepared for the model in the supplied essay, 10 November 2026. The 5 Gyr shift, perfect detection, persistent quiet control and preserved observer production are model assumptions. These tables do not independently establish those assumptions.</footer></main></html>'''
    (ROOT.parent/'sia-shifted-first-run-tables.html').write_text(page, encoding="utf-8")
    print(text)

if __name__ == "__main__":
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    main()
