"""Build the past light cone at each cosmic date in the shared Planck cosmology."""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import cumulative_simpson, simpson
from scipy.interpolate import PchipInterpolator
from scipy.special import expit, roots_genlaguerre, gamma
from inputs.cook_rate import H0, OM, OR, OL, raw_cook
from inputs.olson_rate import raw_shape as raw_olson

ROOT = Path(__file__).resolve().parent
NAMES = ("Hanson et al.", "Olson", "Cook")
TAGS = ("H", "O", "C")

def cumulative(f, x):
    return cumulative_simpson(f, x=x, initial=0.)

def appearance(name, t, today):
    if name == "Hanson et al.":
        return (np.maximum(0., t-5.)/(today-5.))**5
    if name == "Olson":
        return raw_olson(t) / raw_olson(today)
    return np.concatenate([raw_cook(xs) for xs in np.array_split(t, 16)]) / raw_cook(today)

def inverse(cdf, radius, quantiles):
    selected = np.r_[True, np.diff(cdf)>0.]
    return np.interp(quantiles, cdf[selected], radius[selected])

def build(samples=65537):
    ag = np.linspace(0., 1., samples)
    denominator = H0 * np.sqrt(OR + OM*ag + OL*ag**4)
    ages = cumulative(ag/denominator, ag)
    conformal = cumulative(1./denominator, ag)
    scale = PchipInterpolator(ages, ag)
    eta = PchipInterpolator(ages, conformal)
    today = ages[-1]
    clocks = (5.5, 6., 8., 10., today)
    logits = np.linspace(-32., 32., 64001)
    probabilities = expit(logits)
    # Conditional on many origins and an outside observer at uniform speed,
    # nv^3 has asymptotic Gamma(shape=1/3, scale=1) distribution.
    cx, cw = roots_genlaguerre(60, 1/3-1)
    radii, records = [], []
    for date, horizon in enumerate(clocks):
        for name, tag in zip(NAMES, TAGS, strict=True):
            onset = 4.5 if name=="Olson" else 5.
            t = np.linspace(onset, horizon, samples)
            a = scale(t)
            u = eta(t) - eta(t[0])
            radius = u[-1]-u
            h = appearance(name, t, today)
            light_density = h * (4*np.pi/3) * radius**3
            accumulated = cumulative(light_density, t)
            exposure = accumulated[-1]
            cdf = np.clip(accumulated / exposure, 0., 1.)
            tail_cdf = cumulative(light_density[::-1], -t[::-1]) / exposure
            old = inverse(cdf, radius, probabilities[logits<=0])
            new = inverse(tail_cdf, radius[::-1], expit(-logits[logits>0]))
            radii.append(np.r_[old,new])
            backward = h*a
            for _ in range(4):
                backward = cumulative(backward,u)
            backward = np.maximum(0., 8*np.pi*backward/exposure)
            if not (abs(backward[-1]-1.) < 2e-8):
                raise ValueError("Backward light-cone measure is not normalized")
            retention = simpson(np.exp(-cx[:,None]*backward[None,:])*light_density[None,:],x=t,axis=-1)/exposure
            asymptotic = float(np.dot(cw, 1/retention-1)/gamma(1/3))
            records.append(dict(tag=f"{tag}{date}",date_Gyr=float(horizon),shape=name,
                                cone_integral=float(exposure),h_at_date=float(h[-1]),
                                asymptotic_correction=asymptotic))
    today_exposure = {r["shape"]:r["cone_integral"] for r in records[-3:]}
    for record in records:
        record["cone_ratio_to_today"] = record["cone_integral"] / today_exposure[record["shape"]]
    return records, np.column_stack(radii).astype("<f8")

if __name__ == "__main__":
    rows, radii = build()
    radii.tofile(ROOT/"radii.bin")
    (ROOT/"geometry.json").write_text(json.dumps(rows,indent=2), encoding="utf-8")
    for r in rows:
        print(r["date_Gyr"],r["shape"],r["cone_ratio_to_today"],r["h_at_date"],r["cone_integral"],r["asymptotic_correction"])

