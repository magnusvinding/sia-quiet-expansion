"""Expose the overlap between quiet occupation and intrinsic non-expansion.

Uses the retained joint posterior moments; no new simulation or quadrature.
"""
from pathlib import Path
import csv
import json

ROOT=Path(__file__).resolve().parent


def main():
    source=json.loads((ROOT/'outcome_results.json').read_text(encoding="utf-8"))
    FIELDS=['P_intrinsic_inside_quiet','P_prevented_by_quiet',
            'P_intrinsic_outside_quiet','P_initiates_expansion']
    rows=[]
    errors=[]
    for old in source['rows']:
        inside_intrinsic=old['P_quiet_territory']-old['P_prevented_by_quiet']
        outside_intrinsic=1-old['P_quiet_territory']-old['P_initiates_expansion']
        row=dict(mu0_prior=old['mu0_prior'],q_prior=old['q_prior'],
                 P_intrinsic_inside_quiet=inside_intrinsic,
                 P_prevented_by_quiet=old['P_prevented_by_quiet'],
                 P_intrinsic_outside_quiet=outside_intrinsic,
                 P_initiates_expansion=old['P_initiates_expansion'],
                 P_quiet_territory=old['P_quiet_territory'],
                 P_intrinsic_nonexpansion=old['P_intrinsic_nonexpansion'],
                 share_of_intrinsic_nonexpansion_inside_quiet=inside_intrinsic/old['P_intrinsic_nonexpansion'],
                 posterior_mean_p=old['posterior_mean_p'])
        e=max(abs(sum(row[k] for k in FIELDS)-1),
              abs(inside_intrinsic+outside_intrinsic-old['P_intrinsic_nonexpansion']),
              abs(inside_intrinsic+row['P_prevented_by_quiet']-row['P_quiet_territory']),
              abs(row['P_prevented_by_quiet']+row['P_initiates_expansion']-row['posterior_mean_p']))
        if not (e<1e-12 and all(0<=row[k]<=1 for k in FIELDS)):
            raise ValueError("Invalid four-outcome probability distribution")
        errors.append(e);rows.append(row)

    data=dict(evidence=source['evidence'],model=source['model'],p_prior=source['p_prior'],
              v_prior=source['v_prior'],q_priors=source['q_priors'],
              emergence_priors=source['emergence_priors'],cosmology=source['cosmology'],
              weights={'P_intrinsic_inside_quiet':'(1-p) W_Q',
                       'P_prevented_by_quiet':'p W_Q',
                       'P_intrinsic_outside_quiet':'(1-p) (W-W_Q)',
                       'P_initiates_expansion':'p (W-W_Q)'},
              interpretation='Joint location and counterfactual-disposition categories, not a temporal sequence. Quiet control prevents expansion if the civilization would otherwise expand.',
              rows=rows,
              checks={'maximum_identity_residual':max(errors),'all_probabilities_in_unit_interval':True,
                      'three_previous_probabilities_recovered_by_merging_intrinsic_categories':True,
                      'no_additional_expansion_simulations':True})
    (ROOT/'four_outcome_results.json').write_text(json.dumps(data,indent=2)+'\n', encoding="utf-8")
    with (ROOT/'four_outcome_probabilities.csv').open('w',newline='', encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for r in rows:
        print(r['mu0_prior'],r['q_prior'],*[round(100*r[k],7) for k in FIELDS])
    print('Maximum probability-identity residual:',max(errors))


if __name__ == "__main__":
    main()
