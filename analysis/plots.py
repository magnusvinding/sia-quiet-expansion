"""Draw figures from the regenerated tables. Plot inputs are available as CSV."""
import numpy as np
import pandas as pd

from common import MAIN, PRIORS, SHAPES

def render(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter, PercentFormatter

    import essay_figures
    import hanson_figures
    import olson_cook_figures

    figdir=out/"figures"
    figdir.mkdir(exist_ok=True)
    hanson_figures.render(out, figdir)
    olson_cook_figures.render(out, figdir)
    essay_figures.render(out, figdir)

    colors=("#2869a6","#c35a22","#387958")
    names=("Hanson et al.","Olson","Cook")
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
    dates=pd.read_csv(out/"decision_dates.csv")
    fig,axes=plt.subplots(1,2,figsize=(9,3.9),sharex=True,sharey=True,layout="constrained")
    fig.suptitle("Quiet expansion given empty skies and an independent launch")
    for ax,prior in zip(axes,PRIORS):
        for shape,name,color in zip(MAIN,names,colors):
            d=dates[(dates["shape"]==shape)&(dates.mu0_prior==prior)].sort_values("date_Gyr")
            ax.plot(d.date_Gyr,d.posterior_percent,"o-",label=name,color=color,markersize=4)
        ax.set(title=prior,xlabel="Cosmic age (Gyr)",ylim=(0,54),xticks=[5.5,6,8,10,13.79],xticklabels=["5.5","6","8","10","13.79"])
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Probability that q ≥ 90%")
    axes[1].legend(loc="lower right",frameon=False)
    fig.savefig(figdir/"decision_dates.png",dpi=160)
    plt.close(fig)

    # Keep the original comparison alongside the essay version with numerical labels.
    data=pd.read_csv(out/"eight_shape_territories.csv")
    metrics=(("stellar_mass_MW","Stellar mass per territory (Milky Way equivalents)"),("distance_Mly","Comoving distance to origin (million light-years)"),
             ("civs_per_MW","Civilizations per Milky Way stellar mass"),("civs_per_quiet_territory","Civilizations per quiet territory"))
    labels=("Cook, 1 step","Cook, 2 steps","Hanson et al., 6 steps","Cook, 4 steps","Olson","Hanson et al., 12 steps","Hanson et al., no delay","Cook, no delay")
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    fig.suptitle("Posterior medians inside quiet territory")
    for ax,(metric,title) in zip(axes.flat,metrics):
        table=data[data.metric==metric].pivot(index="shape",columns="mu0_prior",values="median").loc[list(SHAPES)]
        y=np.arange(len(table))
        ax.hlines(y,table.min(axis=1),table.max(axis=1),color="#b8b8ad")
        for prior,color in zip(PRIORS,colors):
            ax.scatter(table[prior],y,label=prior,color=color,zorder=3)
        ax.set_xscale("log")
        if metric=="distance_Mly":
            ax.set_xticks([300,600,1000,2000])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value,_: f"{value:,.0f}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set(title=title,yticks=y,yticklabels=labels)
        ax.invert_yaxis()
        ax.grid(axis="x",alpha=.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncols=2,frameon=False)
    fig.savefig(figdir/"conditional_territories.png",dpi=160)
    plt.close(fig)
