"""Recreate the supplied SIA figures with continuous weight surfaces."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from scipy.interpolate import PchipInterpolator

ROOT=Path(__file__).resolve().parent.parent
OLSON_GRID=ROOT/'continuous_work'/'continuous_weights.npz'
OUT=ROOT/'outputs'
TEXT='#233d4b';TICKS='#5f6f7e';GRID='#dbe3e9';PANE='#f7f9fb'
ZMAX=np.log10(1+np.e*1e10)
EPS=1e-7

def zoom_x(r):
    # A log residual axis softened continuously near the exact 100% limit.
    # It preserves the successive-nine ticks and has a finite endpoint.
    return np.log10((.1+EPS)/(np.asarray(r)+EPS))

def quiet_grid(d=None):
    if d is None:
        with np.load(OLSON_GRID) as saved:
            return quiet_grid(saved)
    mus=d['mu'];r=d['residual']
    y=np.unique(np.r_[np.linspace(-1,10,221),np.log10(mus)])
    bounded = np.minimum(d["logT"], np.log(mus[:, None]))
    logT=PchipInterpolator(np.log10(mus),bounded,axis=0)(y)
    attenuation=np.minimum(np.exp(logT)*r[None,:],10.**y[:,None]*r[None,:])
    logS=-attenuation
    logS[:,r==1]=-10.**y[:,None]
    logS[:,r==0]=0
    logW=1+np.log(10)*y[:,None]+logS
    Z=np.logaddexp(0,logW)/np.log(10)
    return y,r,Z

def style(ax,zoom=False,intrinsic=False,small=False):
    ax.view_init(elev=26,azim=-135)
    ax.set_box_aspect((1.9,1.27,1.45 if small else 1.55),zoom=1.08)
    ax.set_facecolor('white')
    for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:
        axis.pane.set_facecolor(PANE)
        axis.pane.set_edgecolor(PANE)
        axis.pane.set_alpha(1)
        info = getattr(axis, "_axinfo", None)
        if isinstance(info, dict) and isinstance(info.get("grid"), dict):
            info["grid"].update(color=GRID, linewidth=.75)
        axis.line.set_color('#a7b6c2')
        axis.line.set_linewidth(.8)
    ticksize=8.3 if small else 12.6
    labelsize=10.8 if small else 15.4
    ax.tick_params(axis='both',which='major',labelsize=ticksize,colors=TICKS,pad=0 if small else 2,length=3)
    ax.tick_params(axis='z',labelsize=ticksize,colors=TICKS,pad=1 if small else 4)
    if zoom:
        rs=np.r_[10.**(-np.arange(1,7)),0]
        ax.set_xticks(zoom_x(rs),['90%','99%','99.9%','99.99%','99.999%','99.9999%','100%'])
        ax.set_xlim(0,float(zoom_x(0)))
    else:
        ax.set_xlim(0,1)
        ax.set_xticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%'])
    ax.set_ylim(-1,10)
    ys=np.arange(-1,11)
    labels=['0.1','1','10']+[rf'$10^{{{i}}}$' for i in range(2,11)]
    ax.set_yticks(ys,labels)
    if zoom:
        for label in ax.get_xticklabels():
            label.set_ha('center')
    else:
        ax.get_xticklabels()[0].set_ha('left')
    ax.get_yticklabels()[0].set_ha('right')
    ax.set_zlim(0,ZMAX)
    zs=np.r_[0,np.log10(1+10.**np.arange(1,11))]
    zlabels=['0','10']+[rf'$10^{{{i}}}$' for i in range(2,11)]
    ax.set_zticks(zs,zlabels)
    xlabel='Non-expansion probability, $1-p$' if intrinsic else 'Quiet fraction, $q$'
    ax.set_xlabel(xlabel,fontsize=labelsize,color=TEXT,labelpad=15 if small else 25)
    ax.set_ylabel(r'$\mu_0$' if intrinsic else r'$\mu$',fontsize=labelsize,color=TEXT,labelpad=10 if small else 19)
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel('SIA weight',fontsize=labelsize,color=TEXT,labelpad=9 if small else 17,rotation=90)
    ax.set_proj_type('persp',focal_length=1)

def add_surface(ax,x,y,z):
    X,Y=np.meshgrid(x,y)
    ax.plot_surface(X,Y,z,cmap='viridis',norm=Normalize(0,ZMAX),
        rstride=1,cstride=1,linewidth=0,edgecolor='none',antialiased=False,shade=False)

def make_figures(dpi=180,preview=False,grid=OLSON_GRID):
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans',
        'axes.labelcolor':TEXT,'text.color':TEXT,'savefig.facecolor':'white'})
    with np.load(grid) as saved:
        y,r,Z=quiet_grid(saved)
    mask=r<=.1+1e-15
    rz=r[mask]
    # A few more residual levels resolve the much narrower intrinsic wall.
    rp=np.unique(np.r_[rz,np.geomspace(1e-7,1e-13,101),0])[::-1]
    lp=1+np.log(10)*y[:,None]-10.**y[:,None]*rp[None,:]
    Zp=np.logaddexp(0,lp)/np.log(10)
    drawings=[('sia_quiet_full_continuous.png',False),('sia_quiet_zoom_continuous.png',True)]
    for name,zoom in drawings:
        fig=plt.figure(figsize=(11.15,9.91),facecolor='white')
        ax=fig.add_axes([.035,.075,.93,.91],projection='3d')
        style(ax,zoom=zoom)
        if zoom:add_surface(ax,zoom_x(rz),y,Z[:,mask])
        else:add_surface(ax,1-r,y,Z)
        path=OUT/name
        fig.savefig(path,dpi=dpi)
        plt.close(fig)
        print(path,flush=True)
    fig=plt.figure(figsize=(14.2,6.83),facecolor='white')
    for i,intrinsic in enumerate([True,False]):
        ax=fig.add_axes([.025+i*.5,.085,.46,.88],projection='3d')
        style(ax,zoom=True,intrinsic=intrinsic,small=True)
        if intrinsic:add_surface(ax,zoom_x(rp),y,Zp)
        else:add_surface(ax,zoom_x(rz),y,Z[:,mask])
        fig.text(.255+.5*i,.985,'A: Intrinsic non-expansion' if intrinsic else 'B: Quiet expansion',
            fontsize=13.3,color=TEXT,ha='center',va='top')
    path=OUT/'sia_intrinsic_vs_quiet_continuous.png'
    fig.savefig(path,dpi=dpi)
    plt.close(fig)
    print(path,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dpi',type=int,default=180)
    p.add_argument('--grid',type=Path,default=OLSON_GRID,help="path to a regenerated continuous_weights.npz")
    args=p.parse_args()
    make_figures(dpi=args.dpi,grid=args.grid)
