"""Recreate the supplied SIA figures with continuous weight surfaces."""
import argparse
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from scipy.interpolate import PchipInterpolator

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sia_surfaces import Q_LABELS, TICK_X, XMAX, ZMAX, x_from_r
from surface_renderer import compiled_renderer, draw_surface

HANSON_GRID=ROOT.parents[1]/'hanson_surface'/'continuous_weights.npz'
OUT=ROOT/'outputs'
TEXT='#233d4b';TICKS='#5f6f7e';GRID='#dbe3e9';PANE='#f7f9fb'

def quiet_grid(d=None):
    if d is None:
        with np.load(HANSON_GRID) as saved:
            return quiet_grid(saved)
    mus=d['mu'];r=d['residual']
    y=np.unique(np.r_[np.linspace(-1,10,221),np.log10(mus)])
    logT=PchipInterpolator(np.log10(mus),d['logT'],axis=0)(y)
    attenuation=np.minimum(np.exp(logT)*r[None,:],10.**y[:,None]*r[None,:])
    logS=-attenuation
    logS[:,r==1]=-10.**y[:,None]
    logS[:,r==0]=0
    logW=1+np.log(10)*y[:,None]+logS
    Z=np.logaddexp(0,logW)/np.log(10)
    return y,r,Z

def style(ax,zoom=False,intrinsic=False,small=False):
    if small:
        ax.view_init(elev=34,azim=-112)
        ax.set_box_aspect((1.9,1.27,1.45),zoom=1.0)
    else:
        ax.view_init(elev=26,azim=-135)
        ax.set_box_aspect((1.9,1.27,1.55),zoom=1.08)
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
    ticksize=9 if small else 12.6
    labelsize=11.5 if small else 15.4
    ax.tick_params(axis='both',which='major',labelsize=ticksize,colors=TICKS,pad=0 if small else 2,length=3)
    ax.tick_params(axis='z',labelsize=ticksize,colors=TICKS,pad=1 if small else 4)
    if zoom:
        ax.set_xticks(TICK_X,Q_LABELS)
        ax.set_xlim(0,XMAX)
    else:
        ax.set_xlim(0,1)
        ax.set_xticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%'])
    ax.set_ylim(-1,10)
    ys=np.arange(-1,11)
    labels=['0.1','1','10']+[rf'$10^{{{i}}}$' for i in range(2,11)]
    ax.set_yticks(ys,labels)
    if not small:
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

def add_surface(ax,x,y,z,renderer=None):
    if renderer is not None:
        # Settle the projection before rasterizing the visible grid lines.
        ax.figure.canvas.draw()
        draw_surface(ax.figure, ax, renderer, x, y, z)
        return
    X,Y=np.meshgrid(x,y)
    ax.plot_surface(X,Y,z,cmap='viridis',norm=Normalize(0,ZMAX),
        rstride=1,cstride=1,linewidth=0,edgecolor='none',antialiased=False,shade=False)

def make_figures(dpi=180,preview=False,grid=HANSON_GRID,renderer=None):
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans',
        'axes.labelcolor':TEXT,'text.color':TEXT,'savefig.facecolor':'white'})
    with np.load(grid) as saved:
        y,r,Z=quiet_grid(saved)
    # A few more residual levels resolve the much narrower intrinsic wall.
    rp=np.unique(np.r_[r,np.geomspace(1e-7,1e-13,101),0])[::-1]
    lp=1+np.log(10)*y[:,None]-10.**y[:,None]*rp[None,:]
    Zp=np.logaddexp(0,lp)/np.log(10)
    drawings=[('sia_quiet_full_continuous.png',False),('sia_quiet_zoom_continuous.png',True)]
    for name,zoom in drawings:
        fig=plt.figure(figsize=(11.15,9.91),facecolor='white',dpi=dpi)
        ax=fig.add_axes([.035,.075,.93,.91],projection='3d')
        style(ax,zoom=zoom)
        add_surface(ax,x_from_r(r) if zoom else 1-r,y,Z,renderer if zoom else None)
        path=OUT/name
        fig.savefig(path,dpi=dpi)
        plt.close(fig)
        print(path,flush=True)
    fig=plt.figure(figsize=(13.6,6.2),facecolor='white',dpi=dpi)
    for i,intrinsic in enumerate([True,False]):
        ax=fig.add_axes([.025+i*.5,.07,.46,.89],projection='3d')
        style(ax,zoom=True,intrinsic=intrinsic,small=True)
        if intrinsic:add_surface(ax,x_from_r(rp),y,Zp,renderer)
        else:add_surface(ax,x_from_r(r),y,Z,renderer)
        fig.text(.25+.5*i,.985,'Intrinsic non-expansion' if intrinsic else 'Quiet expansion',
            fontsize=16,color=TEXT,ha='center',va='top')
    path=OUT/'sia_intrinsic_vs_quiet_continuous.png'
    fig.savefig(path,dpi=dpi)
    plt.close(fig)
    print(path,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dpi',type=int,default=180)
    p.add_argument('--grid',type=Path,default=HANSON_GRID,help="path to a regenerated continuous_weights.npz")
    p.add_argument('--mesh',action='store_true',help="draw the essay's mesh on rescaled surfaces (requires C++17)")
    args=p.parse_args()
    with compiled_renderer(enabled=args.mesh) as renderer:
        make_figures(dpi=args.dpi,grid=args.grid,renderer=renderer)
