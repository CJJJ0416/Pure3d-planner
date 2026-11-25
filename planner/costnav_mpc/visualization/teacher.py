"""Plot random training supervision, clearly separated from network predictions."""
import argparse
from pathlib import Path

import numpy as np


def review(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(folder/'train.npz') as data:
        arrays=dict(data)
    ids=np.linspace(0,len(arrays['patch'])-1,3,dtype=int)
    fig,axes=plt.subplots(2,3,figsize=(12,8),layout='constrained')
    for column,index in enumerate(ids):
        cost=arrays['patch'][index]
        q=arrays['query_xy'][index]
        d=arrays['distance'][index]
        grad=arrays['gradient'][index]
        valid=arrays['gradient_valid'][index]
        top,bottom=axes[:,column]
        picture=top.imshow(cost.T,origin='lower',extent=(-3.25,3.25,-3.25,3.25),
                           cmap='RdYlGn_r',vmin=0,vmax=1)
        top.scatter(q[:,0],q[:,1],s=5,c='#222222',alpha=.6)
        top.scatter(0,0,c='white',edgecolors='black',marker='^',s=65)
        top.set(title=f'Train window {index} | input trav_cost')
        fig.colorbar(picture,ax=top,shrink=.8,label='Raw normalized trav_cost')
        bottom.imshow(cost.T>.3001,origin='lower',extent=(-3.25,3.25,-3.25,3.25),
                      cmap='Greys',vmin=0,vmax=1,alpha=.25)
        points=bottom.scatter(q[:,0],q[:,1],c=d,s=18,cmap='coolwarm_r',vmin=-.25,vmax=1.)
        chosen=np.flatnonzero(valid)[::3]
        bottom.quiver(q[chosen,0],q[chosen,1],grad[chosen,0],grad[chosen,1],
                      angles='xy',scale_units='xy',scale=5,color='#202020',width=.006)
        bottom.set_title('Distance + gradient labels',fontsize=11)
        fig.colorbar(points,ax=bottom,shrink=.8,label='Distance margin proxy (m)')
        for ax in (top,bottom):
            ax.set(xlabel='Relative query X (m)',ylabel='Relative query Y (m)',
                   xlim=(-3.25,3.25),ylim=(-3.25,3.25),aspect='equal')
    fig.suptitle('Random GT cost-distance supervision | no GPMP input | no network trained',fontsize=14)
    fig.savefig(folder/'random_distance_teacher.png',dpi=150)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    review(p.parse_args().folder)


if __name__=='__main__':
    main()
