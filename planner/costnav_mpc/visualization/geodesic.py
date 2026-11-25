"""Visualize scalar geodesic labels and actual layer heights, not path imitation."""
import argparse
import json
from pathlib import Path

import numpy as np

from common.mapping.tomogram import Tomogram


def review(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    report=json.loads((folder/'report.json').read_text())
    tomo=Tomogram.read(report['source'])
    rows=report['queries']
    chosen=min((r for r in rows if r['reason']=='ok'),
               key=lambda r:abs(r['goal_body_xyz'][2]-r['query_body_xyz'][2]))
    xyz=tomo.xyz(np.asarray(chosen['path_cells']))+np.array([0,0,report['body_height_m']])
    fig=plt.figure(figsize=(14,4.5),layout='constrained')
    space=fig.add_subplot(131,projection='3d')
    profile=fig.add_subplot(132)
    bars=fig.add_subplot(133)
    lines=np.stack((xyz[:-1],xyz[1:]),axis=1)
    colored=Line3DCollection(lines,cmap='viridis',linewidths=2.5)
    colored.set_array(xyz[:-1,2]); space.add_collection3d(colored)
    space.set_xlim(xyz[:,0].min()-.5,xyz[:,0].max()+.5)
    space.set_ylim(xyz[:,1].min()-.5,xyz[:,1].max()+.5)
    space.set_zlim(0,xyz[:,2].max()+.5)
    for point,label,color in ((xyz[0],'query','#222222'),(xyz[-1],'upper goal','#ad3155')):
        space.scatter(*point,c=color,s=45)
        space.text(*(point+[.1,.1,.1]),label,fontsize=8)
    space.set(xlabel='X (m)',ylabel='Y (m)',zlabel='Body reference Z (m)',
              title=f"Same XY | VST distance {chosen['distance_m']:.2f} m")
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    profile.plot(arc,xyz[:,2],color='#007eaa',lw=2)
    profile.set(xlabel='Actual XYZ path length (m)',ylabel='Matched body reference height (m)',
                title='Height changes follow native VST connectivity')
    profile.grid(alpha=.2)
    for row in rows:
        x=row['group']
        if row['distance_m'] is None:
            bars.scatter(x,2.,marker='x',c='#a7334c',s=60)
            bars.annotate('unreachable',(x,2.),xytext=(0,8),textcoords='offset points',
                          ha='center',fontsize=8)
        elif row['reason']!='same_physical_node':
            bars.bar(x,row['distance_m'],color='#007eaa',width=.6)
            bars.text(x,row['distance_m']+1,f"{row['distance_m']:.2f}",ha='center',fontsize=9)
        else:
            bars.scatter(x,0.,marker='_',c='#dc811a',s=100,zorder=5)
    bars.set(xlabel='Same-XY goal group',ylabel='VST graph distance (m)',xticks=range(4),
             title='Orange = current floor | blue = upper floor')
    bars.grid(axis='y',alpha=.2)
    fig.suptitle('GT height + VST geodesic supervision | scalar labels only | no GPMP matching loss')
    fig.savefig(folder/'height_geodesic_teacher.png',dpi=150)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    review(p.parse_args().folder)


if __name__=='__main__':
    main()
