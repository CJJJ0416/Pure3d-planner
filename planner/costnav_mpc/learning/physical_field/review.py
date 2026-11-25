"""Static data review only. Every point and arrow is a GT supervision label."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from planner.costnav_mpc.visualization.plot_style import configure
import matplotlib.pyplot as plt
from .config import dump
from .review_cases import same_column_risk,detour_value


def path_to_goal(d,goal):
    n=len(d['node_xyz']);s,t=d['valid_edges'];g=csr_matrix((d['valid_weight'],(s,t)),shape=(n,n));start=int(d['start_node']);target=int(d['goal_nodes'][goal])
    if target<0:return None
    distance,parent=dijkstra(g,indices=start,directed=True,return_predecessors=True)
    if not np.isfinite(distance[target]):return None
    nodes=[target]
    while nodes[-1]!=start:
        value=int(parent[nodes[-1]])
        if value<0:return None
        nodes.append(value)
    return d['node_xyz'][nodes[::-1]]


def cloud(ax,d,values=None,title='',goal=2,value_max=None):
    xyz=d['node_xyz'];ids=np.linspace(0,len(xyz)-1,min(4500,len(xyz)),dtype=int)
    if values is None:values=d['node_cost'];vmin,vmax,cmap=0,1,'RdYlGn_r'
    else:
        finite=np.isfinite(values);ids=ids[finite[ids]]
        vmax=value_max or (max(float(np.percentile(values[finite],95)),.1) if finite.any() else 1.)
        vmin,cmap=0,'viridis_r'
        bad=np.flatnonzero(~finite)[::max(1,len(xyz)//1800)];ax.scatter(*xyz[bad].T,color='#aab1b5',s=2,alpha=.22)
    mark=ax.scatter(*xyz[ids].T,c=values[ids],s=4,cmap=cmap,vmin=vmin,vmax=vmax,alpha=.65)
    ax.scatter(*d['start_xyz'],color='#111',marker='s',s=40,label='current body')
    p=d['goal_xyz'][goal];ax.scatter(*p,color='#b74382',marker='*',s=100,label=f'local goal Z={p[2]:.2f}')
    path=path_to_goal(d,goal)
    if path is not None:ax.plot(*path.T,color='#1578ab',lw=2,label='GT graph route')
    ax.set(title=title,xlabel='world X (m)',ylabel='world Y (m)',zlabel='body reference Z (m)')
    ax.view_init(elev=28,azim=-56);ax.set_box_aspect((1,1,.7));return mark


def review(root,out):
    root,out=Path(root),Path(out);out.mkdir(parents=True,exist_ok=True);configure()
    manifest=json.loads((root/'manifest.json').read_text());rows=manifest['windows'];examples=[]
    for kind in ('flat','detour','up','down','height_pair'):
        pool=[r for r in rows if r['split']=='test' and r['kind']==kind and r['scenario']=='full']
        if not pool:pool=[r for r in rows if r['kind']==kind and r['scenario']=='full']
        if pool:examples.append(max(pool,key=lambda r:r['nonzero_delta_z_queries']))
    fig=plt.figure(figsize=(16,3.8*len(examples)),layout='constrained')
    for i,row in enumerate(examples):
        with np.load(root/row['file']) as d:
            ax=fig.add_subplot(len(examples),3,3*i+1,projection='3d')
            mark=cloud(ax,d,title=f'{row["split"]} {row["kind"]} | window {row["id"]}\nGT cost and physical layers')
            fig.colorbar(mark,ax=ax,shrink=.5,pad=.06,label='GT cost / 50')
            ax=fig.add_subplot(len(examples),3,3*i+2,projection='3d')
            q=d['query_xyz'];mark=ax.scatter(*q.T,c=d['target_distance'],cmap='coolwarm_r',vmin=-1,vmax=1,s=9)
            ids=np.flatnonzero(d['direction_valid']);ids=ids[::max(1,len(ids)//25)]
            ax.quiver(*q[ids].T,*d['target_direction'][ids].T,length=.2,color='#344c66',normalize=True)
            ax.set(title=f'GT signed risk distance + 3D away direction\nnonzero query dZ: {row["nonzero_delta_z_queries"]}/256',xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)')
            ax.view_init(elev=28,azim=-56);fig.colorbar(mark,ax=ax,shrink=.5,pad=.06,label='signed distance (m)')
            ax=fig.add_subplot(len(examples),3,3*i+3,projection='3d')
            mark=cloud(ax,d,d['node_value'][2],title='GT remaining value to 3 m local goal\ngray: unreachable in the input graph')
            fig.colorbar(mark,ax=ax,shrink=.5,pad=.06,label='weighted path cost')
    fig.suptitle('Layered risk + local goal value | GT dataset preview | NO TRAINING',fontsize=16)
    fig.savefig(out/'dataset_overview.png',dpi=160);plt.close(fig)
    # Pair comparison keeps the same actual state and input geometry.
    groups={}
    for row in rows:
        if row.get('pair_group'):groups.setdefault(row['pair_group'],[]).append(row)
    pair=max((v for v in groups.values() if len(v)==2 and v[0]['split']=='test'),
             key=lambda v:(sum(r['reachable_goals'][2] for r in v),abs(v[0]['goal_xyz'][2][2]-v[1]['goal_xyz'][2][2])),default=None)
    if pair:
        routes={r['id']:r for r in json.loads((root/'routes.json').read_text())['routes']}
        finite_values=[]
        for row in pair:
            with np.load(root/row['file']) as d:
                v=d['node_value'][2];finite_values.extend(v[np.isfinite(v)].tolist())
        vmax=max(float(np.percentile(finite_values,95)),.1) if finite_values else 1.
        fig=plt.figure(figsize=(13,9),layout='constrained')
        grid=fig.add_gridspec(2,2,height_ratios=[1.3,.8],hspace=.15)
        profile=fig.add_subplot(grid[1,:])
        for i,row in enumerate(pair):
            with np.load(root/row['file']) as d:
                final=routes[row['source_route']]['body_goal']
                ax=fig.add_subplot(grid[0,i],projection='3d');mark=cloud(ax,d,d['node_value'][2],value_max=vmax,
                    title=f'Branch {i+1}: local goal Z={d["goal_xyz"][2,2]:.3f} m\nfinal XY=({final[0]:.1f}, {final[1]:.1f}), final Z={final[2]:.3f}')
                ax.legend(fontsize=8);fig.colorbar(mark,ax=ax,shrink=.55,label='GT remaining value (shared scale)')
                path=path_to_goal(d,2)
                if path is not None:
                    arc=np.r_[0,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()]
                    profile.plot(arc,path[:,2],label=f'branch {i+1}: local goal Z={d["goal_xyz"][2,2]:.3f}')
        profile.set(xlabel='3D arc length along GT local route (m)',ylabel='body reference Z (m)',title='Different goal heights select connected rise / descent directions')
        profile.legend(fontsize=9);profile.grid(alpha=.2)
        fig.suptitle('Test group: same start, same final XY, different supported final Z',fontsize=14)
        fig.savefig(out/'height_goal_pair.png',dpi=170);plt.close(fig)
    gaps=[r for r in rows if r['scenario']=='approach_gap']
    if gaps:
        paired=[]
        for row in gaps:
            full=next((r for r in rows if r['source_route']==row['source_route'] and r['route_station_m']==row['route_station_m'] and r['scenario']=='full'),None)
            if full:paired.append((full,row))
        full,row=max(paired,key=lambda p:(p[0]['split']=='test',p[0]['reachable_goals'][2] and not p[1]['reachable_goals'][2])) if paired else (None,None)
        if full:
            shared=[]
            for item in (full,row):
                with np.load(root/item['file']) as d:
                    v=d['node_value'][2];shared.extend(v[np.isfinite(v)].tolist())
            vmax=max(float(np.percentile(shared,95)),.1) if shared else 1.
            fig=plt.figure(figsize=(13,6),layout='constrained')
            for i,item in enumerate((full,row)):
                with np.load(root/item['file']) as d:
                    ax=fig.add_subplot(1,2,i+1,projection='3d');mark=cloud(ax,d,d['node_value'][2],value_max=vmax,title=f'{item["split"]}: {item["scenario"]}\ngoal reachable from start: {item["reachable_goals"][2]}')
                    fig.colorbar(mark,ax=ax,shrink=.55,label='GT remaining value')
            fig.suptitle('Paired full / missing observations | disconnected values stay infinity',fontsize=14)
            fig.savefig(out/'missing_recovery.png',dpi=170);plt.close(fig)
    counts=Counter((r['split'],r['kind']) for r in rows)
    layer_example=same_column_risk(root,rows,out);detour_example=detour_value(root,rows,out,path_to_goal)
    text=['# 分层风险＋局部目标价值：数据预览','',
          f'数据目录：`{root.resolve()}`',f'窗口数：{len(rows)}。每窗口 256 个真实表面/边查询，3 个课程 goal。',
          f'非零 ΔZ 比例：{manifest.get("nonzero_delta_z_fraction",0):.1%}。物理节点跨集合交集：{manifest.get("split_physical_overlap") }。',
          '**尚未训练，没有生成预测 checkpoint，没有修改在线入口。**','',
          'GPMP 仅提供三维查询状态和局部目标。原生 A* 路线严格检查 cost≤15。GPMP 平滑可能使少数点超过门限，这些点单独标记，所有触及这些点的训练窗口均被排除。未提高门限，也没有修补或模仿 GPMP 路线。','',
          '网络输入为局部多层 GT Tomogram 的物理图。高 cost 节点保留用于风险监督，价值与接近代价只在原生低 cost 图上计算。灰色无穷值表示当前图不可达，不是有限的高价值标签。','',
          '方向箭头是 GT 风险下降方向，含沿坡面/台阶连接的 Z 分量，不代表目标跟踪速度。','',
          '| 集合/类别 | 窗口数 |','|---|---:|']
    text.extend(f'| {s}/{k} | {v} |' for (s,k),v in sorted(counts.items()))
    text.extend(['',f'![数据总览]({(out/"dataset_overview.png").resolve()})'])
    for name in ('height_goal_pair','same_xy_layer_risk','detour_value','missing_recovery'):
        if (out/f'{name}.png').is_file():text.extend(['',f'![{name}]({(out/(name+".png")).resolve()})'])
    (out/'DATA_REVIEW.md').write_text('\n'.join(text)+'\n')
    dump(out/'review.json',dict(dataset=str(root.resolve()),examples=examples,training_started=False,
                              complete=manifest['complete'],counts={f'{s}/{k}':v for (s,k),v in counts.items()},
                              same_xy_layer_risk=layer_example,detour_value=detour_example))
    print(out/'DATA_REVIEW.md')
