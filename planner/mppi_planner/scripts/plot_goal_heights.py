"""Redraw the original score figure with goal heights and support profiles.

Uses existing offline arrays only. No inference, replanning or ROS commands.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common.mapping.tomogram import Tomogram
from planner.mppi_planner.plan_env.live_scene import gravity_projected_cost
from .analyze_hesitation import COLORS, LABELS, TERM_LABELS
from .plot_timings import configure


def distance(path):
    return np.r_[0., np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]


def main(snapshot, analysis, heights, output):
    configure();output.mkdir(parents=True, exist_ok=True)
    packet = json.loads((snapshot/"earlier_paused_snapshot/snapshot.json").read_text())["packet"]
    summary = json.loads((analysis/"paused_786_summary.json").read_text())
    height = json.loads((heights/"height_analysis.json").read_text())
    data = np.load(analysis/"paused_786_trajectories.npz")
    references = np.load(heights/"height_routes.npz")
    start = np.asarray(summary["state"]["position"])
    cloud = np.load(snapshot/"earlier_paused_snapshot/cost.npy")
    tomo = Tomogram.observed(cloud, start, resolution=.1, height_step=.5, width=6.4, height=5.)
    layer_cost = np.where(np.isfinite(tomo.cost), tomo.cost*50., 50.)
    plane, observed, _ = gravity_projected_cost(layer_cost, tomo.ground, np.array([start[2]]))
    cost, known = plane[..., 0], observed[..., 0]
    extent = [tomo.origin[0]-.05, tomo.origin[0]+(cost.shape[0]-.5)*.1,
              tomo.origin[1]-.05, tomo.origin[1]+(cost.shape[1]-.5)*.1]
    goals = {row["name"]:row for row in height["goal_experiments"]}
    points = [
        ("A", "odom", start, "#202a32", "s"),
        ("B", "当前局部 goal", np.asarray(packet["local_goal"]), "#392550", "*"),
        ("C", "下降测试 goal", np.asarray(goals["down"]["requested_goal"]), "#ba762f", "v"),
        ("D", "上升测试 goal", np.asarray(goals["up"]["requested_goal"]), "#07876e", "^"),
        ("E", "全局前视 goal", np.asarray(packet["global_reference"]["local_target"]), "#9a59a1", "D"),
        ("F", "人工 goal", np.asarray(packet["manual_goal"]), "#c22d78", "*"),
        ("G", "全局路径终点", references["global_path"][-1], "#676b92", "o"),
    ]
    manifest = dict(frame="world", units="m", baseline="odom body reference height", baseline_z=float(start[2]),
                    points=[dict(id=key,name=name,xyz=point.tolist(),delta_z=float(point[2]-start[2]))
                            for key,name,point,_,_ in points],
                    mppi_prediction_z=float(start[2]),
                    note="Original score bars are unchanged and still correspond to the original local goal. New goal markers are offline height comparisons.")
    (output/"goal_height_annotations.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2))

    def map_panel(ax, fig, focused=False):
        ax.set_facecolor("#e4e8eb")
        image=ax.imshow(np.ma.masked_where(~known,cost).T,origin="lower",extent=extent,
                        vmin=0,vmax=1,cmap="RdYlGn_r",alpha=.8)
        for path in packet["spatial_paths"]:
            path=np.asarray(path);ax.plot(*path[:,:2].T,color="#586b76",lw=.7,alpha=.18)
        for name,row in summary["illustrations"].items():
            path=np.vstack((start[:2],data["position"][row["id"]]))
            ax.plot(*path.T,color=COLORS[name],lw=2.8 if name=="recorded" else 1.8,
                    ls=":" if name=="resampled" else "-",label=LABELS[name])
        down=references["graph_down"]
        ax.plot(*down[:,:2].T,color="#ba762f",lw=1.9,ls="--",alpha=.9)
        up=np.asarray(packet["spatial_paths"][19]);ax.plot(*up[:,:2].T,color="#07876e",lw=1.9,ls="--",alpha=.9)
        global_path=references["global_path"];s=distance(global_path)
        mask=(s>=packet["global_reference"]["projected_arc_m"]-.05)&(s<=packet["global_reference"]["local_target_arc_m"]+.05)
        ax.plot(*global_path[mask,:2].T,color="#9a59a1",ls="--",lw=1.8,alpha=.9)
        positions={"A":(14.5,10.95),"B":(14.6,9.75),"C":(10.5,11.8),
                   "D":(14.8,12.05),"E":(14.25,8.65),"F":(14.8,13.4)}
        for key,name,point,color,marker in points:
            ax.scatter(*point[:2],s=95 if marker=="*" else 45,marker=marker,zorder=6,
                       facecolors="none" if key=="G" else color,edgecolors=color)
            if key=="G":continue
            text=f'{key} {name}\nZ={point[2]:.3f} m  ΔZ={point[2]-start[2]:+.3f} m'
            if key=="D":text+="\n绿色空间引导：上升 0.289 m"
            if key=="E":text+="\n当前图断连 → 回退至 B"
            if key=="F":text+=f'\nG 全局终点 Z={points[-1][2][2]:.3f} m'
            ax.annotate(text,xy=point[:2],xytext=positions[key],textcoords="data",color=color,
                        fontsize=8.7 if not focused else 10.3,ha="left",va="top",
                        bbox=dict(boxstyle="round,pad=.35",fc="white",ec=color,alpha=.94,lw=.8),
                        arrowprops=dict(arrowstyle="-",color=color,lw=.95,connectionstyle="arc3,rad=.05"),zorder=8)
        ax.set(xlabel="世界 X（m）",ylabel="世界 Y（m）",aspect="equal",xlim=(10.2,16.8),ylim=(7.35,13.9))
        ax.set_title("在原地图标出目标高度：ΔZ 相对 odom A")
        ax.legend(loc="lower left",fontsize=7.8 if not focused else 9,ncol=1,framealpha=.94)
        ax.text(.985,.02,"实线：原 MPPI 候选（Z 均为 0.715 m）\n虚线：保留高度的图路线 / 全局参考",transform=ax.transAxes,
                ha="right",va="bottom",fontsize=8.2 if not focused else 10,
                bbox=dict(fc="white",ec="#aaa",alpha=.94,boxstyle="round,pad=.4"))
        fig.colorbar(image,ax=ax,shrink=.65,pad=.025,label="原始 trav_cost")

    fig,axes=plt.subplots(3,2,figsize=(18,19),gridspec_kw={"height_ratios":[1.3,.8,1.]},layout="constrained")
    map_panel(axes[0,0],fig)
    ax=axes[0,1];rows=list(summary["illustrations"].values());left=np.zeros(len(rows))
    for key,color in zip(TERM_LABELS,["#8bb4d0","#337ba9","#e9bc4b","#c46071","#936eaa","#a5aaad"]):
        values=np.array([row[key] for row in rows]);ax.barh(np.arange(len(rows)),values,left=left,label=TERM_LABELS[key],color=color);left+=values
    ax.set_yticks(np.arange(len(rows)),[LABELS[name] for name in summary["illustrations"]]);ax.invert_yaxis()
    for i,row in enumerate(rows):ax.text(left[i]+.04,i,f'{row["total"]:.3f}',va="center",fontsize=10)
    ax.set(title="原快照候选评分（保持原局部 goal，不混入新增目标）",xlabel="加权评分（越小越好）",xlim=(0,left.max()*1.15))
    ax.legend(fontsize=8.5,ncol=2,loc="lower right")
    t=np.arange(1,21)*.1
    for name,row in summary["illustrations"].items():
        i=row["id"]
        axes[1,0].plot(np.r_[0,t],np.r_[row["current_distance"],data["distance"][i]],color=COLORS[name],label=LABELS[name])
        axes[1,1].plot(t,data["predicted_cost"][i],color=COLORS[name],label=LABELS[name])
    axes[1,0].set(title="原目标图距离变化",xlabel="预测时间（s）",ylabel="局部图剩余距离（m）");axes[1,0].legend(fontsize=8)
    axes[1,1].set(title="原网络 cost 变化",xlabel="预测时间（s）",ylabel="网络预测 cost")
    ax=axes[2,0]
    for name,color,label in [("current","#635077","B 当前局部 goal：图支撑参考"),
                             ("down","#ba762f","C 下降 goal：图支撑参考"),
                             ("up","#07876e","D 上升 goal：图支撑参考")]:
        path=references["graph_"+name];ax.plot(distance(path),path[:,2],color=color,lw=2,label=label)
        ax.scatter(distance(path)[-1],path[-1,2],c=color,s=25)
    gp=references["global_path"];s=distance(gp);s0=packet["global_reference"]["projected_arc_m"]
    samples=np.linspace(s0,s0+3.,100);z=np.interp(samples,s,gp[:,2])
    ax.plot(samples-s0,z,color="#9a59a1",ls="--",lw=1.6,label="E 全局前视参考（图中存在断连）")
    pred=np.asarray(packet["execution_plan"]["position"])
    ax.plot(distance(pred),pred[:,2],color=COLORS["recorded"],lw=3,label="在线 MPPI 预测（固定 Z）")
    ax.axhline(start[2],color="#999",lw=.8,ls=":")
    ax.set(title="到不同目标的高度变化（各路线弧长独立）",xlabel="各自路线弧长（m）",ylabel="机身参考 Z（m）");ax.legend(fontsize=8)
    ax=axes[2,1]
    for i,(key,name,point,color,marker) in enumerate(points):
        delta=point[2]-start[2]
        ax.hlines(i,0,delta,color=color,lw=3);ax.scatter(delta,i,color=color,marker=marker,s=55,zorder=3)
        ax.text(delta+(.012 if delta>=0 else -.012),i,f'{delta:+.3f} m',va="center",ha="left" if delta>=0 else "right",color=color,fontsize=10)
    ax.axvline(0,color="#777",lw=.8,ls="--")
    ax.set_yticks(range(len(points)),[f'{key} {name}   Z={point[2]:.3f} m' for key,name,point,_,_ in points]);ax.invert_yaxis()
    ax.set(title=f'各目标相对 odom 的高差（A：Z={start[2]:.3f} m）',xlabel="ΔZ = 目标 Z − odom Z（m）",xlim=(-.76,.42))
    for ax in axes[1:].flat:ax.grid(alpha=.18)
    fig.suptitle("cost 786｜原候选与评分 + 不同目标的高度变化\nworld 坐标系，单位 m；所有数值来自保存快照，在线参数不变",fontsize=17)
    for ext in ("png","svg"):fig.savefig(output/f"paused_786_candidates_scores_heights.{ext}",dpi=170)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,10.2),layout="constrained");map_panel(ax,fig,focused=True)
    fig.suptitle("cost 786｜目标 Z 与相对 odom 高差",fontsize=16)
    for ext in ("png","svg"):fig.savefig(output/f"paused_786_goal_heights_map.{ext}",dpi=190)
    plt.close(fig)
    print(output/"paused_786_candidates_scores_heights.png")
    print(output/"paused_786_goal_heights_map.png")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot","analysis","heights","output"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();main(a.snapshot,a.analysis,a.heights,a.output)
