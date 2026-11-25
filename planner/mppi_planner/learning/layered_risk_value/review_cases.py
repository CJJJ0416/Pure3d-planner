"""Specific held-out GT cases. These figures contain no learned predictions."""
import numpy as np
import matplotlib.pyplot as plt


def same_column_risk(root, rows, out):
    best = None
    for row in rows:
        if row['split'] != 'test' or row['scenario'] != 'full':
            continue
        with np.load(root / row['file']) as data:
            # Compare slices in batches. Equal XY is encoded by the alias array.
            # Do not repeatedly decompress the NPZ for every individual node.
            alias, xyz = data['alias'], data['node_xyz']
            distance, cost = data['node_distance'], data['node_cost']
            for lower in range(len(alias)):
                for upper in range(lower+1, len(alias)):
                    a, b = alias[lower].ravel(), alias[upper].ravel()
                    valid = (a >= 0) & (b >= 0) & (a != b)
                    a, b = a[valid], b[valid]
                    if not len(a):
                        continue
                    valid = abs(xyz[b,2]-xyz[a,2]) >= .5
                    a, b = a[valid], b[valid]
                    if not len(a):
                        continue
                    scores = abs(distance[a]-distance[b]) + abs(cost[a]-cost[b])
                    at = int(scores.argmax())
                    if best is None or scores[at] > best[0]:
                        best = float(scores[at]), row, np.array([a[at], b[at]])
    if best is None:
        return None
    _, row, indices = best
    with np.load(root / row['file']) as data:
        xyz = data['node_xyz']
        indices = indices[np.argsort(xyz[indices, 2])]
        fig = plt.figure(figsize=(13, 5.6), layout='constrained')
        ax = fig.add_subplot(121, projection='3d')
        nearby = np.linalg.norm(xyz[:, :2] - xyz[indices[0], :2], axis=1) < .9
        ax.scatter(*xyz[nearby].T, c=data['node_cost'][nearby], cmap='RdYlGn_r', vmin=0, vmax=1, s=9, alpha=.4)
        ax.plot(*xyz[indices].T, ':', color='#5b6170', lw=1, label='same XY, no vertical graph edge')
        ax.scatter(*xyz[indices].T, c=data['node_cost'][indices], cmap='RdYlGn_r', vmin=0, vmax=1, s=100, edgecolors='black')
        for index in indices:
            ax.text(*xyz[index], f'  Z={xyz[index,2]:.2f}\nc={data["node_cost"][index]:.3f}, d={data["node_distance"][index]:+.2f}', fontsize=8)
        ax.set(title=f'Test window {row["id"]}: actual physical surfaces', xlabel='X (m)', ylabel='Y (m)', zlabel='body reference Z (m)')
        ax.view_init(18, -56)
        ax.legend(fontsize=8, loc='upper left')
        ax = fig.add_subplot(122)
        ax.scatter(data['node_distance'][indices], xyz[indices, 2], s=100, c=data['node_cost'][indices], cmap='RdYlGn_r', vmin=0, vmax=1, edgecolors='black')
        for index in indices:
            ax.annotate(f'cost={data["node_cost"][index]:.3f}', (data['node_distance'][index], xyz[index, 2]), xytext=(8, 5), textcoords='offset points', fontsize=9)
        ax.axvline(0, color='#808080', ls='--', lw=1)
        ax.set(xlim=(-1.15, 1.35), xlabel='signed distance to high-cost boundary (m)', ylabel='body reference Z (m)', title='Each physical floor keeps its own risk label')
        ax.grid(alpha=.2)
        fig.suptitle('Same XY, different Z | GT labels, no training', fontsize=15)
        fig.savefig(out / 'same_xy_layer_risk.png', dpi=170)
        plt.close(fig)
    return dict(window=row['id'], physical_nodes=indices.tolist())


def detour_value(root, rows, out, path_to_goal):
    chosen = None
    for row in rows:
        if row['split'] != 'test' or row['kind'] != 'detour' or not row['reachable_goals'][2]:
            continue
        with np.load(root / row['file']) as data:
            path = path_to_goal(data, 2)
            if path is None or len(path) < 3:
                continue
            direct = np.linalg.norm(path - data['goal_xyz'][2], axis=1)
            score = float((direct - direct[0]).max())
            if chosen is None or score > chosen[0]:
                chosen = score, row
    if chosen is None:
        return None
    row = chosen[1]
    with np.load(root / row['file']) as data:
        path = path_to_goal(data, 2)
        xyz, goal = data['node_xyz'], data['goal_xyz'][2]
        nearby = abs(xyz[:, 2] - data['start_xyz'][2]) < .2
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
        ax = axes[0]
        mark = ax.scatter(*xyz[nearby, :2].T, c=data['node_cost'][nearby], s=8, cmap='RdYlGn_r', vmin=0, vmax=1)
        ax.plot(*path[:, :2].T, color='#1469b0', lw=2, label='local GT minimum-value route')
        ax.plot([path[0, 0], goal[0]], [path[0, 1], goal[1]], '--', color='#9a4c79', lw=1, label='Euclidean direction')
        ax.scatter(*path[0, :2], marker='s', color='black')
        ax.scatter(*goal[:2], marker='*', color='#9a4c79', s=110)
        ax.set(xlabel='X (m)', ylabel='Y (m)', title=f'Test detour window {row["id"]}')
        ax.set_aspect('equal')
        ax.legend(fontsize=8)
        fig.colorbar(mark, ax=ax, shrink=.65, label='GT cost / 50')
        arc = np.r_[0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
        nodes = np.array([np.argmin(np.linalg.norm(xyz-p, axis=1)) for p in path])
        axes[1].plot(arc, data['node_value'][2, nodes], label='GT remaining passage value', color='#1469b0')
        axes[1].plot(arc, np.linalg.norm(path-goal, axis=1), label='Euclidean distance to local goal', color='#9a4c79')
        axes[1].set(xlabel='3D route arc length (m)', ylabel='value / distance', title='Value accounts for the connected route around high cost')
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=.2)
        fig.suptitle('Local value labels, not GPMP path imitation', fontsize=15)
        fig.savefig(out / 'detour_value.png', dpi=170)
        plt.close(fig)
    return dict(window=row['id'])
