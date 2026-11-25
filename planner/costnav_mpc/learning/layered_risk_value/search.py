"""Bounded graph search with re-opening and exact-search comparison."""
import heapq
import numpy as np
from scipy.sparse.csgraph import dijkstra


def reconstruct(parent,start,goal):
    path=[int(goal)]
    for _ in range(len(parent)):
        if path[-1]==start:return np.array(path[::-1],np.int32)
        previous=int(parent[path[-1]])
        if previous<0:return None
        path.append(previous)
    return None


def guided(graph,start,goal,value,budget=2048):
    if goal<0:return np.array([start]),dict(status='goal_unobserved',expanded=0,reached=False)
    distance=np.full(graph.shape[0],np.inf);distance[start]=0.;parent=np.full(graph.shape[0],-1,np.int32)
    queue=[(float(value[start]),0.,int(start))];expanded=0
    while queue and expanded<budget:
        _,cost,node=heapq.heappop(queue)
        if cost>distance[node]+1e-8:continue
        if node==goal:
            return reconstruct(parent,start,goal),dict(status='guided_goal_reached',expanded=expanded,reached=True,cost=float(cost))
        expanded+=1
        begin,end=graph.indptr[node:node+2]
        for target,weight in zip(graph.indices[begin:end],graph.data[begin:end]):
            proposed=cost+float(weight)
            if proposed+1e-8<distance[target]:
                distance[target]=proposed;parent[target]=node
                heapq.heappush(queue,(proposed+float(value[target]),proposed,int(target)))
    return np.array([start]),dict(status='search_budget' if queue else 'graph_disconnected',expanded=expanded,reached=False)


def exact(graph,start,goal):
    if goal<0:return None
    distance,parent=dijkstra(graph,indices=start,directed=True,return_predecessors=True)
    return reconstruct(parent,start,goal) if np.isfinite(distance[goal]) else None
