# SPDX-License-Identifier: GPL-3.0-only
"""Resolve a brief contact on connected fabric or hair, in final deformed geometry."""
import heapq
import numpy as np
from native_anon_hair_contact import tree_at


def patch_weights(vertices, triangles, seeds, radius):
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    links = [[] for _ in vertices]
    for (a, b), cost in zip(edges, np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)):
        links[a].append((b, cost))
        links[b].append((a, cost))
    distance = np.full(len(vertices), np.inf)
    distance[seeds] = 0
    queue = [(0., int(i)) for i in seeds]
    heapq.heapify(queue)
    while queue:
        dist, a = heapq.heappop(queue)
        if dist > distance[a]:
            continue
        for b, cost in links[a]:
            new = dist + cost
            if new < min(distance[b], radius):
                distance[b] = new
                heapq.heappush(queue, (new, b))
    t = np.clip(distance / radius, 0, 1)
    return 1 - t*t*(3-2*t)


def fit_contact(frames, triangles, fade, axes, radii, steps):
    """Find the shortest coherent displacement that clears every sampled contact.

    frames contains final world vertices, the colliding surface tree and any
    protected surface trees. Guard frames participate in the clearance test.
    """
    tri_list = triangles.tolist()
    seeds = set()
    for vertices, target, _ in frames:
        pairs = tree_at(vertices, tri_list).overlap(target)
        if pairs:
            seeds.update(triangles[[i for i, _ in pairs]].flat)
    if not seeds:
        return [v for v, _, _ in frames], {}
    basis = np.asarray(axes)
    directions = [np.array(d) @ basis for d in ((0,0,1),(0,0,-1),(1,0,0),(-1,0,0),(0,1,0),(0,-1,0))]
    for a in (-1,0,1):
        for b in (-1,0,1):
            for c in (-1,0,1):
                if (a!=0)+(b!=0)+(c!=0)>1:
                    d=np.array([a,b,c]) @ basis
                    directions.append(d / np.linalg.norm(d))
    seeds = np.array(sorted(seeds))
    for radius in radii:
        weights = patch_weights(frames[len(frames)//2][0], triangles, seeds, radius)
        active_faces = triangles[np.any(weights[triangles]>0, axis=1)]
        ids = np.unique(active_faces)
        faces = np.searchsorted(ids, active_faces).tolist()
        active = [(v[ids], target, others) for v,target,others in frames]
        limits = [[len(tree_at(v, faces).overlap(t)) for t in others] for v,_,others in active]
        order = sorted(range(len(active)), key=lambda i: -fade[i])
        for step in steps:
            for direction in directions:
                offset = weights[ids,None] * direction * step
                for i in order:
                    v,target,others = active[i]
                    surface = tree_at(v+fade[i]*offset, faces)
                    if surface.overlap(target) or any(len(surface.overlap(t))>limit for t,limit in zip(others,limits[i])):
                        break
                else:
                    value = weights[:,None]*direction*step
                    return [v+f*value for f,(v,_,_) in zip(fade,frames)], dict(radius=radius,length=step,vertices=int((weights>0).sum()),seeds=len(seeds),direction=direction.tolist())
    raise RuntimeError('No local continuous correction cleared the contact and protected surfaces')
