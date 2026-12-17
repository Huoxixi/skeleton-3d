# SPDX-License-Identifier: GPL-3.0-only
"""Resolve intersections of individual native hair locks in an offline camera view."""
from dataclasses import dataclass

from mathutils.bvhtree import BVHTree
import numpy as np


CONTACT_OBJECTS = ('ano_face_clothes.001', 'ano_dress shangban ', 'ano_face_clothes', 'ano_glassses')


def triangulate(mesh):
    mesh.calc_loop_triangles()
    faces = mesh.loop_triangles
    indices = np.empty(3 * len(faces), np.int32)
    ids = np.empty(len(faces), np.int32)
    faces.foreach_get('vertices', indices)
    faces.foreach_get('polygon_index', ids)
    return indices.reshape(-1, 3), ids


def points(mesh):
    coords = np.empty(3 * len(mesh.vertices), np.float32)
    mesh.vertices.foreach_get('co', coords)
    return coords.reshape(-1, 3)


def tree_at(vertices, polygons):
    return BVHTree.FromPolygons(vertices.tolist(), polygons, all_triangles=True)


def transform_points(coords, matrix):
    affine = np.asarray(matrix, np.float32)
    return coords @ affine[:3, :3].T + affine[:3, 3]


@dataclass
class Surface:
    tree: object
    min_depth: float
    max_depth: float

    def exit_depth(self, xy, sign):
        start = self.max_depth if sign > 0 else self.min_depth
        hit, _, _, _ = self.tree.ray_cast((float(xy[0]), float(xy[1]), start), (0, 0, -sign),
                                         self.max_depth - self.min_depth)
        return hit.z if hit is not None else None


def target_surfaces(objects, graph, camera_view):
    surfaces = []
    for source in objects:
        obj = source.evaluated_get(graph)
        coords = transform_points(points(obj.data), camera_view @ obj.matrix_world)
        faces, _ = triangulate(obj.data)
        surfaces.append(Surface(tree_at(coords, faces.tolist()), float(coords[:, 2].min()-.03),
                                float(coords[:, 2].max()+.03)))
    return surfaces


class Lock:
    def __init__(self, indices, edges, triangles, polygons, free):
        self.indices = indices
        self.free = free[indices]
        mapping = {i:j for j,i in enumerate(indices)}
        self.triangles = np.array([[mapping[i] for i in t] for t in triangles])
        self.faces = self.triangles.tolist()
        self.polygons = polygons
        local_edges = np.array([[mapping[i] for i in e] for e in edges])
        self.sender = np.hstack((local_edges[:, 0], local_edges[:, 1]))
        self.receiver = np.hstack((local_edges[:, 1], local_edges[:, 0]))
        self.degree = np.maximum(1,np.bincount(self.receiver,minlength=len(indices)))

    def hits(self, vertices, surfaces):
        lock = tree_at(vertices, self.faces)
        triangles = [np.unique([i for i,_ in lock.overlap(surface.tree)]) for surface in surfaces]
        counts = np.array([len(set(self.polygons[i])) if len(i) else 0 for i in triangles])
        return counts, triangles

    def exit_field(self, verts, surface, bad_faces, sign):
        hit_triangles = self.triangles[bad_faces]
        around = np.zeros(len(verts), dtype=bool)
        around[hit_triangles.flat] = True
        for _ in range(5):
            around[self.receiver[around[self.sender]]] = True
        constraint = np.zeros(len(verts))
        clearance = .018
        for i in np.flatnonzero(around):
            exit_z = surface.exit_depth(verts[i],sign)
            if exit_z is not None:
                constraint[i] = max(0., sign*(exit_z-verts[i,2])+clearance)
        for tri in hit_triangles:
            three=verts[tri]
            center=three.mean(axis=0)
            exit_z=surface.exit_depth(center,sign)
            if exit_z is not None:
                displacement=max(0.,sign*(exit_z-center[2])+clearance)
                constraint[tri] = np.maximum(constraint[tri], displacement)
        fixed = self.free <= .09
        constraint = np.minimum(constraint,.68) * self.free
        depth = constraint.copy()
        for _ in range(9):
            filtered = np.bincount(self.receiver, weights=depth[self.sender], minlength=len(depth))/self.degree
            depth = np.maximum(constraint, .95*filtered*self.free)
            depth[fixed] = 0.
        return sign*depth

    def clear(self, vertices, surfaces, previous, signs=(1,-1)):
        baseline = vertices.copy()
        fitted = baseline.copy()
        initial, overlaps = self.hits(baseline,surfaces)
        counts = initial.copy()
        weights = np.array((1.25,1.3,1.5,.85))

        def cost(data, candidate):
            delta = candidate[:,2]-baseline[:,2]
            gradient = delta[self.sender]-delta[self.receiver]
            return (float(data@weights) + 12.*np.mean(np.abs(delta))
                    + 45.*np.mean(np.abs(gradient)) + 10.*np.quantile(np.abs(delta-previous),.86)
                    + 14.*np.mean(np.abs(delta-previous)))

        for _ in range(2):
            best_score = cost(counts,fitted)
            best = None
            for target in np.argsort(-counts)[:2]:
                if counts[target] < 3:
                    continue
                for sign in signs:
                    delta = self.exit_field(fitted,surfaces[target],overlaps[target],sign)
                    if np.max(np.abs(delta))<.004:
                        continue
                    candidate=fitted.copy()
                    candidate[:,2] += delta
                    candidate[:,2]=np.clip(candidate[:,2],baseline[:,2]-.68,baseline[:,2]+.68)
                    new_counts,new_overlaps=self.hits(candidate,surfaces)
                    if np.any(new_counts>initial+[3,3,3,1]):
                        continue
                    score=cost(new_counts,candidate)
                    if score+1.0<best_score:
                        best_score=score
                        best=(candidate,new_counts,new_overlaps)
            if best is None:
                break
            fitted,counts,overlaps=best
        return fitted[:,2]-vertices[:,2], initial, counts


def hair_locks(hair):
    mesh=hair.data
    end=np.arange(len(mesh.vertices),dtype=np.int32)

    def root(i):
        while end[i] != i:
            end[i] = end[end[i]]
            i=end[i]
        return i

    edges=np.array([list(e.vertices) for e in mesh.edges])
    for i,j in edges:
        end[root(i)]=root(j)
    labels=np.array([root(i) for i in range(len(end))])
    triangles,polys=triangulate(mesh)
    attachment=hair.vertex_groups['頭'].index
    free=np.array([1-next((g.weight for g in v.groups if g.group==attachment),0.) for v in mesh.vertices])
    mobile=free[triangles].max(axis=1)>.23
    weight=np.clip(free*1.7,0.,1.)
    output=[]
    for group in np.unique(labels):
        ids=np.flatnonzero(labels==group)
        belongs=(labels[triangles[:,0]]==group)&mobile
        if not np.any(belongs):
            continue
        output.append(Lock(ids,edges[labels[edges[:,0]]==group],triangles[belongs],polys[belongs],weight))
    return output
