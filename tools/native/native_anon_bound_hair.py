# SPDX-License-Identifier: GPL-3.0-only
"""Bake Anon's hairstyle with a continuous nape and one bounded sway field."""
from pathlib import Path
import struct

import bpy
import numpy as np

from native_anon_hair_contact import hair_locks, points, transform_points, tree_at, triangulate


def smooth_unit(values):
    x = np.clip(values, 0., 1.)
    return x*x*(3.-2.*x)


def rest_scalp(rig, face):
    previous = rig.data.pose_position
    rig.data.pose_position = 'REST'
    try:
        bpy.context.view_layer.update()
        posed = face.evaluated_get(bpy.context.evaluated_depsgraph_get())
        coords = transform_points(points(posed.data), rig.matrix_world.inverted() @ posed.matrix_world)
        faces, _ = triangulate(posed.data)
        return tree_at(coords, faces.tolist())
    finally:
        rig.data.pose_position = previous
        bpy.context.view_layer.update()


def fit_scalp(hair, bind, mobile, neck, unit, tree):
    extension = np.zeros(len(bind))
    axis = bind[:, :2]-np.array([0., .10])
    axis /= np.maximum(np.linalg.norm(axis,axis=1)[:,None],.001)
    # Authored insertion points can sit under the scalp. Fit the mobile sheet
    # immediately outside its scalp ring once in bind space.
    for i in np.flatnonzero((bind[:,2]>neck+.21*unit) & (mobile>.01)):
        direction = np.array([*axis[i],0.])
        hit = tree.ray_cast(bind[i]+direction*unit, -direction, 1.36*unit)[0]
        if hit is not None:
            depth = np.dot(np.asarray(hit)-bind[i],direction)
            extension[i] = np.clip(depth+.015*unit,0,.09*unit)*min(1.,3*mobile[i])
    edges = np.array([list(e.vertices) for e in hair.data.edges])
    src, dst = np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]]
    degree = np.maximum(1,np.bincount(dst,minlength=len(bind)))
    for _ in range(5):
        near = np.bincount(dst,extension[src],minlength=len(bind))/degree
        extension = np.maximum(extension,.86*near*np.minimum(1,3*mobile))
    bind[:, :2] += axis*extension[:,None]


class HairMotion:
    """One bounded response for the crown, nape, side layers and ends."""

    def __init__(self, unit, support):
        self.unit = unit
        self.support = np.r_[support, 1.]
        self.last = None
        self.bend = np.zeros(2)
        self.speed = np.zeros(2)

    def sample(self, world_head, world_chest, dt):
        axes = world_chest[:3,:3]
        axes = axes / np.linalg.norm(axes,axis=0)
        # Follow one support point at the nape. A turn of the head or chest
        # contributes to the same swing of the entire hairstyle.
        pivot = ((.62*world_head+.38*world_chest) @ self.support)[:3]
        velocity = np.zeros(2) if self.last is None else (pivot-self.last) @ axes[:,:2]/(self.unit*dt)
        self.last = pivot
        goal = np.tanh(-.78*velocity-1.25*axes[2,:2])
        error = self.bend-goal
        decay, pulse = 10., 7.2
        b = (self.speed+decay*error)/pulse
        c, s = np.cos(pulse*dt), np.sin(pulse*dt)
        gain = np.exp(-decay*dt)
        self.bend = goal+gain*(error*c+b*s)
        self.speed = gain*(self.speed*c-(decay*b+pulse*error)*s)
        bend = np.r_[self.bend,.30*np.dot(self.bend,self.bend)]
        return self.unit*np.array([.087,.046,.013])*bend/max(1.,np.linalg.norm(bend))


def pose_hair(rest, head, chest, pivot, head_weight):
    # Carry each cross-section with a rigid rotation. Interpolate around
    # the same anatomical pivot, spreading the turn over the length of the
    # nape without squeezing the different depth layers together.
    local = chest.inverted() @ head
    rotation = local.to_quaternion().normalized()
    if rotation.w < 0:
        rotation.negate()
    angle = rotation.angle*head_weight
    axis = np.asarray(rotation.axis)
    v = rest-pivot
    sin = np.sin(angle)[:,None]
    cos = np.cos(angle)[:,None]
    rotated = v*cos + np.cross(axis,v)*sin + (v @ axis)[:,None]*axis*(1.-cos)
    travel = transform_points(pivot[None,:],local)[0]-pivot
    return transform_points(rotated+pivot+head_weight[:,None]*travel,chest)


def obstacle_trees(objects, transform):
    graph = bpy.context.evaluated_depsgraph_get()
    trees = []
    for obj in objects:
        posed = obj.evaluated_get(graph)
        xyz = transform_points(points(posed.data), transform @ posed.matrix_world)
        # Mirror and subdivision change both indices and triangle count.
        trees.append(tree_at(xyz, triangulate(posed.data)[0].tolist()))
    return trees


def fit_head_profile(authored, height, mobile):
    # Only keep the existing scalp fit on the head. Below the neck, the
    # model's real side, middle, and outer layers supply the full 3D shape.
    rest = authored.copy()
    side = np.sign(rest[:,0])
    front = 1.-smooth_unit((rest[:,1]-.05)/.22)
    temple = smooth_unit((np.abs(rest[:,0])-.12)/.18)
    tip = smooth_unit((.50-height)/.95)
    rest[:,0] += .074*side*temple*(1.-tip)*mobile
    rest[:,1] -= .08*front*(1.-tip)*mobile
    # Keep the proven fringe and scalp fitting at the head. Fade it out at
    # the neck so it never rearranges the original lower sheets.
    head_fit = smooth_unit((height+.14)/.32)
    rear = 1.-front
    route = smooth_unit((.44-height)/.73)*front
    rest[:,1] += head_fit*(tip*(-.12*front+.18*rear)+.04*rear*(1.-tip)*mobile+.84*route)
    rest[:,0] += head_fit*(-rest[:,0]*.26*tip*rear + .32*side*route*(1.-.72*route))
    return rest


def fair_long_hair(authored, rest, locks, height, unit):
    # Fair only the correction to the authored surface. The original curves,
    # gaps between sheets and tip silhouette are never averaged together.
    from mathutils.kdtree import KDTree
    long_ids = np.concatenate([lock.indices for lock in locks if lock.long])
    xyz = authored[long_ids]
    tree = KDTree(len(xyz))
    for i, point in enumerate(xyz):
        tree.insert(point,i)
    tree.balance()
    delta = rest[long_ids]-xyz
    fade = smooth_unit((.96-height[long_ids])/.29)*smooth_unit((height[long_ids]+.85)/.36)
    for i in np.flatnonzero(fade>0):
        neighbors = tree.find_range(xyz[i],.40*unit)
        ids = [idx for _,idx,_ in neighbors]
        weights = np.exp(-.5*(np.array([dist for _,_,dist in neighbors])/(.16*unit))**2)
        adjustment = np.average(delta[ids],axis=0,weights=weights)
        rest[long_ids[i]] += fade[i]*(adjustment-delta[i])


def whole_hair_clearance(vertices, triangles, polygons, weights, basis, alternatives, obstacles):
    costs = []
    for offset in alternatives:
        trial = vertices + weights*(basis @ offset)
        tree = tree_at(trial,triangles)
        counts = [len({polygons[i] for i,_ in tree.overlap(other)}) for other in obstacles]
        costs.append(350*counts[0] + 10*counts[1] + 22.*np.linalg.norm(offset))
    return np.array(costs)


def contact_path(costs, alternatives, dt):
    distance = np.linalg.norm(alternatives[:,None]-alternatives[None,:],axis=2)
    change = 290.*distance + 16000.*np.maximum(distance-.044*(30.*dt),0.)**2
    parents = np.zeros(costs.shape,dtype=np.int16)
    for i in range(1,len(costs)):
        scores = costs[i-1,:,None]+change
        parents[i] = np.argmin(scores,axis=0)
        costs[i] += scores[parents[i],np.arange(len(alternatives))]
    selected = np.empty(len(costs),dtype=int)
    selected[-1] = np.argmin(costs[-1])
    for i in range(len(costs)-1,0,-1):
        selected[i-1] = parents[i,selected[i]]
    path = alternatives[selected]
    radius = max(1,int(np.ceil(.16/dt)))
    kernel = np.exp(-.5*(np.arange(-radius,radius+1)/(.072/dt))**2)
    kernel /= kernel.sum()
    return np.column_stack([np.convolve(np.pad(axis,radius,mode='edge'),kernel,'valid') for axis in path.T])


def settle_contacting_sections(scene, rig, hair, cache_path, locks, authored, unit):
    """Keep the smooth hairline outside the scalp and let contacted lengths yield."""
    head, chest = (rig.pose.bones[name] for name in ('頭','上半身2'))
    pivot = np.asarray(head.bone.head_local)
    height = (authored[:,2]-pivot[2])/unit
    head_weight = smooth_unit((height+.77)/1.31)
    radial = authored[:,:2]-np.array([0.,.10])
    radial /= np.maximum(.04,np.linalg.norm(radial,axis=1))[:,None]
    rim = smooth_unit((height+.38)/.64)*smooth_unit((1.01-height)/.32)
    shell = .032*unit*rim[:,None]*np.column_stack((radial,np.zeros(len(radial))))
    # Contact corrections taper over the full width of a section. The common
    # swing already in the cache is the rest position for this unilateral solve.
    long_locks = [lock for lock in locks if lock.long]
    flex = smooth_unit((.42-height)/.94)[:,None]
    choices = np.array([(0.,0.),(0.,.05),(0.,-.05),(.05,0.),(-.05,0.),
                        (.09,.08),(.09,-.08),(-.09,.08),(-.09,-.08),
                        (.15,0.),(-.15,0.),(0.,.16),(0.,-.16),
                        (.15,.12),(.15,-.12),(-.15,.12),(-.15,-.12),
                        (.10,.20),(-.10,.20),(.10,-.20),(-.10,-.20),
                        (.22,0.),(-.22,0.),(0.,.23),(0.,-.23)])
    count = scene.frame_end
    dt = scene.render.fps_base/scene.render.fps
    props = [scene.objects[n] for n in ('ano_dress shangban ','ano_face_clothes','ano_face_clothes.001','ano_glassses')]
    target_weights = np.array([500.,2.,12.,50.])
    raw = np.zeros((len(long_locks),count,2))
    head_inverse,chest_inverse = head.bone.matrix_local.inverted(),chest.bone.matrix_local.inverted()

    def hits(lock, v, surfaces):
        tree = tree_at(v,lock.faces)
        return np.array([len({lock.polygons[i] for i,_ in tree.overlap(t)}) for t in surfaces])

    def outside_envelope(candidate, ids):
        low = height[ids]<-.78
        return np.any(low) and np.linalg.norm((candidate-authored[ids])[low],axis=1).max()>.445*unit

    mapped = np.memmap(cache_path,mode='r+',dtype='<f4',offset=32,shape=(count,len(authored),3))
    try:
        for i in range(count):
            scene.frame_set(i+1)
            hm,cm = head.matrix @ head_inverse,chest.matrix @ chest_inverse
            # Transport a small, spatially smooth scalp clearance in the same
            # cross-section frame as the nape. It vanishes before the shoulders.
            displacement = pose_hair(authored+shell,hm,cm,pivot,head_weight)-pose_hair(authored,hm,cm,pivot,head_weight)
            to_hair = hair.matrix_world.inverted() @ rig.matrix_world
            mapped[i] += displacement @ np.asarray(to_hair.to_3x3()).T
            to_chest = (rig.matrix_world @ cm).inverted()
            vertices = transform_points(mapped[i],to_chest @ hair.matrix_world)
            surfaces = obstacle_trees(props,to_chest)
            for j,lock in enumerate(long_locks):
                ids = lock.indices
                base = vertices[ids]
                before = hits(lock,base,surfaces)
                if not np.any(before[:2]):
                    continue
                best_cost = float(before @ target_weights)
                prior = raw[j,i-1] if i else np.zeros(2)
                for xy in choices[1:]:
                    trial = base.copy()
                    trial[:,:2] += unit*flex[ids]*xy
                    if outside_envelope(trial,ids):
                        continue
                    after = hits(lock,trial,surfaces)
                    if np.any(after>before):
                        continue
                    cost = after @ target_weights + 6.*np.linalg.norm(xy) + 8.*np.linalg.norm(xy-prior)
                    if cost<best_cost:
                        best_cost,raw[j,i] = cost,xy
        radius = max(1,int(np.ceil(.15/dt)))
        kernel = np.exp(-.5*(np.arange(-radius,radius+1)/(.059/dt))**2)
        kernel /= kernel.sum()
        smoothed = np.zeros_like(raw)
        for j in range(len(long_locks)):
            for axis in range(2):
                smoothed[j,:,axis] = np.convolve(np.pad(raw[j,:,axis],radius,mode='edge'),kernel,'valid')
        previous = np.zeros((len(long_locks),2))
        for i in range(count):
            if not np.any(smoothed[:,i]) and not np.any(previous):
                continue
            scene.frame_set(i+1)
            cm = chest.matrix @ chest_inverse
            to_chest = (rig.matrix_world @ cm).inverted()
            matrix = to_chest @ hair.matrix_world
            basis = unit*np.asarray(matrix.inverted().to_3x3())[:,:2]
            vertices = transform_points(mapped[i],matrix)
            surfaces = obstacle_trees(props,to_chest)
            for j,lock in enumerate(long_locks):
                avg,local,last = smoothed[j,i],raw[j,i],previous[j].copy()
                if not np.any(avg) and not np.any(last):
                    continue
                ids = lock.indices
                base = vertices[ids]
                before = hits(lock,base,surfaces)
                best = np.zeros(2)
                best_cost = before @ target_weights + 25.*np.linalg.norm(last) + 7.*np.linalg.norm(avg)
                for goal in (avg,(avg+local)*.5,local,.65*last):
                    step = goal-last
                    xy = last + step*min(1.,.077*30.*dt/max(1e-8,np.linalg.norm(step)))
                    trial = base.copy()
                    trial[:,:2] += unit*flex[ids]*xy
                    if outside_envelope(trial,ids):
                        continue
                    after = hits(lock,trial,surfaces)
                    if np.any(after>before):
                        continue
                    cost = after @ target_weights + 25.*np.linalg.norm(xy-last) + 7.*np.linalg.norm(xy-avg)
                    if cost<best_cost:
                        best,best_cost = xy,cost
                previous[j] = best
                if np.any(best):
                    mapped[i,ids] += flex[ids]*(basis @ best)
        mapped.flush()
    finally:
        del mapped



def bake_bound_hair(scene, rig, hair, destination):
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True,exist_ok=True)
    authored = transform_points(points(hair.data),rig.matrix_world.inverted() @ hair.matrix_world)
    head, chest = (rig.pose.bones[name] for name in ('頭','上半身2'))
    pivot = np.asarray(head.bone.head_local).copy()
    unit = float(authored[:,2].max()-pivot[2])
    height = (authored[:,2]-pivot[2])/unit
    head_weight = smooth_unit((height+.77)/1.31)
    head_inverse = head.bone.matrix_local.inverted()
    chest_inverse = chest.bone.matrix_local.inverted()
    group = hair.vertex_groups['頭'].index
    mobile = np.array([1.-next((g.weight for g in v.groups if g.group==group),0.) for v in hair.data.vertices])
    locks = hair_locks(hair)
    for lock in locks:
        lock.long = height[lock.indices].min()<-.03
    bodice,sleeve,face,glasses = (scene.objects[n] for n in ('ano_dress shangban ','ano_face_clothes','ano_face_clothes.001','ano_glassses'))
    outlines = [m for ob in (face,bodice,sleeve,glasses) for m in ob.modifiers if m.type=='SOLIDIFY' and m.show_viewport]
    for m in outlines:
        m.show_viewport = False
    for m in hair.modifiers:
        if m.type!='SOLIDIFY':
            m.show_render = m.show_viewport = False
    before = scene.frame_current
    rest = fit_head_profile(authored,height,mobile)
    free = smooth_unit((1.-height)/2.22)
    for lock in locks:
        if lock.long:
            ids = lock.indices
            v = authored[ids]
            z = height[ids]
            # Keep the original path around the ear. The earlier nape fit
            # routed these vertices backward then forward within a short band.
            rest[ids] = v
            near = np.exp(-.5*((z-.42)/.39)**2)*mobile[ids]
            front = 1.-smooth_unit((v[:,1]-.05)/.22)
            rest[ids,0] += .065*unit*np.tanh(v[:,0]/(.18*unit))*near
            rest[ids,1] -= .075*unit*front*near
            tips = v[z<=np.quantile(z,.15)]
            depth_sign = -1. if tips[:,1].mean()<0. else 1.
            rest[ids,1] += depth_sign*.088*unit*smooth_unit((.52-z)/1.48)
    fit_scalp(hair,rest,mobile,pivot[2],unit,rest_scalp(rig,face))
    fair_long_hair(authored,rest,locks,height,unit)
    dt = scene.render.fps_base/scene.render.fps
    support = pivot+np.array([0.,.44*unit,.18*unit])
    motion = HairMotion(unit,support)
    # Garment clearance also has one shared, continuous displacement.
    # Individual locks yield locally only at an actual garment contact.
    clearance = smooth_unit((.36-height)/1.17)[:,None]
    alternatives = np.array([(0.,0.),(.045,0.),(-.045,0.),(0.,.045),(0.,-.045),
                             (.09,0.),(-.09,0.),(0.,.09),(0.,-.09),
                             (.075,.065),(-.075,.065),(.075,-.065),(-.075,-.065)])
    tris,polys = triangulate(hair.data)
    active = mobile[tris].max(axis=1)>.23
    triangles,polygons = tris[active].tolist(),polys[active]
    count = scene.frame_end
    costs = np.zeros((count,len(alternatives)))
    shifts = np.zeros((count,3))
    samples = (scene.frame_start,(scene.frame_start+count)//2,count)
    tmp = destination.with_suffix('.pc2.part')
    with tmp.open('wb') as stream:
        stream.write(struct.pack('<12siiffi',b'POINTCACHE2\0',1,len(rest),1.,1.,count))
        for i in range(count):
            scene.frame_set(i+1)
            hm,cm = head.matrix @ head_inverse,chest.matrix @ chest_inverse
            shifts[i] = motion.sample(np.asarray(rig.matrix_world @ hm),np.asarray(rig.matrix_world @ cm),dt)
            posed = pose_hair(rest+free[:,None]*shifts[i],hm,cm,pivot,head_weight)
            surfaces = obstacle_trees((bodice,sleeve),rig.matrix_world.inverted())
            costs[i] = whole_hair_clearance(posed,triangles,polygons,clearance,
                                             unit*np.asarray(cm.to_3x3())[:,:2],alternatives,surfaces)
            xyz = transform_points(posed,hair.matrix_world.inverted() @ rig.matrix_world)
            stream.write(xyz.astype('<f4').tobytes())
    route = contact_path(costs,alternatives,dt)
    shape = (count,len(rest),3)
    mapped = np.memmap(tmp,mode='r+',dtype='<f4',offset=32,shape=shape)
    try:
        for i,xy in enumerate(route):
            scene.frame_set(i+1)
            matrix = hair.matrix_world.inverted() @ rig.matrix_world @ chest.matrix @ chest_inverse
            mapped[i] += clearance*(unit*np.asarray(matrix.to_3x3())[:,:2] @ xy)
        mapped.flush()
    finally:
        del mapped
    from native_anon_volume_clearance import polish_volume_contacts
    polish_volume_contacts(scene,rig,hair,tmp,locks,authored,unit)
    settle_contacting_sections(scene,rig,hair,tmp,locks,authored,unit)
    mapped = np.memmap(tmp,mode='r',dtype='<f4',offset=32,shape=shape)
    check = {f:mapped[f-1].copy() for f in samples}
    del mapped
    tmp.replace(destination)
    cache = hair.modifiers.new('Continuous nape and shared hair sway','MESH_CACHE')
    cache.cache_format = 'PC2'
    cache.filepath = str(destination)
    cache.forward_axis,cache.up_axis = 'POS_Y','POS_Z'
    cache.frame_start,cache.interpolation = 1.,'NONE'
    outline = next((m for m in hair.modifiers if m.type=='SOLIDIFY'),None)
    if outline:
        hair.modifiers.move(len(hair.modifiers)-1,list(hair.modifiers).index(outline))
        visible = outline.show_viewport
        outline.show_viewport = False
    try:
        for f,expected in check.items():
            scene.frame_set(f)
            actual = points(hair.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
            if not np.allclose(actual,expected,rtol=0.,atol=1e-5):
                raise RuntimeError(f'Hair cache frame mismatch at {f}')
    finally:
        if outline:
            outline.show_viewport = visible
        for m in outlines:
            m.show_viewport = True
        scene.frame_set(before)
    cache.filepath = bpy.path.relpath(str(destination))
    return dict(measured_frames=count-scene.frame_start+1,head_unit=unit,locks=len(locks),
                long_locks=sum(bool(l.long) for l in locks),playback_samples=list(check),
                peak_shared_sway_in_head_units=(np.abs(shifts[scene.frame_start-1:]).max(axis=0)/unit).tolist(),
                peak_shared_clearance_in_head_units=float(np.linalg.norm(route,axis=1).max()))
