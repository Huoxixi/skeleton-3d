# SPDX-License-Identifier: GPL-3.0-only
"""Bounded arm and digit clearance of the neutral mannequin. Units are metres.

Narrow volumes follow the deformed hand; keep near contacts and limit the
cost of separating crossed surfaces. No pose is inferred from video names.
"""
import numpy as np
from hand_detail import _apply, _matrix, _norm, _unit, _smooth, _marker_rest, _steps


def _cap(v,length):
    return v*np.minimum(1.,length/np.maximum(_norm(v),1.e-9))[...,None]


def _rotation(v):
    return _matrix(v,_norm(v))


def _fingers(data,rot,joints,side):
    # A slice through the actual rest surface tends to lie a few mm away
    # from the digit joint line. Recover the offset and padding per section.
    first=22+side*20
    chain=first+4*np.arange(5)[:,None]+np.repeat(np.arange(3),2)
    rest=data['rest_joints']
    axis=rest[chain+1]-rest[chain]
    offset=axis*np.tile([.32,.76],3)[None,:,None]
    radii=np.zeros((5,6))
    owner=data['skin_indices'][:,0]
    for k in range(5):
        v=data['rest_vertices'][(owner>=first+4*k)&(owner<first+4*k+3)]
        delta=v[None]-rest[chain[k],None]-offset[k,:,None]
        line=_unit(axis[k])
        z=np.einsum('kvi,ki->kv',delta,line)
        cross=delta-z[...,None]*line[:,None]
        for t in range(6):
            section=cross[t,abs(z[t])<.007]
            if len(section)<4:
                radii[k,t]=.007
                continue
            center=section.mean(0)
            offset[k,t]+=_cap(center,.008)
            radii[k,t]=np.clip(np.median(_norm(section-center)),.005,.012)
    radii[0,:2]=.011
    samples=joints[:,chain]+_apply(rot[:,chain],offset)
    return samples,radii


def _digit_avoid(pos,radius,root,group,fps):
    """Small rigid rotations at the base preserve within-finger hinges."""
    a,b=np.triu_indices(5,1)
    reach=radius[a,:,None]+radius[b,None,:]
    # The rounded sides bulge past a circle fitted to the terminal taper.
    reach+=.0008
    reach[:,0,:]*=.76
    reach[:,:,0]*=.76
    # Do not move naturally close fingertips based on proxy geometry.
    reach[:,-1,-1]*=.83
    loc=pos-root[:,:,None]
    n=len(pos)
    turn=np.zeros((n,5,3))
    limits=np.array([.207,.077,.077,.077,.083])
    def collisions(p):
        diff=p[:,a,:,None]-p[:,b,None,:]
        depth=reach[None]-_norm(diff)
        k=np.argmax(depth.reshape(n,len(a),-1),-1)
        row,pair=np.indices(k.shape)
        s,t=k//6,k%6
        return depth[row,pair,s,t],diff[row,pair,s,t],s,t
    cur=pos
    original=None
    for _ in range(5):
        depth,diff,s,t=collisions(cur)
        if original is None:
            original=depth
        row,pair=np.where(depth>.00035)
        if not len(row):
            break
        u,v=a[pair],b[pair]
        normal=_unit(diff[row,pair])
        ra=cur[row,u,s[row,pair]]-root[row,u]
        rb=cur[row,v,t[row,pair]]-root[row,v]
        ga=np.cross(ra,normal)
        gb=np.cross(normal,rb)
        weight=np.where(u==0,2.5,1.)
        gain=.85*depth[row,pair]/(.00008+_norm(ga)**2*weight+_norm(gb)**2)
        step=np.zeros_like(turn)
        np.add.at(step,(row,u),ga*(weight*gain)[:,None])
        np.add.at(step,(row,v),gb*gain[:,None])
        turn=_cap(turn+step,limits[None])
        cur=root[:,:,None]+_apply(_rotation(turn)[:,:,None],loc)
    smooth=_smooth(turn,group,np.full((n,5),.028),fps)
    turn=.3*turn+.7*smooth
    active=np.maximum(original,0.).max(1)
    turn*=np.clip((active-.0018)/.0025,0.,1.)[:,None,None]
    cur=root[:,:,None]+_apply(_rotation(turn)[:,:,None],loc)
    gain=np.maximum(original,0.).sum(1)-np.maximum(collisions(cur)[0],0.).sum(1)
    turn[gain<.0003]=0.
    return turn


def _protect(turn,joints,rot,data,side,photo,group):
    """Keep high-speed turns and well-resolved projected directions intact."""
    wrist,first=20+side,22+20*side
    chains=first+4*np.arange(5)
    fast=np.zeros(turn.shape[:2],bool)
    rates=_steps(rot[:,chains+2])
    steep=(rates>1.12)&(group[1:]==group[:-1])[:,None]
    fast[1:]|=steep
    fast[:-1]|=steep
    turn[fast]=0.
    if photo is None:
        return
    key=photo[:,side]
    ray=(key[:,4::4]-key[:,:1])*[1.,-1.]
    visible=np.isfinite(ray).all(-1)&(_norm(ray)>7.)
    if not visible.any():
        return
    marker=_marker_rest(data,first,wrist)
    tip=joints[:,chains+2]+_apply(rot[:,chains+2],marker[:,3]-marker[:,2])
    offset=tip-joints[:,chains]
    p=tip-joints[:,wrist,None]
    # Restrict the part of each rotation that would increase the error
    # of a measurable wrist-to-tip direction in the camera plane.
    tangent=np.stack([-p[...,1],p[...,0],np.zeros_like(p[...,0])],-1)
    g=np.cross(offset,tangent)/np.maximum(.0003,_norm(p[...,:2])**2)[...,None]
    err=np.arctan2(ray[...,0]*p[...,1]-ray[...,1]*p[...,0],
                   np.sum(p[...,:2]*ray,axis=-1))
    target=err+np.sum(g*turn,axis=-1)
    bound=np.abs(err)+.006
    excess=np.where(visible,target-np.clip(target,-bound,bound),0.)
    turn-=g*(excess/np.maximum(.0001,_norm(g)**2))[...,None]


def _skin_separation(data,rot,joints,side,group,fps,photo,good):
    """Resolve residual overlaps using local support planes on the posed skin.

    Soft webbing and the thenar pad are not circular. Measure opposing
    sections of the deformed skin, keeping the wrist and joint hinges fixed.
    """
    n=len(joints)
    first=22+20*side
    ids=first+4*np.arange(5)
    origin=joints[:,ids].astype(float)
    centers,radii=_fingers(data,rot,joints,side)
    a,b=np.triu_indices(5,1)
    dist=_norm(centers[:,a,:,None]-centers[:,b,None,:])
    near=dist<radii[a,:,None]+radii[b,None,:]+.007
    row,pair,s,t=np.where(near&good[:,None,None,None])
    if not len(row):
        return np.zeros_like(origin)
    u,v=a[pair],b[pair]
    # Assign surface vertices to their nearest section in the bind pose.
    rest=data['rest_joints']
    neutral,_=_fingers(data,np.tile(np.eye(3),(1,len(rest),1,1)),rest[None],side)
    owner=data['skin_indices'][:,0].astype(int)
    points=np.flatnonzero((owner>=first)&(owner<first+20))
    digit=(owner[points]-first)//4
    segment=_norm(data['rest_vertices'][points,None]-neutral[0,digit]).argmin(1)
    sets=[points[(digit==k)&(segment==j)] for k in range(5) for j in range(6)]
    width=max(map(len,sets))
    if any(len(ix)==0 for ix in sets):
        return np.zeros_like(origin)
    sections=np.array([np.resize(ix,width) for ix in sets]).reshape(5,6,width)
    # Only skin vertices in nearby sections. Use the real blend weights at
    # knuckles to avoid treating the entire palm as a rigid finger.
    def samples(k,slot):
        frames,which=np.unique(np.column_stack((row,k,slot)),axis=0,return_inverse=True)
        i,d,l=frames.T
        verts=sections[d,l]
        indices=data['skin_indices'][verts]
        out=np.empty((*verts.shape,3),np.float32)
        for start in range(0,len(i),512):
            part=slice(start,start+512)
            vi,ji=verts[part],indices[part]
            rows=i[part,None,None]
            offset=data['rest_vertices'][vi][:,:,None]-rest[ji]
            loc=_apply(rot[rows,ji],offset)+joints[rows,ji]
            out[part]=np.einsum('bwi,bwic->bwc',data['skin_weights'][vi],loc)
        return out[which.ravel()]
    left,right=samples(u,s),samples(v,t)
    # The surface separation normal can tilt relative to the joint line.
    # Inspect planes tangent to both patches as well as the centre line.
    ca,cb=centers[row,u,s],centers[row,v,t]
    normal=_unit(ca-cb)
    def overlap(direction):
        lo=np.einsum('ni,nki->nk',direction,left).min(1)
        hi=np.einsum('ni,nki->nk',direction,right).max(1)
        return hi-lo
    pressure=overlap(normal)
    base=normal
    for axis in np.eye(3):
        for sign in (-.43,.43):
            test=_unit(base+sign*axis)
            gap=overlap(test)
            normal=np.where((gap<pressure)[:,None],test,normal)
            pressure=np.minimum(pressure,gap)
    # Nearby fingers that are currently clear supply inequality constraints
    # only. Do not separate two fingertips because they are merely touching.
    active=pressure>-.004
    if not active.any():
        return np.zeros_like(origin)
    row,u,v,normal,pressure,ca,cb=(x[active] for x in (row,u,v,normal,pressure,ca,cb))
    pressure+=np.clip((pressure-.0001)*2.,0.,.00155)
    pressure=np.where(pressure<.0002,np.minimum(pressure,0.),pressure)
    da=np.cross(ca-origin[row,u],normal)
    db=np.cross(normal,cb-origin[row,v])
    # A bent digit can clear a neighbour by rolling about its base-to-tip
    # line. Give that component priority because it leaves the tip in place.
    axis=_unit(joints[:,ids+3]-origin)
    bind_length=sum(_norm(rest[ids+t+1]-rest[ids+t]) for t in range(3))
    bend=np.clip((.95-_norm(joints[:,ids+3]-origin)/bind_length)/.30,0.,1.)
    def response(g,k):
        direction=axis[row,k]
        return g+direction*(np.sum(direction*g,axis=1)*bend[row,k]*2.)[:,None]
    ga,gb=response(da,u),response(db,v)
    # A compact overlap is often shared by several section pairs. Solve
    # their constraints jointly to avoid repeated impulses at one knuckle.
    turn=np.zeros_like(origin)
    reach=np.maximum(.022,_norm(joints[:,ids+3]-origin))
    limit=np.minimum(.011/reach,[.17,.125,.118,.125,.135])
    dot=lambda x,y: np.einsum('ij,ij->i',x,y)
    mass=.000055+dot(da,ga)+dot(db,gb)
    for _ in range(9):
        gap=pressure-dot(da,turn[row,u])-dot(db,turn[row,v])
        residual=np.maximum(gap,0.)
        w=residual/mass
        step=np.zeros_like(turn)
        count=np.zeros(turn.shape[:2])
        for k,g in ((u,ga),(v,gb)):
            np.add.at(step,(row,k),g*(w*residual)[:,None])
            np.add.at(count,(row,k),residual)
        turn=_cap(turn+.9*step/np.maximum(.0002,count)[...,None],limit)
        _protect(turn,joints,rot,data,side,photo,group)
    smooth=_smooth(turn,group,np.full((n,5),.034),fps)
    turn=.36*turn+.64*smooth
    _protect(turn,joints,rot,data,side,photo,group)
    turn[~good]=0.
    return _cap(turn,limit)


def _hand_cloud(joints,side,fingers,radii):
    # Cover the centre and edges of the palm separately from its fingers.
    wrist=20+side
    bases=joints[:,26+20*side:42+20*side:4]
    start=joints[:,wrist,None]
    palm=np.concatenate([start,start+.47*(bases-start),start+.84*(bases-start)],1)
    sizes=np.r_[.021,np.full(4,.018),np.full(4,.014),radii.ravel()]
    return np.concatenate([palm,fingers.reshape(len(joints),-1,3)],1),sizes


def _body(data,rot,joints):
    # Ellipsoid medial volumes measured on this bind mesh, in millimetres.
    # Overlap is intentional at the shoulders, pelvis and neck.
    solids=[
        (0,0,901,10,166,109,115),(3,0,990,14,149,94,102),
        (6,0,1082,39,133,107,82),(6,0,1172,38,136,111,87),
        (9,0,1283,31,161,139,103),(9,0,1361,18,165,87,89),
        (12,0,1479,18,54,90,53),(15,0,1629,55,82,109,103),
        (15,0,1569,92,63,71,64)]
    for s in (0,1):
        sign=1-2*s
        for x,y,z,rx,ry,rz in ((104,802,34,91,123,92),(112,689,38,82,130,83),
                                (133,558,37,62,109,68)):
            solids.append((1+s,x*sign,y,z,rx,ry,rz))
        solids.extend([(4+s,155*sign,463,39,51,91,53),
                       (4+s,169*sign,322,8,49,133,52)])
    specs=np.asarray(solids,float)
    id=specs[:,0].astype(int)
    offsets=specs[:,1:4]*.001-data['rest_joints'][id]
    centers=joints[:,id]+_apply(rot[:,id],offsets)
    return centers,rot[:,id],specs[:,4:]*.001


def _body_push(points,radius,body):
    centers,rotation,radii=body
    n=len(points)
    # Discard distant regions before touching individual finger samples.
    mn=points.min(1)
    mx=points.max(1)
    near=np.maximum(mn[:,None]-centers,centers-mx[:,None])
    row,part=np.where(np.max(near,axis=-1)<radii.max(1)+radius.max())
    cost=np.zeros((n,len(radii)))
    push=np.zeros((n,len(radii),3))
    if len(row):
        delta=points[row]-centers[row,part,None]
        size=radii[part,None]+radius[None,:,None]
        local=np.einsum('nvi,nij->nvj',delta,rotation[row,part])
        norm=_norm(local/size)
        # Signed first-order distance to a deformed solid, measured along its normal.
        slope=local/(size*size)
        depth=(1.-norm)*norm/np.maximum(_norm(slope),1.e-6)
        selected=depth.argmax(1)
        where=np.arange(len(row)),selected
        direction=_apply(rotation[row,part],_unit(slope[where]))
        cost[row,part]=np.maximum(0.,depth[where])
        push[row,part]=direction
    choice=cost.argmax(1)
    return cost.max(1),push[np.arange(n),choice],cost


def _pair_push(a,b,ra,rb):
    n=len(a)
    depth=np.zeros(n)
    push=np.zeros((n,3))
    sel=np.flatnonzero(((a.min(1)<b.max(1)+.05)&(b.min(1)<a.max(1)+.05)).all(1))
    if not len(sel):
        return depth,push
    delta=a[sel,:,None]-b[sel,None,:]
    overlap=ra[:,None]+rb[None,:]-_norm(delta)
    cut=np.maximum(0.,overlap)
    direction=np.sum(cut[...,None]*_unit(delta),axis=(1,2))
    # When digits already cross, their nearest normals disagree. The mean
    # separation of both palms resolves the direction without a side prior.
    base=a[sel,:9].mean(1)-b[sel,:9].mean(1)
    direction+=.8*_unit(base)*cut.sum((1,2))[:,None]
    depth[sel]=cut.max((1,2))
    push[sel]=_unit(direction)
    return depth,push


def _arm_move(joints,side,target):
    """Damped wrist target. Rotate each link, keeping hand orientation fixed."""
    a=joints[:,18+side]-joints[:,16+side]
    b=joints[:,20+side]-joints[:,18+side]
    aim=a+b+target
    turns=np.zeros((len(a),2,3))
    initial=np.stack([a,b],axis=1)
    links=initial.copy()
    for _ in range(3):
        residual=aim-links.sum(1)
        metric=np.eye(3)*(.004+np.sum(links**2,(1,2)))[:,None,None]-np.swapaxes(links,1,2)@links
        correction=np.linalg.solve(metric,residual[:,:,None])[:,:,0]
        turns=_cap(turns+np.cross(links,correction[:,None]),.114)
        links=_apply(_rotation(turns),initial)
    return turns,links.sum(1)-a-b


def _arms(joints,clouds,body,group,fps,valid):
    pa,pb=[v for v,_ in clouds]
    ra,rb=[v for _,v in clouds]
    n=len(pa)
    def test(offset):
        a,b=pa+offset[:,0,None],pb+offset[:,1,None]
        da,na,ca=_body_push(a,ra,body)
        db,nb,cb=_body_push(b,rb,body)
        gap,direction=_pair_push(a,b,ra,rb)
        push=np.stack([da[:,None]*na,db[:,None]*nb],1)
        push+=gap[:,None,None]*np.array([.56,-.56])[None,:,None]*direction[:,None]
        return np.stack([da,db],1),gap,push,np.stack([ca,cb],1)
    target=np.zeros((n,2,3))
    depth,gap,push,parts=test(target)
    initial=depth+gap[:,None]
    used=(initial>.003)&valid[:,None]
    if not used.any():
        return np.zeros((n,2,2,3))
    for _ in range(4):
        target=_cap(target+push*np.array([.90,.90,1.20]),.048)
        target[~used]=0.
        _,_,push,_=test(target)
    target=_smooth(target,group,np.full((n,2),.030),fps)*.45+target*.55
    target[~used]=0.
    turns=np.zeros((n,2,2,3))
    moved=np.zeros((n,2,3))
    for s in range(2):
        turn,change=_arm_move(joints,s,target[:,s])
        turns[:,s],moved[:,s]=turn,change
    after,gap2,_,parts2=test(moved)
    improved=initial-(after+gap2[:,None])>.0005
    # Avoid resolving a face contact by pushing into the chest, opposite
    # hand or thigh. Tiny differences between overlapping primitives on
    # the same body region have no effect on this check.
    new_body=np.zeros_like(used)
    for ids in (slice(0,6),slice(6,9),slice(9,14),slice(14,19)):
        new_body |= parts2[:,:,ids].max(2)>np.maximum(.003,parts[:,:,ids].max(2)+.002)
    good=used&improved&~new_body&(gap2<=np.maximum(.001,gap+.001))[:,None]
    turns[~good]=0.
    # Taper the correction (not the motion) on approach and release.
    smooth=_smooth(turns.reshape(n,2,6),group,np.full((n,2),.042),fps).reshape(turns.shape)
    turns=.16*turns+.84*smooth
    turns[~good]=_cap(turns[~good],.015)
    turns[~valid]=0.
    return turns


def refine(motion,performance,data,rot,joints,valid):
    """Post-FK pass. A fully occluded hand may also rotate about its wrist."""
    if performance is None or 'owners' not in performance or 'cuts' not in performance:
        return {}
    fps=float(motion['fps'])
    n=len(joints)
    # Retain untouched inputs on both sides of each block for the temporal
    # window. Limit the memory of all pairwise sample-distance matrices.
    if n>512:
        # Digit smoothing feeds the wrist proposal and then the final
        # correction. Cover all three kernels plus the velocity check.
        pad=5*max(2,round(.14*fps))+3
        pieces=[]
        tail=None
        for left in range(0,n,384):
            right=min(n,left+384)
            start=max(left-pad,0)
            window=slice(start,min(n,right+pad))
            core=slice(left-start,right-start)
            perf={k:performance[k][window] for k in ('owners','cuts','photo','wrist_views') if k in performance}
            r,j=rot[window].copy(),joints[window].copy()
            if tail is not None:
                r[:pad],j[:pad]=tail
            if right<n:
                tail=r[core][-pad:].copy(),j[core][-pad:].copy()
            result=_block(fps,perf,data,r,j,valid[window])
            rot[left:right],joints[left:right]=r[core],j[core]
            pieces.append({k:v[core].copy() for k,v in result.items()})
        return {k:np.concatenate([x[k] for x in pieces]) for k in pieces[0]}
    return _block(fps,performance,data,rot,joints,valid)


def _penetration(points,tri,axis):
    """Oriented half-ray crossing count and outward exit distance.

    A hand sample behind the leg has cancelling entry and exit signs.
    Only samples inside the actual skinned surface request displacement.
    """
    side=np.array([axis[2],0.,-axis[0]])
    a,b,c=tri.transpose(1,0,2)
    u,v=points@side,points[:,1]
    x,y=tri@side,tri[...,1]
    lo=x.min(1)
    hi=x.max(1)
    bottom=y.min(1)
    top=y.max(1)
    use=np.flatnonzero((lo<=u.max())&(hi>=u.min())&(top>=v.min())&(bottom<=v.max()))
    if not len(use):
        return 0.
    inside=(u[None]>=lo[use,None])&(u[None]<=hi[use,None])
    inside &= (v[None]>=bottom[use,None])&(v[None]<=top[use,None])
    candidate,p=np.where(inside)
    if not len(p):
        return 0.
    k=use[candidate]
    x1,x2=x[k,1]-x[k,0],x[k,2]-x[k,0]
    y1,y2=y[k,1]-y[k,0],y[k,2]-y[k,0]
    det=x1*y2-y1*x2
    inv=np.divide(1.,det,out=np.zeros_like(det),where=abs(det)>1.e-11)
    dx,dy=u[p]-x[k,0],v[p]-y[k,0]
    s=(dx*y2-dy*x2)*inv
    t=(dy*x1-dx*y1)*inv
    ok=(s>0.)&(t>0.)&(s+t<1.)
    k,p,s,t,det=k[ok],p[ok],s[ok,None],t[ok,None],det[ok]
    ahead=((a[k]-points[p])+(b[k]-a[k])*s+(c[k]-a[k])*t)@axis
    mask=ahead>0.
    winding=np.bincount(p[mask],np.sign(det[mask]),minlength=len(points))
    out=mask&(det>0.)&(winding[p]>0.)
    if not out.any():
        return 0.
    exit_dist=np.full(len(points),np.inf)
    np.minimum.at(exit_dist,p[out],ahead[out])
    depth=exit_dist[np.isfinite(exit_dist)]
    return float(depth.max())


def _mesh_clearance(data,rot,joints,good,shift,step_limit=.026):
    """Refine only measured crossings at the interface of pelvis and legs."""
    owner=data['skin_indices'][:,0]
    f=data['faces']
    body=f[(owner[f]<16).all(1)]
    body=body[np.isin(owner[body],[0,1,2,3,4,5,6,9]).sum(1)>=2]
    # Loose whole-arm bounds avoid skinning the full body on clean frames.
    mn=joints[:,[0,1,2,4,5]].min(1)-[.139,.09,.165]
    mx=joints[:,[0,1,2,4,5]].max(1)+[.139,.142,.165]
    for s in (0,1):
        wrist=20+s
        first=22+20*s
        samples=joints[:,np.r_[wrist,first:first+20]]
        near=((samples.min(1)<mx+.027)&(samples.max(1)>mn-.027)).all(1)
        # During floor work the bent knee can sit above the hip. A low
        # hand on the other side must still serve as an immovable support.
        top=np.maximum(joints[:,0,1],joints[:,4:6,1].max(1))
        near &= good[:,s] & (samples[:,:,1].min(1)<top+.079)
        near &= _norm(joints[:,20]-joints[:,21])>.335
        if not near.any():
            continue
        hand=np.flatnonzero((owner==wrist)|((owner>=first)&(owner<first+20)))
        v,back=np.unique(np.concatenate((hand,body.ravel())),return_inverse=True)
        back=back.ravel()
        hidx=back[:len(hand)]
        tidx=back[len(hand):].reshape(-1,3)
        ids=data['skin_indices'][v]
        offset=data['rest_vertices'][v,None]-data['rest_joints'][ids]
        w=data['skin_weights'][v,:,None]
        for i in np.flatnonzero(near):
            vertices=(_apply(rot[i,ids],offset)+joints[i,ids])
            vertices=np.sum(w*vertices,1)
            points=vertices[hidx]
            tri=vertices[tidx]
            keep=(tri[:,:,1].max(1)>=points[:,1].min())&(tri[:,:,1].min(1)<=points[:,1].max())
            tri=tri[keep]
            if not len(tri):
                continue
            palm=.5*(joints[i,wrist]+joints[i,first+4:first+20:4].mean(0))
            hips=joints[i,1:3]
            legs=joints[i,4:6]-hips
            foot=hips+legs*np.clip(np.sum((palm-hips)*legs,1)/np.sum(legs*legs,1),0.,1.)[:,None]
            nearest=foot[np.argmin(_norm(palm-foot))]
            axis=_unit((palm-nearest)*[1.,0.,1.])
            raised_knee=palm[1]>joints[i,0,1]+.08
            if raised_knee:
                # The bent knee's surface normal can point away from the
                # extended thigh axis. Follow the local skin on that side.
                outward=_exit_contact(points,tri)
                if _norm(outward)>.0005:
                    axis=_unit(outward*[1.,0.,1.])
            # Subsequent foot locking may rotate the thigh slightly around
            # the hip. Reserve a small near-contact band proportional to the
            # distance from that pivot. Probe only the actual skin.
            lever=np.clip(palm[1]-joints[i,0,1] if raised_knee else
                          joints[i,0,1]-points[:,1].min(),0.,.22)
            band=.031*lever
            amount=_penetration(points-band*axis,tri,axis)
            if amount<.00005:
                continue
            # Prefer a small shift that frees the skin. Limit both this
            # pass and the combined wrist motion from the original take.
            original=shift[i,s].astype(float)
            along=float(axis@original)
            # Leave a small numerical margin. A rotation may have a tiny
            # transverse residual and must not lose its entire correction
            # when the requested displacement is exactly at the cap.
            limit=np.sqrt(max(0.,.04796**2-float(original@original)+along**2))-along
            if limit<=0.:
                continue
            max_step=step_limit*1.45 if raised_knee and step_limit>.01 else step_limit
            target=axis*min(max_step,amount+.0018+.009*lever,limit)
            if raised_knee and _norm(outward)>.0005:
                # Keep a vertical component for the palm / kneecap contact.
                # Only the raised wrist moves. The ray test itself stays in
                # a horizontal plane so it can also protect the floor.
                dy=outward[1]/max(.001,_norm(outward[[0,2]]))
                target[1]=_norm(target)*np.clip(dy,-.65,.65)
                target=_cap(target,min(limit,max_step))
            turn,move=_arm_move(joints[i:i+1],s,target[None])
            if _norm(original+move[0])>.048:
                continue
            final=_penetration(points+move[0]-band*axis,tri,axis)
            if final>amount*.92:
                continue
            before=joints[i,wrist].copy()
            for t,bone in enumerate((16+s,18+s)):
                rot[i,bone]=_rotation(turn[0,t])@rot[i,bone]
                joints[i,bone+2]=joints[i,bone]+rot[i,bone]@(data['rest_joints'][bone+2]-data['rest_joints'][bone])
            delta=joints[i,wrist]-before
            shift[i,s]+=delta
            joints[i,first:first+20]+=delta


def _exit_contact(points,tri):
    """Trace camera rays through the actual skin. Paired crossings keep
    a hand just in front of or behind another surface free of forces."""
    zero=np.zeros(3)
    mn=tri.min((0,1))
    mx=tri.max((0,1))
    points=points[((points>mn)&(points<mx)).all(1)]
    if not len(points):
        return zero
    lo=tri[:,:,:2].min(1)
    hi=tri[:,:,:2].max(1)
    sel=np.flatnonzero(((lo<points[:,:2].max(0))&(hi>points[:,:2].min(0))).all(1))
    if not len(sel):
        return zero
    inside=(points[None,:,0]>=lo[sel,None,0])&(points[None,:,0]<=hi[sel,None,0])
    inside&=(points[None,:,1]>=lo[sel,None,1])&(points[None,:,1]<=hi[sel,None,1])
    k,p=np.where(inside)
    if not len(k):
        return zero
    a,b,c=tri[sel[k]].astype(float).transpose(1,0,2)
    u,v=b-a,c-a
    normal=np.cross(u,v)
    d=points[p]-a
    det=normal[:,2]
    inv=np.divide(1.,det,out=np.zeros_like(det),where=abs(det)>1.e-12)
    s=(d[:,0]*v[:,1]-d[:,1]*v[:,0])*inv
    t=(u[:,0]*d[:,1]-u[:,1]*d[:,0])*inv
    hit=(s>0.)&(t>0.)&(s+t<1.)
    ray=u[:,2]*s+v[:,2]*t-d[:,2]
    front=hit&(ray>0.)
    back=hit&(ray<0.)
    n=len(points)
    outer=np.bincount(p[front],np.sign(det[front]),minlength=n)
    inner=np.bincount(p[back],np.sign(det[back]),minlength=n)
    exit=hit&(outer[p]>0.)&(inner[p]<0.)&(ray*det>0.)
    if not exit.any():
        return zero
    nearest=np.full(n,np.inf)
    np.minimum.at(nearest,p[exit],abs(ray[exit]))
    chosen=exit&(abs(ray)<=nearest[p])
    direction=_unit(normal[chosen])
    depth=ray[chosen]*direction[:,2]
    # Tangencies are contacts. A deep overlap can produce opposed normals.
    # Use the dominant exit side, then fit to the inliers on that side.
    if not len(depth) or depth.max()<.00045:
        return zero
    weights=np.minimum(.018,depth)**2
    outward=_unit(weights@direction)
    inlier=direction@outward>.3
    if not inlier.any():
        return zero
    normal=_unit(weights[inlier]@direction[inlier])
    amount=np.percentile(depth[inlier],93)
    return normal*min(.045,amount*1.16+.0013)


def _escape_plane(a,b,local):
    """Fit one separating plane for a connected patch of deep contacts.

    Exits from individual triangles disagree when a digit goes through the
    other palm. Look for a short translation that frees the whole patch.
    Only called after confirming that samples actually lie inside the skin.
    """
    length=_norm(local)
    if length<.0007:
        return local
    center=_unit(a.mean(0)-b.mean(0))
    axis=local/length
    directions=_unit(np.indices((3,3,3)).reshape(3,-1).T-1.)
    directions=directions[(directions@center>.08)&(directions@axis>-.25)]
    directions=np.vstack([axis,center,_unit(center+axis),directions])
    def gaps(dirs):
        low=np.einsum('ij,kj->ik',a,dirs).min(0)
        high=np.einsum('ij,kj->ik',b,dirs).max(0)
        return high-low
    gap=gaps(directions)
    best=directions[np.argmin(gap)]
    nearby=_unit(best[None]+.31*(np.indices((3,3,3)).reshape(3,-1).T-1.))
    cost=gaps(nearby)
    w=np.exp((cost.min()-cost)/.002)
    best=_unit(w@nearby)
    room=gaps(best[None])[0]
    if room<=.0 or room>max(.047,2.7*length+.005):
        return local
    return best*min(.051,room+.002)


def _upper_clearance(data,rot,joints,good,shift,group,fps):
    """Refine residual head and opposing-hand contacts on the posed mesh.
    Only arm links rotate. Keep the hand's world orientation and grip."""
    owner=data['skin_indices'][:,0].astype(int)
    masks=[(owner==20+s)|((owner>=22+20*s)&(owner<42+20*s)) for s in (0,1)]
    masks.append((owner==12)|(owner==15))
    masks.append(np.isin(owner,[0,3,6,9,13,14]))
    points=[joints[:,22+20*s:42+20*s] for s in (0,1)]
    mn=np.stack([v.min(1) for v in points],1)-.031
    mx=np.stack([v.max(1) for v in points],1)+.031
    head=joints[:,[12,15]]
    near=((mn<head.max(1)[:,None]+[.149,.172,.149])&
          (mx>head.min(1)[:,None]-[.149,.065,.149])).all(-1)
    pair=((mn[:,0]<mx[:,1])&(mn[:,1]<mx[:,0])).all(-1)
    spine=joints[:,[0,3,6,9]]
    chest=((mn<spine.max(1)[:,None]+[.17,.16,.15])&
           (mx>spine.min(1)[:,None]-[.17,.07,.15])).all(-1)
    rows=np.flatnonzero(good&(near.any(1)|pair|chest.any(1)))
    if not len(rows):
        return
    groups=[]
    for mask in masks:
        vertices=np.flatnonzero(mask)
        faces=data['faces']
        faces=faces[mask[faces].all(1)]
        ids=data['skin_indices'][vertices]
        delta=data['rest_vertices'][vertices,None]-data['rest_joints'][ids]
        weights=data['skin_weights'][vertices,:,None]
        groups.append((ids,delta,weights,np.searchsorted(vertices,faces)))
    def skin(i,k):
        ids,delta,weights,faces=groups[k]
        verts=np.sum((_apply(rot[i,ids],delta)+joints[i,ids])*weights,1)
        return verts,verts[faces]
    n=len(joints)
    targets=np.zeros((n,2,3))
    for i in rows:
        hands=[skin(i,s) if pair[i] or near[i,s] or chest[i,s] else None for s in (0,1)]
        if near[i].any():
            skull,face=skin(i,2)
            for s in np.flatnonzero(near[i]):
                verts=hands[s][0]
                targets[i,s]=_escape_plane(verts,skull,_exit_contact(verts[::2],face))
        if pair[i]:
            a=_exit_contact(hands[0][0][::2],hands[1][1])
            b=_exit_contact(hands[1][0][::2],hands[0][1])
            sep=a-b
            if _norm(sep)>.0004:
                desired=_unit(sep)*max(_norm(a),_norm(b))*1.45
                desired=_escape_plane(hands[0][0],hands[1][0],desired)
                along=(targets[i,0]-targets[i,1])@_unit(desired)
                extra=_unit(desired)*max(0.,_norm(desired)-along)*.5
                targets[i,0]+=extra
                targets[i,1]-=extra
        if chest[i].any():
            _,torso=skin(i,3)
            for s in np.flatnonzero(chest[i]):
                # Check the proposed separation too. A downward escape from
                # the cheek must not drive fingertips into the upper chest.
                moved=hands[s][0][::3]+_cap(targets[i,s],.036)
                fix=_exit_contact(moved,torso)
                targets[i,s]+=_cap(fix,.014)
    if not targets.any():
        return
    targets=_cap(targets,.038)
    # Filter only the correction. A slow, sustained contact should not
    # inherit the changing signs of the nearest triangle on every frame.
    relative=joints[:,20:22]-joints[:,16:18]
    speed=_norm(np.diff(relative,axis=0))*fps
    speed[group[1:]!=group[:-1]]=0.
    rate=np.zeros((n,2))
    rate[1:]=speed
    rate[:-1]=np.maximum(rate[:-1],speed)
    moving=np.clip((rate-.45)/.48,0.,1.)
    filtered=_smooth(targets,group,.064-.030*moving,fps)
    target=filtered+(.74*moving)[...,None]*(targets-filtered)
    off=_norm(targets)<.0002
    target[off]=_cap(target[off],.004)
    target[~good]=0.
    rest=data['rest_joints']
    for s in (0,1):
        ids=np.flatnonzero(_norm(target[:,s])>.0001)
        if not len(ids):
            continue
        # The two clearance passes share one total wrist displacement budget.
        delta=target[ids,s]
        prev=shift[ids,s].astype(float)
        along=np.sum(prev*_unit(delta),1)
        limit=np.sqrt(np.maximum(0.,.04798**2-_norm(prev)**2+along**2))-along
        delta=_cap(delta,np.maximum(0.,limit))
        turns,move=_arm_move(joints[ids],s,delta)
        ok=(_norm(move+prev)<.048)&(np.sum(move*delta,1)>.0000001)
        ids,turns=ids[ok],turns[ok]
        if not len(ids):
            continue
        start=joints[ids,20+s].copy()
        for j,bone in enumerate((16+s,18+s)):
            rot[ids,bone]=_rotation(turns[:,j])@rot[ids,bone]
            joints[ids,bone+2]=joints[ids,bone]+_apply(rot[ids,bone],rest[bone+2]-rest[bone])
        change=joints[ids,20+s]-start
        shift[ids,s]+=change
        joints[ids,22+20*s:42+20*s]+=change[:,None]


def _hidden_palm(fps,performance,data,rot,joints,raised,shift,group):
    """Deflect a hidden hand around its fixed wrist, retaining finger pose.

    Only consider a raised wrist next to the pelvis, after a large arm
    correction failed to clear a digit. Reject even weak image evidence.
    """
    turns=np.zeros((len(joints),2,3))
    if 'photo' not in performance or 'wrist_views' not in performance:
        return turns
    unseen=~np.isfinite(performance['photo']).any((2,3))
    confidence=np.nan_to_num(performance['wrist_views'][:,:,:,0,3]).max(2)
    free=raised&unseen&(confidence<.15)&(joints[:,20:22,1]<joints[:,0,None,1]+.12)
    check=free&(_norm(shift)>.035)
    if not check.any():
        return turns
    owner=data['skin_indices'][:,0]
    f=data['faces']
    body=f[(owner[f]<16).all(1)]
    body=body[np.isin(owner[body],[0,1,2,3,4,5,6,9]).sum(1)>=2]
    for s in (0,1):
        if not check[:,s].any():
            continue
        wrist=20+s
        first=22+20*s
        hand=np.flatnonzero((owner>=first)&(owner<first+20))
        finger=(owner[hand].astype(int)-first)//4
        v,back=np.unique(np.concatenate((hand,body.ravel())),return_inverse=True)
        back=back.ravel()
        ids=data['skin_indices'][v]
        offset=data['rest_vertices'][v,None]-data['rest_joints'][ids]
        weights=data['skin_weights'][v,:,None]
        for i in np.flatnonzero(check[:,s]):
            points=np.sum(weights*(_apply(rot[i,ids],offset)+joints[i,ids]),1)
            digits=points[back[:len(hand)]]
            tri=points[back[len(hand):]].reshape(-1,3,3)
            tri=tri[(tri[:,:,1].max(1)>=digits[:,1].min())&
                    (tri[:,:,1].min(1)<=digits[:,1].max())]
            if not len(tri):
                continue
            pushes=np.array([_exit_contact(digits[finger==k],tri) for k in range(5)])
            k=_norm(pushes).argmax()
            depth=_norm(pushes[k])
            if depth<.0005:
                continue
            lever=joints[i,first+4*k+3]-joints[i,wrist]
            gradient=np.cross(lever,_unit(pushes[k]))
            angle=min(.16,(depth+.001)/max(.02,_norm(gradient)))
            turns[i,s]=_unit(gradient)*angle
        # Ease into the same correction for adjacent missing samples only.
        # A detected hand or a new owner breaks the propagation immediately.
        raw=turns[:,s].copy()
        gap=np.cumsum(~free[:,s]|(group!=np.roll(group,1)))
        span=max(1,round(.07*fps))
        for lag in range(1,min(span+1,len(joints))):
            ratio=np.cos(.5*np.pi*lag/(span+1))**1.8
            for step in (-lag,lag):
                moved=np.roll(raw,step,axis=0)*ratio
                keep=(gap==np.roll(gap,step))&free[:,s]&(_norm(moved)>_norm(turns[:,s]))
                if step<0:
                    keep[step:]=False
                else:
                    keep[:step]=False
                turns[keep,s]=moved[keep]
        rows=np.flatnonzero(_norm(turns[:,s])>.0)
        if not len(rows):
            continue
        matrix=_rotation(turns[rows,s])
        select=rows[:,None],np.r_[wrist,first:first+20][None]
        center=joints[rows,wrist,None]
        joints[select]=center+_apply(matrix[:,None],joints[select]-center)
        rot[select]=matrix[:,None]@rot[select]
    return turns


def _support_fingers(turn,fixed):
    # Spread around world up where a hand can support the body. This keeps
    # every digit's height, including blended skin, and fixes the palm.
    turn[fixed,:,0]=0.
    turn[fixed,:,2]=0.
    turn[fixed,:,1]=np.clip(turn[fixed,:,1],-.088,.088)


def _block(fps,performance,data,rot,joints,valid):
    n=len(joints)
    owners=np.asarray(performance['owners'])
    live=np.asarray(valid,bool)&(owners>=0)
    # Wrist support can define the floor for inversions and floor work.
    raised=live[:,None]&(joints[:,20:22,1]-joints[:,7:9,1].min(1)[:,None]>.26)
    good=raised.all(1)
    # With a cropped lower body, unreliable ankles can project above the
    # waist. Both hands high on an upright torso cannot support the floor.
    # Restrict this exception to the hands, never use it for leg avoidance.
    high=(joints[:,16:18,1].min(1)>joints[:,0,1]+.30)
    high&=joints[:,20:22,1].min(1)>joints[:,0,1]+.21
    free=good|(high&np.asarray(valid,bool)&(owners>=0))
    mobile=raised|free[:,None]
    fingers=np.cumsum(np.asarray(performance['cuts'],bool)|~live|~np.roll(live,1)|
                      (owners!=np.roll(owners,1)))
    runs=np.cumsum(np.asarray(performance['cuts'],bool)|~free|~np.roll(free,1)|
                   (owners!=np.roll(owners,1)))
    changes=(np.asarray(performance['cuts'],bool)|~good|~np.roll(good,1)|
             (owners!=np.roll(owners,1)))
    group=np.cumsum(changes)
    clouds=[]
    base_rotation=rot[:,22::4].copy()
    digit_angle=np.zeros((n,2,5),np.float32)
    for s in range(2):
        centers,radius=_fingers(data,rot,joints,s)
        ids=22+20*s+4*np.arange(5)
        origin=joints[:,ids].astype(float)
        turn=_digit_avoid(centers,radius,origin,fingers,fps)
        _protect(turn,joints,rot,data,s,performance.get('photo'),fingers)
        _support_fingers(turn,~mobile[:,s])
        turn[~live|(free&~good)]=0.
        digit_angle[:,s]=_norm(turn)
        row,k=np.where(digit_angle[:,s]>1.e-6)
        if len(row):
            matrix=_rotation(turn[row,k])[:,None]
            pivot=origin[row,k,None]
            select=row[:,None],ids[k,None]+np.arange(4)
            joints[select]=pivot+_apply(matrix,joints[select]-pivot)
            rot[select]=matrix@rot[select]
            centers[row,k]=pivot+_apply(matrix,centers[row,k]-pivot)
        clouds.append(_hand_cloud(joints,s,centers,radius))
    body=_body(data,rot,joints)
    turns=_arms(joints,clouds,body,group,fps,good)
    shift=np.zeros((n,2,3),np.float32)
    rest=data['rest_joints']
    for s in (0,1):
        rows=np.flatnonzero(_norm(turns[:,s]).max(1)>1.e-6)
        if not len(rows):
            continue
        start=joints[rows,20+s].copy()
        for t,bone in enumerate((16+s,18+s)):
            rot[rows,bone]=_rotation(turns[rows,s,t])@rot[rows,bone]
            joints[rows,bone+2]=joints[rows,bone]+_apply(rot[rows,bone],rest[bone+2]-rest[bone])
        shift[rows,s]=joints[rows,20+s]-start
        joints[rows,22+s*20:42+s*20]+=shift[rows,s,None]
    _mesh_clearance(data,rot,joints,raised,shift)
    for s in range(2):
        ids=22+20*s+4*np.arange(5)
        turn=_skin_separation(data,rot,joints,s,fingers,fps,performance.get('photo'),live)
        _support_fingers(turn,~mobile[:,s])
        row,k=np.where(_norm(turn)>1.e-6)
        if len(row):
            matrix=_rotation(turn[row,k])[:,None]
            pivot=joints[row,ids[k]][:,None].astype(float)
            select=row[:,None],ids[k,None]+np.arange(4)
            joints[select]=pivot+_apply(matrix,joints[select]-pivot)
            rot[select]=matrix@rot[select]
    _upper_clearance(data,rot,joints,free,shift,runs,fps)
    relative=rot[:,22::4].astype(float)@base_rotation.astype(float).swapaxes(-1,-2)
    sine=_norm((relative-relative.swapaxes(-1,-2))[...,[2,0,1],[1,2,0]])*.5
    cosine=(np.trace(relative,axis1=-1,axis2=-2)-1.)*.5
    digit_angle[:]=np.arctan2(sine,cosine).reshape(n,2,5)
    deflection=_hidden_palm(fps,performance,data,rot,joints,raised,shift,fingers)
    return {'hand_clearance_shift':shift,'hand_clearance_finger_radians':digit_angle,
            'hand_clearance_wrist_radians':deflection}
