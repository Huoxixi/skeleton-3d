# SPDX-License-Identifier: GPL-3.0-only
"""Independent wrist-centred metric hand reconstruction from local crops.

Input observations are hypotheses from the same monocular image, not
independent calibrated cameras. The source wrist is the origin, in metres,
+X right, +Y up and +Z toward the viewer. Absolute wrist depth is a separate
body estimate. A missing observation is not evidence for a neutral pose.
"""
import numpy as np


def norm(x):
    return np.linalg.norm(x,axis=-1)


def unit(x):
    return x/np.maximum(1.e-9,norm(x))[...,None]


def axes(x):
    mcp=x[...,5::4,:]
    across=unit(mcp[...,0,:]-mcp[...,-1,:])
    normal=unit(np.cross(across,mcp.mean(-2)))
    return np.stack((across,np.cross(normal,across),normal),-1)


def _proposals(world,views,photo,eligible):
    """Select a spatially associated wrist and fuse only agreeing crops."""
    finite=np.isfinite(world).all((2,3))&np.isfinite(views).all((2,3))
    world=np.where(finite[...,None,None],world,0.)*[1.,-1.,-1.]
    world-=world[:,:,:1].copy()
    pixel=np.where(finite[...,None,None],views[...,:2],0.)
    local=(pixel-pixel[:,:,:1])*[1.,-1.]
    confidence=np.where(finite,views[:,:,0,3],0.)
    # Fit the crop projection without rescaling Z by its apparent width.
    obs=world[...,:2]
    scale=(obs*local).sum((2,3))/np.maximum(1.e-8,(obs*obs).sum((2,3)))
    radius=np.maximum(1.,np.median(norm(local[:,:,5::4]),axis=-1))
    size=np.median(norm(world[:,:,5::4]),axis=-1)
    distance=norm(scale[...,None,None]*obs-local)/radius[...,None]
    residual=np.sqrt(np.mean(distance**2,axis=-1))
    metric=world[:,:,1:].reshape(len(world),3,5,4,3)
    links=norm(np.diff(metric,axis=3))
    plausible=(links.min((2,3))>.004)&(links.max((2,3))<.078)
    base=axes(world)
    good=(eligible[:,None]&finite&plausible&(size>.042)&(size<.128)&
          (np.abs(np.linalg.det(base)-1.)<.01)&(scale>0.)&(radius>=6.)&
          (confidence>.36)&(residual<.38))
    support=np.isfinite(photo).all(-1)
    common=support[:,5::4]&support[:,:1]
    witnessed=common.sum(-1)>=2
    ray=np.where(common[...,None],photo[:,5::4]-photo[:,:1],0.).sum(1)
    pred=(local[:,:,5::4]*common[:,None,:,None]).sum(2)
    cosine=(unit(ray[:,None]*[1.,-1.])*unit(pred)).sum(-1)
    shift=norm(pixel[:,:,0]-photo[:,None,0])/radius
    agrees=(cosine>.82)&(shift<.73)
    good &= ~witnessed[:,None]|agrees
    # Two rotations of a crop can still represent different hands.
    offset=norm(pixel[:,:,None,0]-pixel[:,None,:,0])/radius[:,:,None]
    distance3=norm(world[:,:,None]-world[:,None,:]).mean(3)
    angle=(base[:,:,None,:,1]*base[:,None,:,:,1]).sum(-1)
    agree=(offset<.50)&(angle>.85)&(distance3<.033)&good[:,:,None]&good[:,None,:]
    rank=np.where(good,confidence-.64*residual+.24*agree.sum(2),-1.)
    chosen=agree[np.arange(len(world)),rank.argmax(1)]
    count=chosen.sum(1)
    conf=np.clip((confidence-.35)/.51,0.,1.)*np.clip(1.3-2.5*residual,0.,1.)
    weights=chosen*conf
    weights/=np.maximum(1.e-6,weights.sum(1,keepdims=True))
    def mean(x):
        return np.einsum('nk,nk...->n...',weights,x)
    target=mean(world)
    projected=mean(local/np.maximum(1.,scale[...,None,None]))
    strength=mean(conf)*np.where(count>=2,1.,.64)
    strength*=np.where(witnessed,1.,np.where(count>=2,.73,0.))
    accepted=(strength>=.23)&(norm(target[:,5::4].mean(1))>.024)
    strength*=accepted
    # A crooked or inconsistent individual digit should not veto the others.
    deviation=mean(norm(metric-target[:,None,1:].reshape(len(world),1,5,4,3))).mean(-1)
    reproj=mean(distance[:,:,1:].reshape(len(world),3,5,4)).mean(-1)
    quality=np.clip(1.22-deviation/.023-reproj*.98,0.,1.)*strength[:,None]
    return target,projected,strength,quality,count


def _reconstruct(x,uv,confidence,digits,group,fps):
    """Constrained five-chain fit with per-subject, per-link metric lengths."""
    n=len(x)
    seen=confidence>0
    endpoints=x[:,1:].reshape(n,5,4,3)
    goal=uv[:,1:].reshape(n,5,4,2)
    unit_links=np.diff(endpoints,axis=2,prepend=np.zeros((n,5,1,3)))
    lengths=norm(unit_links)
    # Estimate physical link lengths from reliable frames within one take.
    # Prefix each digit with a metacarpal running directly from the wrist.
    for block in np.split(np.arange(n),np.flatnonzero(group[1:]!=group[:-1])+1):
        live=block[seen[block]]
        if not len(live):
            continue
        select=live[confidence[live]>=np.median(confidence[live])]
        lengths[block]=np.median(lengths[select],axis=0)
    links=unit(unit_links)*lengths[...,None]
    for _ in range(5):
        p=np.cumsum(links,axis=2)
        error=endpoints-p
        error[...,:2]+=.54*(goal-p[...,:2])
        # Projected gradient on each serial link, preserving signed depth.
        grad=np.cumsum(error[:,:,::-1],axis=2)[:,:,::-1]
        links=unit(links+grad*.076)*lengths[...,None]
    # Bridge only short, consistent gaps between supported 3-D observations.
    # Shortened confidence and a distinct mask survive into the solver.
    filled=np.zeros(n,bool)
    found=np.flatnonzero(seen)
    for a,b in zip(found,found[1:]):
        if b==a+1 or group[a]!=group[b] or b-a>1+round(.10*fps):
            continue
        fa,fb=axes(x[[a,b]])
        if fa[:,1]@fb[:,1]<.72 or fa[:,2]@fb[:,2]<.65:
            continue
        u=np.arange(1,b-a)[:,None,None,None]/(b-a)
        mixed=(1.-u)*unit(links[a])+u*unit(links[b])
        if norm(mixed).min()<.60:
            continue
        links[a+1:b]=unit(mixed)*lengths[a+1:b,...,None]
        confidence[a+1:b]=.30*min(confidence[a],confidence[b])
        digits[a+1:b]=.30*np.minimum(digits[a],digits[b])
        filled[a+1:b]=True
    xyz=np.zeros((n,21,3))
    xyz[:,1:]=np.cumsum(links,axis=2).reshape(n,20,3)
    frame=axes(xyz)
    xyz[~(seen|filled)]=np.nan
    frame[~(seen|filled)]=np.nan
    return xyz,frame,seen,filled


def solve(perf,valid,fps):
    if 'wrist_world' not in perf or 'wrist_views' not in perf:
        return {}
    n=len(valid)
    if perf['wrist_world'].shape!=(n,2,3,21,3) or perf['wrist_views'].shape!=(n,2,3,21,4):
        raise ValueError('Hand crop and metric point clocks must match the body track')
    owner=np.asarray(perf['owners'])
    eligible=valid&(owner>=0)
    group=np.cumsum(perf['cuts']|~eligible|~np.roll(eligible,1)|(owner!=np.roll(owner,1)))
    result={}
    for side in range(2):
        x,uv,c,d,k=_proposals(perf['wrist_world'][:,side],perf['wrist_views'][:,side],
                               perf['photo'][:,side],eligible)
        xyz,frame,seen,filled=_reconstruct(x,uv,c,d,group,fps)
        for key,value in dict(xyz=xyz,palm=frame,confidence=c,digit_confidence=d,
                              observed=seen,bridged=filled,crops=k.astype(np.uint8)).items():
            if value.dtype.kind=='f':
                value=value.astype(np.float32)
            result.setdefault('hand_metric_'+key,[]).append(value)
    return {key:np.stack(values,axis=1) for key,values in result.items()}
