# SPDX-License-Identifier: GPL-3.0-only
"""Retarget visible finger chains independently, with temporal support across short gaps."""
import math
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from native_anon_performance_mesh import hand_bones, SIDES


def unit(x):
    return x/max(1e-9,np.linalg.norm(x))


def angle2(a,b):
    return math.atan2(a[0]*b[1]-a[1]*b[0],np.dot(a,b))


def limited_turn(a,b,maximum,gain):
    q=Vector(a).rotation_difference(Vector(b))
    return Quaternion(q.axis,min(maximum,q.angle)*gain).to_matrix()


def evidence_tracks(data, fps):
    photo=data['photo']; direct=data['digits']; n=len(photo)
    observations=np.full((n,2,21,3),np.nan)
    quality=np.zeros((n,2,21))
    for i in range(n):
        for j in range(2):
            a,b=photo[i,j],direct[i,j]
            if not np.isfinite(a[0]).all() and not np.isfinite(b[0,:2]).all():continue
            for idx in range(21):
                has_a=np.isfinite(a[idx]).all() and np.isfinite(a[0]).all()
                has_b=np.isfinite(b[idx,:2]).all() and np.isfinite(b[0,:2]).all()
                if has_b:
                    observations[i,j,idx]=b[idx]-b[0];quality[i,j,idx]=.94
                    if has_a:
                        ray=a[idx]-a[0]
                        if np.linalg.norm(observations[i,j,idx,:2]-ray)<8:
                            observations[i,j,idx,:2]=.8*observations[i,j,idx,:2]+.2*ray
                elif has_a:
                    observations[i,j,idx,:2]=a[idx]-a[0];quality[i,j,idx]=.70
    owner,cuts=data['owners'],data['cuts']
    # Interpolate a missing finger only between nearby observations from the same hand.
    for j in range(2):
        for k in range(21):
            seen=np.flatnonzero(quality[:,j,k]>0)
            for a,b in zip(seen,seen[1:]):
                if b-a<=1 or b-a>round(.17*fps) or np.any(owner[a:b+1]!=owner[a]) or owner[a]<0 or cuts[a+1:b+1].any():continue
                ra,rb=observations[[a,b],j,k]
                if np.linalg.norm(ra[:2]-rb[:2])>max(12.,.6*np.linalg.norm(ra[:2])):continue
                for i in range(a+1,b):
                    t=(i-a)/(b-a);observations[i,j,k]=(1-t)*ra+t*rb
                    quality[i,j,k]=.52
    return observations,quality


def assign_contours(model, hand, wrist, contours):
    """Associate distinct silhouette tips jointly, allowing hidden digits to remain unmatched."""
    if not np.isfinite(wrist).all():return {}
    pixels=contours[np.isfinite(contours).all(1)]-wrist
    if not len(pixels):return {}
    ids=np.arange(4,21,4); measured=hand[ids,:2]; current=model[ids,:2]
    radii=np.linalg.norm(measured,axis=1)
    if np.isfinite(radii).sum()<2:return {}
    radius=np.nanmedian(radii)
    scale=radius/max(.001,np.median(np.linalg.norm(current,axis=1)))
    distances=np.linalg.norm(pixels,axis=1)
    pixels=pixels[(distances>.34*radius)&(distances<1.9*radius)]
    if not len(pixels):return {}
    cost=np.full((5,len(pixels)),2.)
    for k in range(5):
        a,b=measured[k],current[k]*scale
        for t,pt in enumerate(pixels):
            native=abs(angle2(b,pt))+.35*abs(np.linalg.norm(b)-np.linalg.norm(pt))/radius
            image=abs(angle2(a,pt))+ .6*abs(np.linalg.norm(a)-np.linalg.norm(pt))/radius if np.isfinite(a).all() else 1.2
            # The thumb may be folded against the palm while all four extended fingers overlap.
            # Keep a visible tip near its current independent ray eligible in that configuration.
            cost[k,t]=min(.80*image+.20*native,.90*native+.10*image) if k==0 else .70*image+.30*min(native,1.7)
    states={0:(0.,[])}
    for k in range(5):
        nxt={}
        for mask,(total,used) in states.items():
            for t in [-1,*range(len(pixels))]:
                if t>=0 and mask&(1<<t):continue
                key=mask if t<0 else mask|(1<<t)
                value=total+(.55 if t<0 else cost[k,t])
                if key not in nxt or value<nxt[key][0]:nxt[key]=value,used+[t]
        states=nxt
    choices=min(states.values(),key=lambda x:x[0])[1]
    return {k:pixels[t] for k,t in enumerate(choices) if t>=0}


def finger_animation(snapshot,data,fps):
    rays,confidence=evidence_tracks(data,fps)
    joints,axes=snapshot['joints'],snapshot['axes']
    rotations=snapshot['rotations'].copy()
    evidence=np.zeros(rotations.shape[:3],bool)
    forward=Vector((0,0,1))
    for i in range(len(rays)):
        for j in range(2):
            m=joints[i,j]-joints[i,j,0];obs=rays[i,j];conf=confidence[i,j]
            anchors=[k for k in (5,9,13,17) if conf[k] and np.linalg.norm(obs[k,:2])>9]
            if len(anchors)<2:continue
            angles=np.array([angle2(m[k,:2],obs[k,:2]) for k in anchors])
            pivot=np.angle(np.mean(np.exp(1j*angles)))
            if np.max(np.abs(np.angle(np.exp(1j*(angles-pivot)))))>.63:pivot=0.
            contour=assign_contours(m,obs,data['photo'][i,j,0],data['contours'][i,j])
            palm_turn=Quaternion(forward,float(np.clip(pivot,-1.05,1.05))*.83)
            palm=np.asarray(palm_turn.to_matrix())
            base=axes[i,j,0]
            rotations[i,j,0]=Quaternion(rotations[i,j,0])@Matrix(base.T@palm@base).to_quaternion()
            evidence[i,j,0]=True
            for digit,idx in enumerate((1,5,9,13,17)):
                ids=np.arange(idx,idx+4)
                weight=conf[ids]
                if weight.min()<=0:continue
                hand=obs[ids].copy(); finger=m[ids]
                if digit in contour:
                    offset=contour[digit]-hand[-1,:2]
                    hand[:,:2]+=np.array([.06,.27,.63,1.])[:,None]*offset
                size=np.median(np.linalg.norm(obs[anchors,:2],axis=1))
                if np.linalg.norm(hand[-1,:2])<.22*size:continue
                ratio=np.median([np.linalg.norm(m[k,:2])/max(1,np.linalg.norm(obs[k,:2])) for k in anchors])
                parent=palm.copy(); position=parent@finger[0]
                nets=[]; original=np.diff(finger,axis=0)
                for joint,(source,stock) in enumerate(zip(np.diff(hand,axis=0),np.diff(finger,axis=0))):
                    slot=1+digit*3+joint
                    length=np.linalg.norm(stock)
                    current=parent@stock
                    if length<1e-6 or np.linalg.norm(source[:2])<max(1.9,size*.04):continue
                    # Correct the accumulated endpoint as well as the direction of this phalanx.
                    endpoint=ratio*hand[joint+1,:2]-position[:2]
                    direction=unit(.72*unit(source[:2])+.28*unit(endpoint))
                    slope=current[2]/length
                    if np.isfinite(source[2]):
                        measured=source[2]/max(1.,np.linalg.norm(source))
                        slope=.28*slope+.72*measured
                    else:
                        projected=min(.99,ratio*np.linalg.norm(source[:2])/length)
                        if abs(slope)>.28:slope=.80*slope+.20*np.sign(slope)*np.sqrt(1-projected**2)
                    slope=np.clip(slope,-.97,.97)
                    target=np.r_[np.sqrt(1-slope*slope)*direction,slope]
                    limit=(1.32,1.18,.97)[joint]
                    turn=np.asarray(limited_turn(unit(current),target,limit,min(weight[joint:joint+2])))
                    net=turn@parent
                    basis=axes[i,j,slot]
                    local=Matrix(basis.T@parent.T@net@basis).to_quaternion()
                    rotations[i,j,slot]=Quaternion(rotations[i,j,slot])@local
                    position+=net@stock
                    nets.append(net);parent=net;evidence[i,j,slot]=True
                if digit in contour and len(nets)==3:
                    # Refine the endpoint against a real contour. The skin marker is the end of this chain.
                    start=palm@finger[0]
                    target_ray=unit(contour[digit])
                    for _ in range(3):
                        positions=np.vstack([start,start+np.cumsum([net@v for net,v in zip(nets,original)],axis=0)])
                        target=target_ray*np.linalg.norm(positions[-1,:2])
                        for joint in range(3):
                            lever=positions[-1,:2]-positions[joint,:2]
                            goal=target-positions[joint,:2]
                            if min(np.linalg.norm(lever),np.linalg.norm(goal))<.003:continue
                            turn=float(np.clip(angle2(lever,goal),-.17,.17))*(.62,.45,.31)[joint]
                            rot=np.asarray(Quaternion(forward,turn).to_matrix())
                            for k in range(joint,3):nets[k]=rot@nets[k]
                            positions[joint+1:]=(positions[joint+1:]-positions[joint])@rot.T+positions[joint]
                    parent=palm
                    for joint,net in enumerate(nets):
                        slot=1+digit*3+joint; basis=axes[i,j,slot]
                        rotations[i,j,slot]=Quaternion(snapshot['rotations'][i,j,slot])@Matrix(basis.T@parent.T@net@basis).to_quaternion()
                        parent=net
    # Prevent one unsupported local key (including fallback-to-rest) from rebounding.
    # Keep fast changes supported by source directions. Test neighbors before writing.
    for j in range(2):
        for k in range(rotations.shape[2]):
            point=0 if k==0 else 1+4*((k-1)//3)+(k-1)%3
            first=0 if k==0 else point
            last=9 if k==0 else point+1
            for _ in range(2):
                current=rotations[:,j,k].copy()
                for i in range(1,len(current)-1):
                    if data['cuts'][i:i+2].any() or len(set(data['owners'][i-1:i+2]))>1:continue
                    qa,qb,qc=[Quaternion(v) for v in current[i-1:i+2]]
                    if qb.dot(qa)<0:qb.negate()
                    if qc.dot(qa)<0:qc.negate()
                    mid=qa.slerp(qc,.5)
                    excursion=2*math.acos(min(1.,abs(mid.dot(qb))))
                    span=2*math.acos(min(1.,abs(qa.dot(qc))))
                    if excursion<.19 or span>1.2*excursion:continue
                    reference=rays[i-1:i+2,j,last,:2]-rays[i-1:i+2,j,first,:2]
                    if np.isfinite(reference).all():
                        turns=[abs(angle2(reference[1],v)) for v in reference[[0,2]]]
                        if max(turns)>.32:continue
                    elif not (evidence[i-1,j,k] and evidence[i+1,j,k]):continue
                    rotations[i,j,k]=mid.slerp(qb,min(.30,.07/excursion))
    # Smooth the actual joint orientations across changes of observation source.
    # Preserve deliberate fast transitions when two neighboring source rays rotate in the same direction.
    shots=np.cumsum(data['cuts'])
    for j in range(2):
        for k in range(rotations.shape[2]):
            point=9 if not k else 4+4*((k-1)//3)
            source=rays[:,j,point,:2]
            raw=rotations[:,j,k].copy()
            for i in range(1,len(raw)-1):
                lo=max(0,i-round(fps*.13));hi=min(len(raw),i+round(fps*.13)+1)
                around=np.arange(lo,hi)
                around=around[(data['owners'][around]==data['owners'][i]) & (shots[around]==shots[i])]
                if not len(around):continue
                valid=source[i-1:i+2]
                fast=False
                if np.isfinite(valid).all() and min(np.linalg.norm(valid,axis=1))>7:
                    u,v=angle2(valid[0],valid[1]),angle2(valid[1],valid[2])
                    fast=u*v>0 and abs(u+v)>.38
                width=(.030 if fast else .054 if evidence[i,j,k] else .082)*fps
                weights=np.exp(-.5*((around-i)/max(.65,width))**2)
                q=raw[around].copy();q[(q@raw[i])<0]*=-1
                rotations[i,j,k]=unit(np.average(q,axis=0,weights=weights))
    # Recover visible tip positions that a temporal fit can round off. Permit small
    # post-fit bends only where the contour recurs or agrees with the image landmarks.
    assigned=[]
    for i in range(len(rays)):
        assigned.append([assign_contours(joints[i,j]-joints[i,j,0],rays[i,j],data['photo'][i,j,0],data['contours'][i,j]) for j in range(2)])
    original=snapshot['rotations']
    for i in range(1,len(rays)-1):
        for j in range(2):
            def relative(slot):
                b=axes[i,j,slot]
                d=Quaternion(original[i,j,slot]).inverted()@Quaternion(rotations[i,j,slot])
                return b@np.asarray(d.to_matrix())@b.T
            wrist=relative(0)
            for digit,target in assigned[i][j].items():
                idx=1+digit*4;slot=1+digit*3
                neighbors=[assigned[f][j].get(digit) for f in (i-1,i+1) if not data['cuts'][max(f,i)] and data['owners'][f]==data['owners'][i]]
                matches=[v for v in neighbors if v is not None and abs(angle2(v,target))<.24]
                photo=data['photo'][i,j,idx+3]-data['photo'][i,j,0]
                m=joints[i,j]-joints[i,j,0]
                if not matches and not (np.isfinite(photo).all() and abs(angle2(photo,target))<.14) and abs(angle2(m[idx+3,:2],target))>.22:continue
                parent=wrist; nets=[]
                for k in range(3):
                    parent=parent@relative(slot+k);nets.append(parent)
                stock=np.diff(m[idx:idx+4],axis=0)
                pos=np.vstack([wrist@m[idx],wrist@m[idx]+np.cumsum([v@w for v,w in zip(nets,stock)],axis=0)])
                desired=unit(target)*np.linalg.norm(pos[-1,:2])
                delta=abs(angle2(pos[-1,:2],target))
                if delta<.025 or delta>.93:continue
                for k in range(3):
                    u=pos[-1,:2]-pos[k,:2];v=desired-pos[k,:2]
                    correction=float(np.clip(angle2(u,v),-.27,.27))*(.73,.55,.35)[k]
                    q=np.asarray(Quaternion(forward,correction).to_matrix())
                    for part in range(k,3):nets[part]=q@nets[part]
                    pos[k+1:]=(pos[k+1:]-pos[k])@q.T+pos[k]
                parent=wrist
                for k,net in enumerate(nets):
                    basis=axes[i,j,slot+k]
                    rotations[i,j,slot+k]=Quaternion(original[i,j,slot+k])@Matrix(basis.T@parent.T@net@basis).to_quaternion()
                    parent=net
    remove_unsupported_rebounds(rotations,snapshot,data)
    return rotations,evidence


def remove_unsupported_rebounds(rotations,snapshot,data):
    """Correct a rendered tip's out-and-back turn only on a visually steady source ray."""
    m=snapshot['joints'];axes=snapshot['axes'];rest=snapshot['rotations']
    photo=data['photo'];source=photo[:,:,4::4]-photo[:,:,:1]
    def net(frame,side,slot):
        q=Quaternion(rest[frame,side,slot]).inverted() @ Quaternion(rotations[frame,side,slot])
        b=axes[frame,side,slot]
        return b@np.asarray(q.to_matrix())@b.T
    def chain(i,j,d):
        idx=1+4*d;slot=1+3*d
        parent=net(i,j,0); pos=[parent@(m[i,j,idx]-m[i,j,0])]; mats=[]
        for k in range(3):
            parent=parent@net(i,j,slot+k);mats.append(parent)
            pos.append(pos[-1]+parent@(m[i,j,idx+k+1]-m[i,j,idx+k]))
        return np.asarray(pos),mats
    for j in range(2):
        for d in range(5):
            tips=np.array([chain(i,j,d)[0][-1,:2] for i in range(len(m))])
            for i in range(1,len(m)-1):
                if data['cuts'][i:i+2].any() or not (data['owners'][i]>=0 and data['owners'][i-1]==data['owners'][i]==data['owners'][i+1]):continue
                visible=source[i-1:i+2,j,d]
                if not np.isfinite(visible).all() or np.min(np.linalg.norm(visible,axis=1))<6:continue
                if max(abs(angle2(visible[1],v)) for v in visible[[0,2]])>.22:continue
                a,b,c=tips[i-1:i+2]
                step=min(abs(angle2(a,b)),abs(angle2(b,c)))
                if step<.27 or abs(angle2(a,c))>.68*step:continue
                target=unit(unit(a)+unit(c))*np.linalg.norm(b)
                pos,mats=chain(i,j,d)
                for k in range(3):
                    along=pos[-1,:2]-pos[k,:2];goal=target-pos[k,:2]
                    change=np.clip(angle2(along,goal),-.52,.52)*(.82,.58,.4)[k]
                    turn=np.asarray(Quaternion((0,0,1),float(change)).to_matrix())
                    for q in range(k,3):mats[q]=turn@mats[q]
                    pos[k+1:]=(pos[k+1:]-pos[k])@turn.T+pos[k]
                parent=net(i,j,0)
                for k,turn in enumerate(mats):
                    slot=1+3*d+k;b=axes[i,j,slot]
                    rotations[i,j,slot]=Quaternion(rest[i,j,slot])@Matrix(b.T@parent.T@turn@b).to_quaternion()
                    parent=turn


def write_animation(scene,rig,rotations):
    curves={}
    for layer in rig.animation_data.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for fc in bag.fcurves:curves[fc.data_path,fc.array_index]=fc
    for j,side in enumerate(SIDES):
        bones=[rig.pose.bones['手首.'+side]]+[b for c in hand_bones(rig,side) for b in c]
        for k,bone in enumerate(bones):
            values=rotations[:,j,k].copy()
            for i in range(1,len(values)):
                if np.dot(values[i-1],values[i])<0:values[i]*=-1
            for axis in range(4):
                curve=curves[bone.path_from_id('rotation_quaternion'),axis]
                for key in curve.keyframe_points:
                    i=round(key.co.x)-scene.frame_start
                    if 0<=i<len(values):
                        key.co.y=values[i,axis]
                curve.update()
    scene.frame_set(scene.frame_start)
