# SPDX-License-Identifier: GPL-3.0-only
"""Current-view leg medoids and bounded depth/twist branch disambiguation.

Every coordinate comes from the current image. History can choose a current
depth sign or an unmeasured axial convention; it never supplies absent joints.
"""
import copy
import numpy as np
from .avatar_contact import between_vectors
from .avatar_motion_continuity import rotation_distance


def unit(v):
    v=np.asarray(v,float);return v/max(1e-12,np.linalg.norm(v))


def angle(a,b):return float(np.arccos(np.clip(unit(a)@unit(b),-1,1)))


def current_leg_consensus(person,views,independent=(),protected_native_sides=(),observation_bounds=(0.,0.,1.,1.),correspondence=None):
    out=copy.deepcopy(person);audit={'changes':[],'joint_pair_selection':True,'whole_current_view':True}
    if person is None:return out,audit
    n=np.array(person['kpts_xy'])*[640,480];flags=person['joint_eligibility'];ids=np.array([13,14,15,16]);flipped_ids=np.array([14,13,16,15]);tor=max(20.,np.linalg.norm((n[5]+n[6]-n[11]-n[12])/2));bounds=np.array(observation_bounds).reshape(2,2)*[640,480]
    if not all(flags[z] for z in [5,6,11,12]):return out,audit
    pool=[dict(person,view='native')]+list(views);raw=pool+[dict(p,view='independent_RTMO') for p in independent];candidates=[]
    def align(p):
        xy=np.array(p['kpts_xy'])*[640,480];normal=np.mean(np.linalg.norm(xy[[11,12]]-n[[11,12]],axis=1));swapcost=np.mean(np.linalg.norm(xy[[12,11]]-n[[11,12]],axis=1));swap=swapcost+.02*tor<normal;source=flipped_ids if swap else ids
        return xy,source,swap,min(normal,swapcost)
    def distance(a,b):return min(np.max(np.linalg.norm(a-b,axis=1)),np.max(np.linalg.norm(a-b[[1,0,3,2]],axis=1)))
    for p in pool:
        xy,source,swap,hiperr=align(p);q=xy[source]
        if hiperr>.45*tor or not all(p['joint_eligibility'][j] for j in source) or not ((q>bounds[0]).all() and (q<bounds[1]).all()):continue
        if np.linalg.norm(q[2]-q[3])<.35*tor:continue
        valid=True
        for si,side in enumerate(['left','right']):
            length=np.linalg.norm(np.diff(np.vstack([n[11+si],q[si],q[2+si]]),axis=0),axis=1)
            if min(length)<.18*tor or max(length)>2.3*tor or max(length)/min(length)>3.5:valid=False
            if side in protected_native_sides and flags[13+si] and flags[15+si] and np.max(np.linalg.norm(q[[si,si+2]]-n[[13+si,15+si]],axis=1))>.35*tor:valid=False
        if valid:candidates.append({'p':p,'xy':q,'source':source,'swap':swap})
    choices=[]
    for c in candidates:
        near=[v for v in candidates if distance(c['xy'],v['xy'])<.30*tor];count=len({v['p']['view'] for v in near});joint_support=[set() for _ in ids]
        for p in raw:
            xy,source,swap,hiperr=align(p);q=xy[source]
            if hiperr>.45*tor:continue
            if np.mean(np.linalg.norm(q[[1,0,3,2]]-c['xy'],axis=1))<np.mean(np.linalg.norm(q-c['xy'],axis=1)):q=q[[1,0,3,2]];source=source[[1,0,3,2]]
            for j,k in enumerate(source):
                if p['kpts_score'][k]>=.5 and (q[j]>bounds[0]).all() and (q[j]<bounds[1]).all() and np.linalg.norm(q[j]-c['xy'][j])<.30*tor:joint_support[j].add(p['view'])
        if count<2 or (count<3 and min(len(x) for x in joint_support)<3):continue
        scatter=float(np.mean([distance(c['xy'],v['xy']) for v in near])/tor);choices.append((count,-scatter,c,near))
    if not choices:return out,audit
    votes,_,best,near=max(choices,key=lambda x:(x[0],x[1]));native=n[ids];target=best['xy'];source=best['source'].copy();swap=best['swap']
    # Current view labels are ambiguous near turns; preserve an already close
    # current point set and leave label choice to image correspondence.
    if np.mean(np.linalg.norm(target[[1,0,3,2]]-native,axis=1))<np.mean(np.linalg.norm(target-native,axis=1)):
        target=target[[1,0,3,2]];source=source[[1,0,3,2]];swap=not swap
    for si,side in enumerate(['left','right']):
        js=[13+si,15+si];indices=[si,si+2];displacement=float(np.max(np.linalg.norm(target[indices]-n[js],axis=1))/tor)
        # Rotated views share model bias. Overruling a qualified native leg
        # also requires an independent current-image model agreeing on the
        # whole pair, or reliable forward/backward pixel correspondence.
        if all(flags[j] for j in js):
            if displacement<.35:continue
            independently_supported=False
            for p in independent:
                xy,source_i,_,hiperr=align(p)
                if hiperr<=.45*tor and all(p['kpts_score'][j]>=.5 for j in source_i) and distance(xy[source_i],best['xy'])<.30*tor:independently_supported=True
            pixel_supported=False
            if correspondence and correspondence.get('flow_xy') is not None and all(np.asarray(correspondence['reliable'])[js]):
                current_match=np.asarray(correspondence['flow_xy'])[js]
                native_cost=float(np.max(np.linalg.norm(n[js]-current_match,axis=1))/tor)
                target_cost=float(np.max(np.linalg.norm(target[indices]-current_match,axis=1))/tor)
                pixel_supported=target_cost<=.45 and native_cost-target_cost>=.35
            if not (independently_supported or pixel_supported):continue
        if side in protected_native_sides and all(flags[j] for j in js):continue
        for k,j in zip(indices,js):
            out['kpts_xy'][j]=copy.deepcopy(best['p']['kpts_xy'][source[k]]);out['kpts_score'][j]=best['p']['kpts_score'][source[k]];out['joint_eligibility'][j]=True
        foot=out.get('feet',{}).get(side)
        if foot:
            source_side=('right' if side=='left' else 'left') if swap else side
            if best['p'].get('feet',{}).get(source_side):
                new=copy.deepcopy(best['p']['feet'][source_side]);xy=np.array(new['kpts_xy']);sc=np.array(new['kpts_score']);valid=(sc>=.5)&np.isfinite(xy).all(1)&(xy>observation_bounds[:2]).all(1)&(xy<observation_bounds[2:]).all(1);new['joint_eligibility']=[bool(a and b) for a,b in zip(foot['joint_eligibility'],valid)];out['feet'][side]=new
            out['feet'][side]['kpts_xy'][0]=copy.deepcopy(out['kpts_xy'][15+si]);out['feet'][side]['kpts_score'][0]=out['kpts_score'][15+si];out['feet'][side]['joint_eligibility'][0]=True
        audit['changes'].append({'side':side,'view':best['p']['view'],'support_views':sorted({v['p']['view'] for v in near}),'distance_torso':displacement,'restored_leg_qualification':not all(flags[j] for j in js),'coordinate_source':'one coherent current whole-leg-pair medoid; no average/history coordinate'})
    return out,audit


def reassociate_current_pair(person,flow):
    out=copy.deepcopy(person);audit={'pair_permuted':False}
    if person is None or flow is None:return out,audit
    ids=np.array([13,14,15,16]);swap=np.array([14,13,16,15]);flags=person['joint_eligibility']
    if not all(flags[j] for j in ids):return out,audit
    xy=np.array(person['kpts_xy'])*[640,480];tor=max(20.,np.linalg.norm((xy[5]+xy[6]-xy[11]-xy[12])/2));evidence=[]
    if flow.get('flow_xy') is not None:
        reliable=np.array(flow['reliable'])[ids]
        if sum(reliable)>=2 and ((any(reliable[[0,2]]) and any(reliable[[1,3]])) or all(reliable[[0,2]]) or all(reliable[[1,3]])):evidence.append((np.array(flow['flow_xy']),reliable,.25,.40,'current_image_correspondence'))
    if flow.get('trajectory_xy') is not None:
        reliable=np.array(flow['trajectory_valid'])[ids]
        if sum(reliable)>=2 and (all(reliable[[0,2]]) or all(reliable[[1,3]])):evidence.append((np.array(flow['trajectory_xy']),reliable,.30,.60,'current_point_set_causal_label_prediction'))
    choices=[]
    for pred,reliable,limit,margin,label in evidence:
        native=float(np.mean(np.linalg.norm(xy[ids][reliable]-pred[ids][reliable],axis=1))/tor);other=float(np.mean(np.linalg.norm(xy[swap][reliable]-pred[ids][reliable],axis=1))/tor)
        if other<limit and native-other>margin:choices.append((native-other,native,other,label))
    if choices:
        _,native,other,label=max(choices)
        for key in ['kpts_xy','kpts_score','joint_eligibility']:
            for j,k in zip(ids,swap):out[key][j]=copy.deepcopy(person[key][k])
        if person.get('feet'):out['feet']={**copy.deepcopy(person['feet']),'left':copy.deepcopy(person['feet'].get('right')),'right':copy.deepcopy(person['feet'].get('left'))}
        audit={'pair_permuted':True,'current_correspondence_cost':[native,other],'evidence':label,'coordinate_source':'same current point set, causal evidence chooses labels only'}
    return out,audit


def reject_duplicated_current_leg(person,previous,protected_sides=()):
    out=copy.deepcopy(person);audit=[]
    if person is None or previous is None:return out,audit
    p,previous_flags=previous;xy=np.array(person['kpts_xy'])*[640,480];fl=person['joint_eligibility'];tor=max(20.,np.linalg.norm((xy[5]+xy[6]-xy[11]-xy[12])/2));p=np.array(p);shift=(xy[11]+xy[12]-p[11]-p[12])/2;p=p+shift
    if np.linalg.norm(xy[13]-xy[14])>.20*tor:return out,audit
    for side,i in [('left',0),('right',1)]:
        if side in protected_sides:continue
        knee,ankle=13+i,15+i;otherk,othera=14-i,16-i
        if not (previous_flags[knee] and previous_flags[otherk] and fl[knee] and fl[otherk]):continue
        moving=np.linalg.norm(xy[knee]-p[knee])/tor;still=np.linalg.norm(xy[otherk]-p[otherk])/tor
        ankle_jump=not fl[ankle] or (np.linalg.norm(xy[ankle]-xy[othera])<.20*tor and np.linalg.norm(xy[ankle]-p[ankle])>.70*tor)
        if moving>.70 and still<.20 and ankle_jump:
            out['joint_eligibility'][knee]=False;out['joint_eligibility'][ankle]=False
            audit.append({'side':side,'status':'current_two_labels_reuse_one_stationary_leg','current_knee_jump_torso':float(moving),'other_knee_step_torso':float(still),'unknown_not_held':True})
    return out,audit


class CurrentDepthSigns:
    def __init__(self,fps):self.gap=1.5/fps;self.state={}
    def clear(self,key=None):
        if key is None:self.state.clear()
        else:self.state.pop(key,None)
    def step(self,key,direction,image_vector,seconds,identity):
        d=unit(direction);im=np.asarray(image_vector,float);prior=self.state.get(key);a={'changed':False}
        if prior and prior[3]==identity and 0<seconds-prior[2]<=self.gap:
            old,oldim,_,_=prior;image_change=angle(im,oldim)**2+np.log(max(1,np.linalg.norm(im))/max(1,np.linalg.norm(oldim)))**2;other=d*np.array([1,1,-1]);base=max(0,angle(d,old)**2-1.5*image_change);alternative=angle(other,old)**2+.25
            if d[2]*old[2]<0 and min(abs(d[2]),abs(old[2]))>.25 and base>alternative+.25:
                d=other;a={'changed':True,'current_depth_magnitude_preserved':True,'image_motion':float(image_change),'cost_before':float(base),'cost_after':float(alternative)}
        self.state[key]=(d,im,seconds,identity);return d,a


class SupportedAxisTransport:
    def __init__(self,fps):self.gap=1.5/fps;self.state={}
    def clear(self,key=None):
        if key is None:self.state.clear()
        else:self.state.pop(key,None)
    def step(self,key,target,axis,reference,image_torso,seconds,identity,force_transport=False):
        rotation=np.array(target);prior=self.state.get(key);audit={'reference_jump_suppressed':False}
        if prior and prior[4]==identity and 0<seconds-prior[3]<=self.gap:
            old,oldref,oldim,_,_,active=prior;delta=reference@oldref.T;refstep=rotation_distance(oldref,reference);now=np.asarray(image_torso).reshape(-1,2);was=np.asarray(oldim).reshape(-1,2);change=float(np.sqrt(sum(min(np.linalg.norm(a-b),np.linalg.norm(a+b))**2 for a,b in zip(now,was))))
            supported_step=max(np.deg2rad(30),2*np.arctan(change))
            if refstep>supported_step:
                carried=old;active=True;audit={'reference_jump_suppressed':True,'reference_step_deg':float(np.degrees(refstep)),'image_torso_change':float(change)}
            else:carried=delta@old
            if active or force_transport:rotation=between_vectors(carried@axis,rotation@axis)@carried
        else:active=bool(force_transport)
        self.state[key]=(rotation.copy(),np.array(reference),np.array(image_torso),seconds,identity,active or force_transport);return rotation,audit
