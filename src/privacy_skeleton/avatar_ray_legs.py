# SPDX-License-Identifier: GPL-3.0-only
"""Current image rays and fixed asset bones; causal depth-branch selection.

Depth remains inferred. History selects between current feasible solutions; it
never supplies an absent image joint or freezes the previous endpoint.
"""
import numpy as np


def unit(v):
    v=np.asarray(v,float);return v/max(1e-12,np.linalg.norm(v))


def image_ray(uv,focal=600.,center=(320.,240.)):
    return unit([(uv[0]-center[0])/focal,(center[1]-uv[1])/focal,-1.])


def ray_sphere(parent,length,uv,focal=600.):
    parent=np.asarray(parent,float);ray=image_ray(uv,focal);along=float(ray@parent)
    discriminant=along*along-float(parent@parent)+length*length
    if discriminant>=0:
        roots=[along-np.sqrt(discriminant),along+np.sqrt(discriminant)]
        return [ray*t for t in roots if t>.01],False
    # The ray may miss the asset's sphere because proportions or input differ.
    # Stay on the fixed bone sphere; record the resulting projection residual.
    closest=ray*max(.01,along)
    return [parent+length*unit(closest-parent)],True


def project(p,focal=600.):
    return np.array([320+focal*p[0]/-p[2],240-focal*p[1]/-p[2]])


def angle(a,b):return float(np.arccos(np.clip(unit(a)@unit(b),-1,1)))


class CurrentRayLegs:
    def __init__(self,fps):self.max_gap=1.5/fps;self.state={}

    def clear(self,side=None):
        if side is None:self.state.clear()
        else:self.state.pop(side,None)

    def step(self,side,hip,uv,lengths,reference,hmr_directions,seconds,identity,eligible,focal=600.,torso_px=60.,hmr_reprojection_error=0.,baseline_points=None):
        if not all(eligible):self.clear(side);return None,{'status':'unknown_current_chain'}
        uv=np.asarray(uv,float)
        prior=self.state.get(side)
        if prior is not None and not(prior[2]==identity and 0<seconds-prior[1]<=self.max_gap):prior=None
        h=[unit(v) for v in hmr_directions];candidates=[]
        image_directions=[unit(uv[0]-project(hip,focal)),unit(uv[1]-uv[0])]
        image_change=0. if prior is None else sum(angle(v,t)**2 for v,t in zip(image_directions,prior[3]))/2
        if baseline_points is not None:
            bk,ba=map(np.asarray,baseline_points);dirs=[unit(bk-hip),unit(ba-bk)];relative=dirs
            continuity=0. if prior is None else sum(angle(v,t)**2 for v,t in zip(relative,prior[0]))/2
            cost=max(0.,continuity-1.5*image_change)
            candidates.append((cost,bk,ba,relative,0.,False,0.,'current_model'))
        knees,kmiss=ray_sphere(hip,lengths[0],uv[0],focal)
        for knee in knees:
            ankles,amiss=ray_sphere(knee,lengths[1],uv[1],focal)
            for ankle in ankles:
                # Endpoint depth is compared in the fixed camera frame. A
                # noisy pelvis estimate must not rotate its own error away.
                # Surface axial twist remains separately pelvis-referenced.
                dirs=[unit(knee-hip),unit(ankle-knee)];relative=dirs
                error=sum(float(np.linalg.norm(project(p,focal)-target)**2) for p,target in zip([knee,ankle],uv))/max(20.,torso_px)**2
                model=sum(angle(v,t)**2 for v,t in zip(dirs,h))/2
                continuity=0. if prior is None else sum(angle(v,t)**2 for v,t in zip(relative,prior[0]))/2
                # Reprojection disagreement lowers only the depth model's vote.
                # Actual current image rays remain compulsory in every candidate.
                model_weight=.35/(1+(hmr_reprojection_error/max(20.,torso_px))**2)
                if baseline_points is not None:
                    baseline_dirs=[unit(baseline_points[0]-hip),unit(baseline_points[1]-baseline_points[0])]
                    model=sum(angle(v,t)**2 for v,t in zip(dirs,baseline_dirs))/2
                cost=12*error+model_weight*model+max(0.,continuity-1.5*image_change)+(.20 if baseline_points is not None else 0.)
                candidates.append((cost,knee,ankle,relative,error,kmiss or amiss,model_weight,'current_ray'))
        if not candidates:self.clear(side);return None,{'status':'no_positive_current_ray_solution'}
        cost,knee,ankle,relative,error,miss,weight,source=min(candidates,key=lambda x:x[0])
        self.state[side]=(relative,seconds,identity,image_directions)
        return (knee,ankle),{'status':'current_ray_branch','selected_source':source,'candidates':len(candidates),'cost':cost,'projection_squared_torso':error,'ray_missed_asset_sphere':miss,'history_used':prior is not None,'model_weight':weight,'image_direction_change_radians_squared':image_change,'depth_semantics':'current image + fixed asset bones + model/causal branch prior, not measured depth'}
