# SPDX-License-Identifier: GPL-3.0-only
"""Phase/stance extension to frozen v1. Still estimates, never observed z."""
from copy import deepcopy
import numpy as np
from .skeleton_temporal_3d import prepare as prepare_base, DepthObjective, initialize, estimated_knees

VERSION='skeleton-temporal-3d-phase-v2'


def prepare(report):
    data=prepare_base(report)
    times,valid=data['times'],data['valid']
    height=(data['xy'][:,15,1]+data['xy'][:,16,1]-data['xy'][:,11,1]-data['xy'][:,12,1])/2
    standing=np.zeros(len(times),dtype=bool)
    pairs=[];groups=[]
    for window in report['squat_assessment']['low_windows']:
        action=np.flatnonzero((times>=window['start'])&(times<=window['end'])&valid[:,[11,12,15,16]].all(axis=1))
        if not len(action):continue
        peak=float(height[action].max());low=float(height[action].min())
        preparation=np.flatnonzero((times>=window['observation_block_start'])&(times<window['start'])
            &valid[:,[11,12,15,16]].all(axis=1)&(height>=peak-.05*(peak-low)))
        if len(preparation)>=3 and times[preparation[-1]]-times[preparation[0]]>=.2:
            standing[preparation]=True
        # Direction comes from the recorded episode, not angle equality/depth target.
        for i,j in zip(action,action[1:]):
            if j!=i+1 or not data['connected'][i]:continue
            direction=1. if times[j]<=window['anchor_seconds'] else -1.
            pairs.append((i,j,direction))
        current=[]
        for i in action:
            if current and (i!=current[-1]+1 or not data['connected'][current[-1]]):
                if len(current)>=3:groups.append(np.array(current,dtype=int))
                current=[]
            current.append(i)
        if len(current)>=3:groups.append(np.array(current,dtype=int))
    data.update(standing=standing,phase_pairs=pairs,stance_groups=groups)
    return data


class PhaseObjective(DepthObjective):
    def evaluate(self,z):
        value,g,parts=super().evaluate(z)
        for h,k,a in [(11,13,15),(12,14,16)]:
            uxy,vxy=self.xy[:,h]-self.xy[:,k],self.xy[:,a]-self.xy[:,k]
            uz,vz=z[:,h]-z[:,k],z[:,a]-z[:,k]
            un=np.sqrt(np.sum(uxy*uxy,axis=1)+uz*uz+1e-12)
            vn=np.sqrt(np.sum(vxy*vxy,axis=1)+vz*vz+1e-12)
            c=(np.sum(uxy*vxy,axis=1)+uz*vz)/(un*vn)
            du=vz/(un*vn)-c*uz/(un*un)
            dv=uz/(un*vn)-c*vz/(vn*vn)
            current=self.valid[:,[h,k,a]].all(axis=1)
            mask=current&self.data['standing'];n=max(1,int(mask.sum()))
            w=self.w.get('standing_extension',0.)
            score=w*np.sum((1+c)[mask])/n
            parts['standing_extension']=parts.get('standing_extension',0.)+float(score)
            f=np.where(mask,w/n,0.)
            g[:,h]+=f*du;g[:,a]+=f*dv;g[:,k]-=f*(du+dv)
            phi=np.pi-np.arccos(np.clip(c,-1+1e-9,1-1e-9))
            factor=1/np.sqrt(np.maximum(1e-9,1-c*c))
            coefficients=np.zeros(len(z))
            pairs=[(i,j,d) for i,j,d in self.data['phase_pairs'] if current[i] and current[j]]
            n=max(1,len(pairs));w=self.w.get('phase_order',0.)
            score=0.
            for i,j,d in pairs:
                r=max(0.,-d*(phi[j]-phi[i]));score+=w*r*r/n
                coefficients[j]+=-2*w*r*d/n;coefficients[i]+=2*w*r*d/n
            parts['phase_order']=parts.get('phase_order',0.)+float(score)
            coefficients*=factor
            g[:,h]+=coefficients*du;g[:,a]+=coefficients*dv;g[:,k]-=coefficients*(du+dv)
        score=0.;w=self.w.get('stance_depth',0.)
        groups=self.data['stance_groups'];n=max(1,sum(len(x) for x in groups))
        for ids in groups:
            difference=z[ids,15]-z[ids,16]
            residual=difference-difference.mean()
            score+=w*np.sum(residual*residual)/n
            g[ids,15]+=2*w*residual/n;g[ids,16]-=2*w*residual/n
        parts['stance_depth']=float(score)
        g[~self.valid]=0.;g[:,11]=0.
        return sum(parts.values()),g,parts


def fit(data,config,setting='main'):
    weights=deepcopy(config['weights'])
    structural=('leg_plane','torso_axes','midline','knee_direction')
    if setting=='no_temporal':
        for k in ('velocity','acceleration','standing_extension','phase_order','stance_depth'):weights[k]=0.
    if setting=='no_body_structure':
        for k in structural:weights[k]=0.
    if setting in ('half_body_prior','double_body_prior'):
        for k in structural:weights[k]*=.5 if setting=='half_body_prior' else 2.
    objective=PhaseObjective(data,weights);runs=[]
    for seed in config['seeds']:
        z=initialize(data,seed);m=np.zeros_like(z);v=np.zeros_like(z)
        best=(float('inf'),None,None);trace=[]
        for step in range(1,config['iterations']+1):
            loss,gradient,parts=objective.evaluate(z)
            if loss<best[0]:best=(loss,z.copy(),parts)
            if step==1 or step%50==0:trace.append({'iteration':step,'objective':loss})
            m=.9*m+.1*gradient;v=.999*v+.001*gradient*gradient
            z-=config['learning_rate']*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
            z[~data['valid']]=0.;z[:,11]=0.
        loss,_,parts=objective.evaluate(z)
        if loss<best[0]:best=(loss,z.copy(),parts)
        runs.append({'seed':seed,'objective':best[0],'z':best[1],'parts':best[2],'trace':trace})
    return {'version':VERSION,'setting':setting,'weights':weights,'runs':runs,
            'selected':min(runs,key=lambda r:r['objective']),
            'selection':'minimum frozen geometry and phase objective, no bilateral angle comparison',
            'actual_3d_certified':False,'bilateral_angle_equality_weight':0.}
