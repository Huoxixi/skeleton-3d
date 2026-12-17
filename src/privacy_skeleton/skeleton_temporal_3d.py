# SPDX-License-Identifier: GPL-3.0-only
"""Offline latent-depth fitting. Original 2D observations are immutable.

This is per-video geometric estimation, not neural training or measured 3D.
Missing joints stay missing; temporal priors never cross a missing observation.
There is no bilateral knee-angle equality term or target squat depth.
"""
from copy import deepcopy
import numpy as np

VERSION = 'skeleton-temporal-3d-v1'
GROUPS = {
    'shoulders': [(5, 6)], 'pelvis': [(11, 12)],
    'torso': [(5, 11), (6, 12)], 'thigh': [(11, 13), (12, 14)],
    'shank': [(13, 15), (14, 16)], 'upperarm': [(5, 7), (6, 8)],
    'forearm': [(7, 9), (8, 10)], 'head_shoulder': [(0, 5), (0, 6)]}
JOINTS = (0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)


def prepare(report):
    samples = report['samples']
    xy = np.zeros((len(samples), 17, 2), dtype=np.float64)
    valid = np.zeros((len(samples), 17), dtype=bool)
    offsets = np.zeros((len(samples), 2), dtype=np.float64)
    original_px = np.zeros_like(xy)
    for t, s in enumerate(samples):
        n = s.get('squat_observation') or {}
        p, f = n.get('kpts_xy', []), n.get('joint_eligibility', [])
        if (s.get('reason') or n.get('reason') or len(p) != 17 or len(f) != 17
                or n.get('track_id') != s.get('track_id')):
            continue
        for j in JOINTS:
            if f[j] is True and len(p[j]) == 2 and all(type(v) in (int, float)
                    and np.isfinite(v) and 0 < v < 1 for v in p[j]):
                xy[t,j] = np.asarray(p[j])*[n['width'], n['height']]
                valid[t,j] = True
        # Body axes need current torso. No borrowed root or guessed body plane.
        if not valid[t, [5, 6, 11, 12]].all():
            valid[t] = False
        if valid[t,11]:
            original_px[t] = xy[t]
            offsets[t] = xy[t,11]
            xy[t] -= offsets[t]
    scale_values = [np.linalg.norm(xy[:,a]-xy[:,b], axis=1)[valid[:,a]&valid[:,b]]
                    for a,b in GROUPS['shank']]
    nonempty = [v for v in scale_values if len(v)]
    if not nonempty:
        raise ValueError('no_current_body_and_leg_geometry')
    scale = float(np.quantile(np.concatenate(nonempty), .95))
    if not np.isfinite(scale) or scale <= 1:
        raise ValueError('degenerate_scale')
    xy /= scale
    lengths = {}
    for name, edges in GROUPS.items():
        values = [np.linalg.norm(xy[:,a]-xy[:,b], axis=1)[valid[:,a]&valid[:,b]] for a,b in edges]
        values = [v for v in values if len(v)]
        lengths[name] = max(.02, float(np.quantile(np.concatenate(values), .95))) if values else None
    times = np.array([s['source_seconds'] for s in samples], dtype=float)
    owners = [s.get('track_id') for s in samples]
    connected = np.array([0 < times[i+1]-times[i] <= .2 and owners[i+1] == owners[i]
                          for i in range(len(samples)-1)], dtype=bool)
    return {'xy': xy, 'valid': valid, 'times': times, 'connected': connected,
            'lengths': lengths, 'scale_px': scale, 'offsets_px': offsets, 'original_px': original_px}


class DepthObjective:
    def __init__(self, data, weights):
        self.data, self.w = data, deepcopy(weights)
        self.xy, self.valid, self.lengths = data['xy'], data['valid'], data['lengths']
        self.dt = np.diff(data['times'])
        self.base_dt = float(np.median(self.dt[data['connected']])) if data['connected'].any() else 1/30
        self.edges = [(a,b,self.lengths[name], .25 if name == 'head_shoulder' else 1.)
                      for name, edges in GROUPS.items() if self.lengths[name] is not None for a,b in edges]

    def evaluate(self, z):
        g = np.zeros_like(z)
        parts = {}
        def record(name, value):
            parts[name] = parts.get(name, 0.)+float(value)
        # Bone residuals remain visible when an observed projection exceeds L.
        count = sum(int((self.valid[:,a]&self.valid[:,b]).sum()) for a,b,_,_ in self.edges)
        count = max(1, count)
        for a,b,length,importance in self.edges:
            m = self.valid[:,a]&self.valid[:,b]
            dxy = self.xy[:,b]-self.xy[:,a]
            dz = z[:,b]-z[:,a]
            size = np.sqrt(np.sum(dxy*dxy,axis=1)+dz*dz+1e-12)
            residual = (size-length)/length
            weight = self.w['bones']*importance/count
            record('bones', weight*np.sum(residual[m]**2))
            derivative = np.where(m, 2*weight*residual*dz/(length*size), 0.)
            g[:,b] += derivative
            g[:,a] -= derivative

        def coefficients(entries):
            a = np.zeros(17)
            for j,v in entries:a[j] += v
            return a
        hip = coefficients([(12,1),(11,-1)])
        shoulder = coefficients([(6,1),(5,-1)])
        hp = self.lengths['pelvis']

        def dot_term(name, a, b, denominator, weight):
            if not weight or denominator is None:return
            m = self.valid[:,np.flatnonzero((a!=0)|(b!=0))].all(axis=1)
            n = max(1,int(m.sum()))
            uxy, vxy = np.einsum('tjd,j->td',self.xy,a), np.einsum('tjd,j->td',self.xy,b)
            uz, vz = z@a, z@b
            residual = (np.sum(uxy*vxy,axis=1)+uz*vz)/denominator
            factor = np.where(m,2*weight*residual/(n*denominator),0.)
            g[:] += factor[:,None]*(vz[:,None]*a+uz[:,None]*b)
            record(name,weight*np.sum(residual[m]**2)/n)

        for a,b,group in [(11,13,'thigh'),(12,14,'thigh'),(13,15,'shank'),(14,16,'shank')]:
            dot_term('leg_plane',coefficients([(b,1),(a,-1)]),hip,
                     self.lengths[group]*hp,self.w['leg_plane'])
        dot_term('midline',coefficients([(5,.5),(6,.5),(11,-.5),(12,-.5)]),hip,
                 self.lengths['torso']*hp,self.w['midline'])
        if self.lengths['head_shoulder'] is not None:
            dot_term('midline',coefficients([(0,1),(5,-.5),(6,-.5)]),hip,
                     self.lengths['head_shoulder']*hp,self.w['midline'])
        # Shoulder/pelvis axes softly parallel; torso translation/tilt stays free.
        m = self.valid[:,[5,6,11,12]].all(axis=1)
        n = max(1,int(m.sum()))
        sxy, hxy = self.xy[:,6]-self.xy[:,5], self.xy[:,12]-self.xy[:,11]
        sz,hz = z@shoulder,z@hip
        cx,cy,cz = sxy[:,1]*hz-sz*hxy[:,1], sz*hxy[:,0]-sxy[:,0]*hz, sxy[:,0]*hxy[:,1]-sxy[:,1]*hxy[:,0]
        denominator = (self.lengths['shoulders']*hp)**2
        weight = self.w['torso_axes']
        record('torso_axes',weight*np.sum((cx*cx+cy*cy+cz*cz)[m])/(n*denominator))
        ds = np.where(m,2*weight*(-hxy[:,1]*cx+hxy[:,0]*cy)/(n*denominator),0.)
        dh = np.where(m,2*weight*(sxy[:,1]*cx-sxy[:,0]*cy)/(n*denominator),0.)
        g += ds[:,None]*shoulder+dh[:,None]*hip
        # Knee hinge direction relative to anatomical body axes; no target angle.
        for h,k,a in [(11,13,15),(12,14,16)]:
            u,v = coefficients([(h,1),(k,-1)]),coefficients([(a,1),(k,-1)])
            uxy,vxy = self.xy[:,h]-self.xy[:,k],self.xy[:,a]-self.xy[:,k]
            cu = vxy[:,0]*hxy[:,1]-vxy[:,1]*hxy[:,0]
            cv = uxy[:,1]*hxy[:,0]-uxy[:,0]*hxy[:,1]
            ch = uxy[:,0]*vxy[:,1]-uxy[:,1]*vxy[:,0]
            denominator = self.lengths['thigh']*self.lengths['shank']*hp
            residual = ((z@u)*cu+(z@v)*cv+hz*ch)/denominator
            m = self.valid[:,list(set([h,k,a,11,12]))].all(axis=1)
            n = max(1,int(m.sum()))
            active = np.maximum(0.,residual)
            weight = self.w['knee_direction']
            record('knee_direction',weight*np.sum(active[m]**2)/n)
            factor = np.where(m,2*weight*active/(n*denominator),0.)
            g += factor[:,None]*(cu[:,None]*u+cv[:,None]*v+ch[:,None]*hip)

        mask = self.valid[1:]&self.valid[:-1]&self.data['connected'][:,None]
        ratio = self.base_dt/np.maximum(self.dt,1e-8)
        residual = (z[1:]-z[:-1])*ratio[:,None]
        n = max(1,int(mask.sum()))
        weight = self.w['velocity']
        factor = np.where(mask,2*weight*residual*ratio[:,None]/n,0.)
        g[1:] += factor;g[:-1] -= factor
        record('velocity',weight*np.sum(residual[mask]**2)/n)
        if len(z)>2:
            mask = (self.valid[2:]&self.valid[1:-1]&self.valid[:-2]
                    &self.data['connected'][1:,None]&self.data['connected'][:-1,None])
            d0,d1 = np.maximum(self.dt[:-1],1e-8),np.maximum(self.dt[1:],1e-8)
            c0,c2 = 2*self.base_dt**2/(d0*(d0+d1)),2*self.base_dt**2/(d1*(d0+d1))
            c1 = -c0-c2
            residual = c0[:,None]*z[:-2]+c1[:,None]*z[1:-1]+c2[:,None]*z[2:]
            n = max(1,int(mask.sum()));weight = self.w['acceleration']
            factor = np.where(mask,2*weight*residual/n,0.)
            g[:-2] += factor*c0[:,None];g[1:-1] += factor*c1[:,None];g[2:] += factor*c2[:,None]
            record('acceleration',weight*np.sum(residual[mask]**2)/n)
        n = max(1,int(self.valid.sum()));weight = self.w['depth']
        record('depth',weight*np.sum(z[self.valid]**2)/n)
        g += np.where(self.valid,2*weight*z/n,0.)
        g[~self.valid] = 0.;g[:,11] = 0.
        return sum(parts.values()),g,parts


def initialize(data, seed):
    rng = np.random.default_rng(seed)
    xy,valid,lengths = data['xy'],data['valid'],data['lengths']
    z = np.zeros(valid.shape)
    tree = [(11,12,'pelvis'),(11,5,'torso'),(12,6,'torso'),
            (11,13,'thigh'),(13,15,'shank'),(12,14,'thigh'),(14,16,'shank'),
            (5,7,'upperarm'),(7,9,'forearm'),(6,8,'upperarm'),(8,10,'forearm'),(5,0,'head_shoulder')]
    for a,b,name in tree:
        if lengths[name] is None:continue
        projected = np.sum((xy[:,b]-xy[:,a])**2,axis=1)
        z[:,b] = z[:,a]+rng.choice([-1,1])*np.sqrt(np.maximum(0.,lengths[name]**2-projected))
    z[~valid] = 0.
    return z


def fit(data, config, setting='main'):
    weights = deepcopy(config['weights'])
    structural = ('leg_plane','torso_axes','midline','knee_direction')
    if setting=='no_temporal':weights['velocity']=weights['acceleration']=0.
    if setting=='no_body_structure':
        for k in structural:weights[k]=0.
    if setting in ('half_body_prior','double_body_prior'):
        for k in structural:weights[k]*=.5 if setting=='half_body_prior' else 2.
    objective = DepthObjective(data,weights)
    runs = []
    for seed in config['seeds']:
        z = initialize(data,seed);m=np.zeros_like(z);v=np.zeros_like(z)
        best=(float('inf'),None,None);trace=[]
        for step in range(1,config['iterations']+1):
            value,gradient,parts = objective.evaluate(z)
            if value<best[0]:best=(value,z.copy(),parts)
            if step==1 or step%50==0:trace.append({'iteration':step,'objective':value})
            m=.9*m+.1*gradient;v=.999*v+.001*gradient*gradient
            z -= config['learning_rate']*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
            z[~data['valid']]=0.;z[:,11]=0.
        value,_,parts=objective.evaluate(z)
        if value<best[0]:best=(value,z.copy(),parts)
        runs.append({'seed':seed,'objective':best[0],'z':best[1],'parts':best[2],'trace':trace})
    selected=min(runs,key=lambda r:r['objective'])
    return {'version':VERSION,'setting':setting,'weights':weights,'runs':runs,
            'selected':selected,'selection':'minimum frozen geometric objective; no bilateral angle comparison',
            'actual_3d_certified':False,'bilateral_angle_equality_weight':0.}


def estimated_knees(data,z):
    points = np.concatenate([data['xy'],z[:,:,None]],axis=2)
    values = np.full((len(z),2),np.nan)
    for side,(h,k,a) in enumerate([(11,13,15),(12,14,16)]):
        u,v = points[:,h]-points[:,k],points[:,a]-points[:,k]
        size=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
        valid=data['valid'][:,[h,k,a]].all(axis=1)&(size>1e-10)
        cosine=np.sum(u*v,axis=1)/np.maximum(size,1e-10)
        values[valid,side]=180-np.degrees(np.arccos(np.clip(cosine[valid],-1,1)))
    return values
