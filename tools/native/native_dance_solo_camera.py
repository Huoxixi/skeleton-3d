# SPDX-License-Identifier: GPL-3.0-only
import numpy as np


def soft_travel(values, fps, scale, dead_speed, max_speed, gain):
    """Keep persistent camera travel and give each move a smooth departure and stop."""
    n = len(values)
    if n < 4:
        return np.zeros(n)
    half = max(1, round(.2*fps))
    window = np.lib.stride_tricks.sliding_window_view(np.pad(values, half, mode='edge'), 2*half+1)
    robust = np.median(window, axis=1)
    def blur(v, seconds):
        sigma = max(.5, seconds*fps)
        radius = int(np.ceil(3*sigma))
        kernel = np.exp(-.5*(np.arange(-radius, radius+1)/sigma)**2)
        return np.convolve(np.pad(v, radius, mode='edge'), kernel/kernel.sum(), mode='valid')
    trend = blur(robust, .72)
    velocity = np.gradient(trend)*fps/scale
    # Below the dead band the tripod stays parked. Smooth the transitions
    # after removing minor reversals; there is no actor-driven per-frame crop.
    speed = np.clip(gain*np.maximum(0., abs(velocity)-dead_speed), 0., max_speed)
    velocity = blur(np.sign(velocity)*speed,.21)
    ramp = min(max(1,round(.7*fps)),n//2)
    ease = np.linspace(0.,1.,ramp)
    ease = ease*ease*(3.-2.*ease)
    velocity[:ramp] *= ease
    velocity[-ramp:] *= ease[::-1]
    return np.r_[0.,np.cumsum(.5*(velocity[1:]+velocity[:-1])*scale/fps)]


def viewing_path(bounds, camera_x, log_zoom, fps, aspect=9/16):
    typical = np.median(bounds[:,3]-bounds[:,1])
    nominal = typical*aspect/.69
    pan = soft_travel(camera_x, fps, nominal, .009, .16, .97)
    zoom = soft_travel(log_zoom, fps, 1., .0025, .014, .66)
    # Recover the amplitude of sustained travel lost to the velocity dead band.
    pan = directed_motion(1.22*pan, fps, .075*nominal, .17*nominal)
    zoom = directed_motion(zoom, fps, .013, .015)
    zoom -= np.median(zoom)
    zoom = np.clip(zoom,-.045,.045)
    # Pick a single base framing for the entire take to absorb wide gestures.
    def feasible_span(base):
        width=base*np.exp(-zoom)
        height=width/aspect
        low=np.array([np.max(bounds[:,2]-pan-.465*width),np.max(bounds[:,3]-.408*height)])
        high=np.array([np.min(bounds[:,0]-pan+.465*width),np.min(bounds[:,1]+.437*height)])
        return low,high
    lower=nominal
    upper=max(nominal,(np.ptp(bounds[:,[0,2]])+np.ptp(pan))*2.,np.ptp(bounds[:,[1,3]])*2.*aspect)
    for _ in range(45):
        mid=(lower+upper)*.5
        low, high=feasible_span(mid)
        if np.all(low<=high):upper=mid
        else:lower=mid
    low,high=feasible_span(upper)
    center=(low+high)*.5
    return center[0]+pan, np.full(len(pan),center[1]), upper*np.exp(-zoom)
def directed_motion(curve, fps, prominence, speed_limit):
    """Join sustained turns with eased camera moves; pause on each plateau."""
    if len(curve)<2:return np.zeros_like(curve)
    anchors=[0]
    extreme=0
    direction=0
    for i,value in enumerate(curve):
        if direction==0:
            if abs(value-curve[0])<prominence:continue
            direction=1 if value>curve[0] else -1
            extreme=i
        elif direction*(value-curve[extreme])>=0:
            extreme=i
        elif direction*(curve[extreme]-value)>=prominence:
            anchors.append(extreme)
            direction=-direction
            extreme=i
    if direction and abs(curve[extreme]-curve[anchors[-1]])>=prominence:
        anchors.append(extreme)
    result=np.full(len(curve),curve[0],dtype=float)
    for a,b in zip(anchors,anchors[1:]):
        distance=curve[b]-curve[a]
        progress=(curve[a:b+1]-curve[a])/distance
        # The last departure below 10% discards an earlier feint. The first
        # sustained arrival near 90% starts the hold before minor after-movement.
        start=a+np.flatnonzero(progress<=.10)[-1]
        end=start+np.flatnonzero(progress[start-a:]>=.90)[0]
        pad=.40*fps
        middle=(start+end)*.5
        span=min(b-a,max(end-start+2*pad,1.875*abs(distance)/speed_limit*fps))
        start=np.clip(middle-span*.5,a,b-span)
        u=np.clip((np.arange(a,len(curve))-start)/max(span,1.),0.,1.)
        result[a:]=curve[a]+distance*u**3*(10+u*(-15+6*u))
    return result
