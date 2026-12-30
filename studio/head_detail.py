# SPDX-License-Identifier: GPL-3.0-only
"""Original short hair, brows and eyes for the Studio HM08 preview.

All accents use the same depth buffer as the body. Coordinates are authored
in millimetres on the neutral bind mesh, then carried by the head joint.
"""
from functools import lru_cache
import numpy as np


def _grid(points, wrap=False):
    h,w = points.shape[:2]
    ids = np.arange(w*h).reshape(h,w)
    a = ids[:-1] if wrap else ids[:-1,:-1]
    b = np.roll(ids[:-1],-1,1) if wrap else ids[:-1,1:]
    faces = np.stack((a,b,b+w,a,b+w,a+w),axis=-1).reshape(-1,3)
    return points.reshape(-1,3), faces


def _cap():
    # Sculpt a side part, shorter sides, a tapered nape and swept ridges.
    a = np.linspace(-np.pi,np.pi,152,endpoint=False)[None,:]
    u = np.linspace(0.,1.,38)[:,None]
    line = np.interp(abs(a), [0,.32,.55,.74,.93,1.10,1.17,1.32,1.72,1.97,2.22,2.6,np.pi],
                     [1670,1671,1672,1663,1642,1612,1619,1641,1642,1627,1573,1559,1556])
    front = np.maximum(0.,np.cos(a))**3
    line += front*(5*np.sin(3*a)+2*np.sin(11*a))
    angle = np.arcsin((line-1640)/116.)
    angle = angle + (np.pi*.5-angle)*u
    height = np.sin(angle)
    r = np.maximum(0.,np.cos(angle))**.89
    part = .38-.65*u
    ridge = a+.69*np.sin(u*2.4)+.11*np.sin(a*2+u*3.)
    wave = (.84*np.sin(26*ridge)+.52*np.sin(41*ridge)+.32*np.sin(59*ridge))
    volume = (front*(6.-5.*np.sin(a*2)) + 1.8*wave - 5.*np.exp(-((a-part)/.048)**2)*front)
    grow = np.clip(u*17,0.,1.)
    lift = volume*grow*r
    x = (81+lift)*r*np.sin(a) - 6*u**2
    y = 1640+height*116+lift*.68+5*u
    z = 50+(112+lift)*r*np.cos(a)-7*u
    # Round the edge back into the underlying head.
    skin = np.stack((x,y,z),axis=-1)
    edge = skin[:1]*[.84,1.,.85]+[0.,1.,7.]
    return _grid(np.concatenate((edge,skin)),True)


def _lock(control, width, height):
    # Smooth swept tapered tufts across the forehead.
    t = np.linspace(0.,1.,30)[:,None]
    v = np.linspace(0.,2*np.pi,12,endpoint=False)[None,:]
    p = np.array(control,float)
    c = ((1-t)**3*p[0]+3*t*(1-t)**2*p[1]+3*t**2*(1-t)*p[2]+t**3*p[3])
    tangent = np.gradient(c,axis=0)
    normal = (c-[0,1640,50])/[81**2,116**2,112**2]
    normal /= np.linalg.norm(normal,axis=1,keepdims=True)
    across = np.cross(normal,tangent)
    across /= np.maximum(1.e-7,np.linalg.norm(across,axis=1,keepdims=True))
    weight = (np.sin(np.pi*t)**.55)*(1.25-.7*t)
    ring = (across[:,None,:]*(width*weight*np.cos(v))[:,:,None]+
            normal[:,None,:]*(height*weight*np.sin(v))[:,:,None])
    return _grid(c[:,None,:]+ring,True)


def _disc(side,x,y,z,r):
    t = np.linspace(.001,1.,5)[:,None]
    a = np.linspace(0.,np.pi*2,28,endpoint=False)[None,:]
    dx,dy = t*r*np.cos(a), t*r*np.sin(a)
    depth = z-(dx*dx+dy*dy)/30.-side*dx*.08
    return _grid(np.stack((x*side+dx,y+dy,depth),axis=-1),True)


def _brow(side):
    u = np.linspace(0.,1.,30)[:,None]
    a = np.linspace(0.,2*np.pi,10,endpoint=False)[None,:]
    radius = np.minimum(1.,u*10)**.45*(1.-u)**.48
    x = side*(13+40*u)+np.zeros_like(a)
    y = 1641.+5*np.sin(2.9*u)-2*u+3.1*radius*np.cos(a)
    z = np.interp(u,[0.,.20,.45,.64,.80,1.],[149.9,149.9,148.3,145.4,141.1,132.6])
    z = z+2.4*radius*np.sin(a)
    return _grid(np.stack((x,y,z),axis=-1),True)


def _crease(side=0):
    # A tapered lip seam and upper lid follow the same facial parameters
    # as the surface. Their thickness vanishes at the corners.
    u = np.linspace(-1.,1.,35)[:,None]
    a = np.linspace(0.,2*np.pi,8,endpoint=False)[None,:]
    w = np.sqrt(np.maximum(0.,1.-u*u))
    if side:
        x = (30.7+14.2*u)*side
        y = 1625.7 + 5.75*(1.-u*u) + .65*u
        z = np.interp(u,[-1,-.66,-.3,0.,.28,.6,.84,1.],
                      [138.3,140.3,141.8,141.8,141.1,138.6,136.1,132.])
        w = w*.68
    else:
        x = 24.*u
        y = 1558.75-.7*np.cos(2*np.pi*u)-1.9*u*u
        z = np.interp(abs(u),[0.,.22,.38,.53,.73,1.],[156.4,155.8,154.8,152.9,150.1,146.])
    return _grid(np.stack((x+0.*a,y+w*np.cos(a),z+w*np.sin(a)),axis=-1),True)


def _batch(parts, color):
    vertices,faces = [],[]
    offset = 0
    for v,f in parts:
        vertices.append(v)
        faces.append(f+offset)
        offset += len(v)
    return (np.ascontiguousarray(np.vstack(vertices)*.001,np.float32),
            np.ascontiguousarray(np.vstack(faces),np.int32),np.array(color,np.float32))


@lru_cache(maxsize=1)
def portrait():
    sides = (-1,1)
    hair = [_cap()]
    for curve,w,h in [
        ([(36,1711,118),(8,1740,158),(-53,1703,169),(-72,1653,100)],19,10),
        ([(34,1704,123),(-3,1727,171),(-33,1653,164),(-68,1643,106)],15,8),
        ([(32,1698,127),(9,1713,163),(-10,1668,172),(-56,1652,126)],9,5),
        ([(38,1711,126),(63,1711,131),(76,1680,101),(78,1625,80)],11,6),
        ([(26,1715,122),(22,1747,150),(-63,1737,138),(-78,1659,86)],19,10),
        ([(35,1703,132),(58,1696,145),(73,1656,110),(74,1647,86)],7,4),
    ]:
        hair.append(_lock(curve,w,h))
    return (
        _batch(hair, [66,78,93]),
        _batch([_brow(s) for s in sides],[100,106,114]),
        _batch([_disc(s,30.5,1626.8,140.25,5.7) for s in sides],[61,85,96]),
        _batch([_disc(s,30.5,1626.8,140.52,3.25) for s in sides],[27,37,48]),
        _batch([_disc(s,30.5-1.4*s,1628.7,140.73,1.05) for s in sides],[234,244,249]),
        _batch([_crease(s) for s in sides],[91,95,107]),
        _batch([_crease()],[131,111,117]),
    )


def channels(motion, n):
    face = motion.get('face') or {}
    values = np.asarray(face.get('values', ()),np.float32)
    result = np.zeros((n,6),np.float32)
    if values.ndim == 2 and len(values) == n:
        for k, name in enumerate(('blink','open','smile','round','brow_up','brow_down')):
            labels = face.get('channels',())
            if name in labels and labels.index(name)<values.shape[1]:
                result[:,k] = np.clip(np.nan_to_num(values[:,labels.index(name)]),0.,1.)
    return result


def expression(data,index):
    if 'portrait_channels' not in data:
        return np.zeros(6)
    return data['portrait_channels'][index]


def pose_face(data,index,view,matrix):
    """Move the lids, lip corners and lower jaw in skull space before shading."""
    blink,opened,smile,purse,up,down = expression(data,index)
    if max(blink,opened,smile,purse,up,down)<.001:
        return
    rest = data['rest_vertices']
    ids = np.flatnonzero((rest[:,1]>1.50) & (rest[:,1]<1.66) & (rest[:,2]>.095))
    xyz = rest[ids]*1000.
    x,y,z = xyz.T
    a = abs(x)
    move = np.zeros_like(xyz)
    eye = np.clip((18.-abs(a-30.5))/6.,0.,1.)*np.clip((14.-abs(y-1626.))/7.,0.,1.)
    lid = eye*np.clip((z-129.)/6.,0.,1.)
    move[:,1] = (1624.-y)*blink*lid
    move[:,2] = blink*lid*1.9
    # The two separate eye shells are the final 2 x 72 vertices of HM08.
    shell = ids>=len(rest)-144
    move[shell,1] = 0.
    move[shell,2] = -blink*2.
    mouth = np.clip((41.-a)/16.,0.,1.)*np.clip((z-115.)/22.,0.,1.)
    corner = np.exp(-((a-20.)/13.)**2-((y-1558.)/13.)**2)
    jaw = mouth*np.clip((1559.-y)/3.,0.,1.)*np.clip((y-1504.)/22.,0.,1.)
    move[:,1] += 4.5*smile*corner - 9.*opened*jaw
    move[:,0] += np.sign(x)*corner*(3.*smile-3.5*purse)
    move[:,2] += 2.*purse*mouth*np.exp(-((y-1558.)/10.)**2)
    view[ids] += (move*.001)@data['rotations'][index,15].T@matrix


def draw(render, data, index, view_matrix, offset, focal, rgba, depth):
    height,width = rgba.shape
    rest = data['rest_joints'][15]
    rotation = data['rotations'][index,15]
    basis = rotation.T @ view_matrix
    center = data['joints'][index,15] @ view_matrix + offset
    if not np.isfinite(center).all() or not np.isfinite(basis).all():
        return
    blink,opened,smile,purse,up,down = expression(data,index)
    for layer,(vertices, faces, color) in enumerate(portrait()):
        if layer==1:
            vertices = vertices+[0.,.0038*up-.0025*down,0.]
        elif layer==5:
            vertices = vertices.copy()
            x = (abs(vertices[:,0])-.0307)/.0142
            vertices[:,1] += blink*(.0017*x*x-.0019-.0057*(1.-x*x))
            vertices[:,2] += blink*.0023
        elif layer==6:
            vertices = vertices.copy()
            x = vertices[:,0]/.024
            corner = np.exp(-((abs(x)-.83)/.54)**2)
            vertices[:,1] += .0045*smile*corner-.004*opened*(1.-x*x)
            vertices[:,0] += np.sign(x)*corner*(.003*smile-.0035*purse)
            vertices[:,2] += .002*purse
        elif blink>0. and 2<=layer<=4:
            if blink>.85:
                continue
            vertices = vertices-[0.,0.,.0025*blink]
        xyz = np.ascontiguousarray((vertices-rest)@basis+center,np.float32)
        render(xyz.ctypes.data,len(xyz),faces.ctypes.data,len(faces),width,height,
               focal,rgba.ctypes.data,depth.ctypes.data,color.ctypes.data)
