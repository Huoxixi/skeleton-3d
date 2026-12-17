# SPDX-License-Identifier: GPL-3.0-only
"""Source-space finger observations, background framing and sole motion for native dance."""
import cv2
import numpy as np

from .native_dance_hands import pixel_hands
from .native_finger_contour import fingertip_contour
from .live_hand_direct import DirectHandLandmarks


def background_features(gray, mask, detector):
    keys, features = detector.detectAndCompute(gray, mask)
    return np.asarray([key.pt for key in keys], np.float32), features


def match_background(reference, current, width, height):
    old, a = reference
    new, b = current
    if a is None or b is None or min(len(a),len(b)) < 9:
        return None
    pairs=cv2.BFMatcher().knnMatch(a,b,k=2)
    matches=[m for m,n in pairs if m.distance < .73*n.distance]
    if len(matches)<9:
        return None
    x=np.array([old[m.queryIdx] for m in matches])
    y=np.array([new[m.trainIdx] for m in matches])
    # Reserve spatially distributed matches for checking the actual background transform.
    trial=np.arange(len(x))%4!=0
    mat,mask=cv2.estimateAffinePartial2D(x[trial],y[trial],method=cv2.RANSAC,ransacReprojThreshold=1.8)
    if mat is None or mask.sum()<6:
        return None
    support=x[trial][mask.ravel().astype(bool)]
    err=np.linalg.norm(x[~trial]@mat[:,:2].T+mat[:,2]-y[~trial],axis=1)
    if np.ptp(support,axis=0)[0]<.25*width or np.median(err)>2.8:
        return None
    return np.vstack([mat,[0.,0.,1.]]),float(np.median(err)),int(mask.sum())


def two_crop_hand(image, pixels, wrist, other, elbow, model):
    valid=np.isfinite(pixels).all(1)
    bases=np.asarray([5,9,13,17]); bases=bases[valid[bases]]
    if not np.isfinite(wrist).all():
        return None
    if len(bases)>=2 and valid[0]:
        axis=np.mean(pixels[bases],axis=0)-pixels[0]
        anchor=pixels[0]
        extent=np.ptp(pixels[valid],axis=0).max()
    elif np.isfinite(elbow).all():
        axis=(wrist-elbow)*.27
        anchor=wrist
        extent=np.linalg.norm(axis)*1.6
    else:
        return None
    palm=np.linalg.norm(axis)
    if palm<9 or (np.isfinite(other).all() and np.linalg.norm(anchor-other)<1.05*palm):
        return None
    axis=axis/palm
    span=max(2.95*palm,1.55*extent,43.)
    # Independently recenter and rotate two crops. Agreement is required for each joint.
    results=[]
    for turn,scale,travel in ((-.14,.96,.78),(.16,1.13,.88)):
        center=anchor+travel*palm*axis
        angle=np.arctan2(axis[1],axis[0])+np.pi/2+turn
        mat=cv2.getRotationMatrix2D(tuple(center),np.degrees(angle),224/(span*scale))
        mat[:,2]+=np.array([112,112])-center
        inv=cv2.invertAffineTransform(mat)
        corners=np.array([[0,0],[223,0],[0,223],[223,223]]) @ inv[:,:2].T+inv[:,2]
        if (corners.min(0)<0).any() or (corners.max(0)>=image.shape[1::-1]).any():
            return None
        (landmarks,presence,_,world),_=model.run_crop(image,{'source_to_model':mat})
        if float(presence.flat[0])<.62:
            return None
        xy=landmarks.reshape(21,3)[:,:2]@inv[:,:2].T+inv[:,2]
        if np.linalg.norm(xy[0]-anchor)>.68*palm:
            return None
        world=world.reshape(21,3)
        mcp=[5,9,13,17]
        span2=np.linalg.norm(xy[mcp]-xy[0],axis=1)
        world_span=np.linalg.norm(world[mcp,:2]-world[0,:2],axis=1)
        ratio=np.median(span2/np.maximum(.001,world_span))
        results.append(np.column_stack((xy,(world[:,2]-world[0,2])*ratio)))
    a,b=results
    agree=np.linalg.norm(a[:,:2]-b[:,:2],axis=1)<max(3.,.16*palm)
    if agree[[0,5,9,13,17]].sum()<4 or not agree[0]:
        return None
    xy=(a+b)*.5
    xy[~agree]=np.nan
    xy[np.abs(a[:,2]-b[:,2])>.37*palm,2]=np.nan
    return xy


def extract(source, rows, info, destination, cancelled=lambda:False, *, frames=None):
    cap=cv2.VideoCapture(str(source)) if frames is None else None
    w,h=(int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)) if cap is not None else info['size']
    if min(w,h)<=0:
        if cap is not None: cap.release()
        raise ValueError('Cannot decode the source video for native dance export')
    fit=np.array([640,480])
    fitted=np.maximum(1,np.rint(np.array([w,h])*min(640/w,480/h)).astype(int))
    crop=np.asarray(info.get('crop', [*((fit-fitted)//2),*fitted]))
    info=dict(info,crop=crop)
    points,owners=pixel_hands(rows,info,(w,h))
    digits=np.full((*points.shape[:-1],3),np.nan)
    contours=np.full((len(rows),2,8,2),np.nan)
    feet=np.full((len(rows),2,2),np.nan)
    shoe_axes=np.full_like(feet,np.nan)
    framing=np.full((len(rows),4),np.nan)
    validation=np.full((len(rows),2),np.nan)
    cuts=np.zeros(len(rows),bool)
    detector=cv2.SIFT_create(nfeatures=1500,contrastThreshold=.013)
    try:
        model=DirectHandLandmarks(threads=2,model_path=info.get('hand_model','hand_landmarker.task'))
    except (ImportError, OSError, ValueError):
        # The optional local landmark package may be absent. Existing qualified
        # landmarks and the source silhouette still support the export.
        if info.get('hand_model'):
            if cap is not None: cap.release()
            raise
        model=None
    reference=key=None
    key_transform=np.eye(3); last_sample=None
    try:
        for i,(subject,_) in enumerate(rows):
            if cancelled(): return False
            ok,img=cap.read() if cap is not None else (True,next(frames))
            if not ok:raise ValueError(f'Missing source frame {i}')
            if subject:
                body=(np.asarray(subject['kpts_xy'])*fit-crop[:2])*[w,h]/crop[2:]
                body[~np.asarray(subject['joint_eligibility'],bool)]=np.nan
                for j,side in enumerate(('left','right')):
                    edges=fingertip_contour(img,points[i,j])
                    if len(edges):contours[i,j,:len(edges)]=edges
                    hand=two_crop_hand(img,points[i,j],body[9+j],body[10-j],body[7+j],model) if model is not None else None
                    if hand is not None:digits[i,j]=hand
                    shoe=(subject.get('feet') or {}).get(side) or {}
                    if len(shoe.get('joint_eligibility',()))==4:
                        v=(np.asarray(shoe['kpts_xy'])*fit-crop[:2])*[w,h]/crop[2:]
                        keep=np.asarray(shoe['joint_eligibility'][1:],bool)
                        if keep.sum()>=2:feet[i,j]=np.mean(v[1:][keep],axis=0)
                        if keep.all():shoe_axes[i,j]=v[1:3].mean(axis=0)-v[3]
            sw=420;sh=round(h*sw/w)
            gray=cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(sw,sh),interpolation=cv2.INTER_AREA)
            sample=cv2.resize(gray,(24,24))
            cut=last_sample is not None and cv2.absdiff(sample,last_sample).mean()>35
            last_sample=sample
            if cut:cuts[i]=True;reference=key=None
            if i%3 and i!=len(rows)-1 and not cut: continue
            mask=np.full((sh,sw),255,np.uint8)
            if subject and np.isfinite(body).all(1).any():
                coords=body[np.isfinite(body).all(1)]*sw/w
                lo=np.floor(coords.min(0)-[34,49]).astype(int)
                hi=np.ceil(coords.max(0)+[34,33]).astype(int)
                cv2.rectangle(mask,tuple(lo),tuple(hi),0,-1)
            else:mask[int(.12*sh):int(.93*sh),int(.20*sw):int(.80*sw)]=0
            cur=background_features(gray,mask,detector)
            if reference is None:
                if cur[1] is None:continue
                reference=key=cur;key_transform=np.eye(3)
                mat=np.eye(3);quality=(0.,len(cur[0]))
            else:
                match=match_background(reference,cur,sw,sh)
                if match is None:
                    match=match_background(key,cur,sw,sh)
                    if match is None:continue
                    mat=match[0]@key_transform
                else:mat=match[0]
                quality=match[1:]
            key,key_transform=cur,mat
            scale=np.linalg.norm(mat[:2,0])
            center=np.array([sw,sh])*.5
            delta=(mat[:2,:2]@center+mat[:2,2]-center)/[sw,sh]
            framing[i]=[*delta,np.log(scale),np.arctan2(mat[1,0],mat[0,0])]
            validation[i]=quality
    finally:
        if cap is not None: cap.release()
        if model is not None:model.close()
    edges=np.r_[0,np.flatnonzero(cuts),len(rows)]
    for a,b in zip(edges,edges[1:]):
        idx=np.arange(a,b); good=idx[np.isfinite(framing[idx,0])]
        if len(good):
            for k in range(4):framing[idx,k]=np.interp(idx,good,framing[good,k])
        else:framing[idx]=0
    np.savez_compressed(destination,photo=points,digits=digits,contours=contours,feet=feet,shoe_axes=shoe_axes,camera=framing,validation=validation,
                        owners=np.array([-1 if o is None else o for o in owners]),cuts=cuts,size=[w,h])
    return True
