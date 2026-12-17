# SPDX-License-Identifier: GPL-3.0-only
"""Visible convex finger boundaries in a source hand crop, in original pixels."""
import cv2
import numpy as np


def fingertip_contour(image,hand):
    keep=np.isfinite(hand).all(axis=1)
    if not keep[0] or keep.sum()<7:return []
    wrist=hand[0]
    anchors=[k for k in (5,9,13,17) if keep[k]]
    if len(anchors)<2:return []
    palm=np.mean(hand[anchors],axis=0)
    size=np.median(np.linalg.norm(hand[anchors]-wrist,axis=1))
    if size<9:return []
    lo=np.maximum(np.floor(hand[keep].min(0)-.95*size),0).astype(int)
    hi=np.minimum(np.ceil(hand[keep].max(0)+.95*size),image.shape[1::-1]).astype(int)
    crop=image[lo[1]:hi[1],lo[0]:hi[0]]
    if not crop.size:return []
    chroma=cv2.cvtColor(cv2.GaussianBlur(crop,(3,3),0),cv2.COLOR_BGR2YCrCb).astype(float)
    samples=np.clip(np.rint((wrist+hand[anchors])*.5-lo).astype(int),0,np.array(crop.shape[1::-1])-1)
    digits=np.clip(np.rint(hand[keep]-lo).astype(int),0,np.array(crop.shape[1::-1])-1)
    pixels=chroma[digits[:,1],digits[:,0]]
    colored=pixels[(pixels[:,1]>131)&(pixels[:,1]-pixels[:,2]>6)]
    color=np.median(colored if len(colored)>=3 else chroma[samples[:,1],samples[:,0]],axis=0)
    if color[1]<131:return []
    mask=(chroma[:,:,1]>max(131.,128+(color[1]-128)*.49)) & (chroma[:,:,1]-chroma[:,:,2]>max(5.,(color[1]-color[2])*.40))
    mask&=(np.linalg.norm(chroma[:,:,1:]-color[1:],axis=2)<max(29.,np.linalg.norm(color[1:]-128)*.94))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    mask=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,kernel)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    center=(wrist*.45+palm*.55-lo).astype(float)
    choices=[c for c in contours if .15*size**2<cv2.contourArea(c)<8.5*size**2]
    if not choices:return []
    def agreement(contour):
        distance=np.array([cv2.pointPolygonTest(contour,tuple(pt.astype(float)),True) for pt in digits])
        return np.count_nonzero(distance>=-.19*size)
    candidates=sorted(choices,key=agreement,reverse=True)
    out=[]
    for c in candidates[:3]:
        if agreement(c)<max(3,.14*len(digits)):continue
        pts=c[:,0,:]+lo
        sign=np.sign(cv2.contourArea(c,oriented=True))
        k=max(3,round(.20*size))
        prev=np.roll(pts,k,axis=0)-pts; nxt=np.roll(pts,-k,axis=0)-pts
        score=np.arctan2(-sign*(prev[:,0]*nxt[:,1]-prev[:,1]*nxt[:,0]),(prev*nxt).sum(1))
        # Interior angle must be locally convex, and the boundary bend must face away from the palm.
        inward=prev/np.maximum(1,np.linalg.norm(prev,axis=1))[:,None]+nxt/np.maximum(1,np.linalg.norm(nxt,axis=1))[:,None]
        away=pts-(.68*palm+.32*wrist)
        facing=-(inward*away).sum(1)/np.maximum(.01,np.linalg.norm(inward,axis=1)*np.linalg.norm(away,axis=1))
        radius=np.linalg.norm(pts-wrist,axis=1)
        edge=np.minimum(pts-lo,hi-pts).min(1)
        ok=(score>0)&(score<2.5)&(facing>.53)&(radius>.52*size)&(radius<3.45*size)&(edge>2)
        priority=(np.pi-score)*facing+np.minimum(2.2,radius/size)*.19
        for i in np.argsort(priority)[::-1]:
            if not ok[i] or any(np.linalg.norm(pts[i]-x)<max(4.,.29*size) for x in out):continue
            out.append(pts[i])
            if len(out)>=8:return out
    return out
