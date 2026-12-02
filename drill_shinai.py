"""Wrist-gated visible shaft axes for upright/reflected solo-drill images."""
import cv2,numpy as np
from detect_shinai import sample


def estimate(frame,grip,span,lines=None,background=None):
    small=cv2.resize(frame,None,fx=.5,fy=.5);g=np.array(grip)*.5;h=span*.5
    if lines is None:
        raw=cv2.createLineSegmentDetector(0).detect(cv2.cvtColor(small,cv2.COLOR_BGR2GRAY))[0]
        lines=[] if raw is None else raw.reshape(-1,4)
    hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV);candidates=[]
    moving=None if background is None else np.max(cv2.absdiff(small,background),axis=2)>25
    for line in lines:
        a,b=line[:2].astype(float),line[2:].astype(float)
        if np.linalg.norm(a-g)>np.linalg.norm(b-g):a,b=b,a
        u=b-a;length=np.linalg.norm(u)
        if length<.14*h:continue
        u/=length;v=np.array([-u[1],u[0]])
        dist=abs(np.dot(g-a,v));near=np.dot(a-g,u);far=np.dot(b-g,u)
        if dist>.075*h or near<-.14*h or near>.32*h or far<.25*h:continue
        xy=a+np.linspace(.05,.95,60)[:,None,None]*(b-a)+np.arange(-2,3)[None,:,None]*v
        pixels=sample(hsv,xy)
        tan=float(((pixels[:,:,0]>8)&(pixels[:,:,0]<43)&(pixels[:,:,1]>35)&(pixels[:,:,2]>50)).mean())
        if tan<.30:continue
        if moving is not None:
            changed=sample(moving.astype(np.uint8),xy)
            if float(changed.mean())<.25:continue
        quality=length+80*tan-2*dist-.4*max(near,0)
        candidates.append((quality,a,b,u,tan,dist))
    if not candidates:return {'method':'unresolved','segment_xy':None}
    quality,a,b,u,tan,dist=max(candidates,key=lambda q:q[0])
    # Axis anchored near the hands; endpoints remain visible support, not a tip estimate.
    return {'method':'edge_supported','segment_xy':[(a*2).tolist(),(b*2).tolist()],
        'angle_radians':float(np.arctan2(u[1],u[0])),'color_fraction':tan,'grip_line_distance_px':float(2*dist),
        'quality_score':float(quality),'endpoint_meaning':'Detected image-supported shaft segment, not physical tip/handle.'}
