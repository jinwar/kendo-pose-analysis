"""Propose solo-cut boundaries from wrists, then export source-frame review sheets."""
import json
from pathlib import Path
import cv2,numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from drill_inference import ROOT,OUT,NAMES,INPUT,upright


def propose(name):
    folder=OUT/name
    if not (folder/'complete.json').exists():raise ValueError(name+' inference is incomplete')
    rows=[json.loads(x) for x in (folder/'poses.jsonl').read_text().splitlines()]
    if any(r['person'] is None for r in rows):raise ValueError(name+' contains missing poses')
    p=np.array([r['person']['keypoints_xy'] for r in rows]);sc=np.array([r['person']['keypoint_scores'] for r in rows])
    t=np.array([r['time_seconds'] for r in rows]);initial=t<t[0]+2
    height=float(np.median(p[initial][:,[15,16],1].mean(1)-p[initial,0,1]))
    rel=gaussian_filter1d(p[:,[9,10],1].mean(1)-p[:,[5,6],1].mean(1),3)
    peaks,properties=find_peaks(-rel,prominence=.15*height,distance=90)
    events=[]
    for j,peak in enumerate(peaks):
        lo=0 if j==0 else int((peaks[j-1]+peak)/2)
        hi=min(len(rel)-1,int(peak+150)) if j==len(peaks)-1 else int((peak+peaks[j+1])/2)
        pre=float(np.quantile(rel[lo:peak],.9));post=float(np.quantile(rel[peak:hi],.9))
        start_level=pre-.1*(pre-rel[peak]);end_level=post-.1*(post-rel[peak])
        before=np.flatnonzero(rel[lo:peak]>=start_level);after=np.flatnonzero(rel[peak:hi]>=end_level)
        if not len(before) or not len(after):continue
        start=lo+int(before[-1]);end=peak+int(after[0])
        hip=p[:,[11,12],0].mean(1);dx=float((np.median(hip[max(end-3,0):end+4])-np.median(hip[max(start-3,0):start+4]))/height)
        direction='forward' if dx>0 else 'backward'
        events.append({'strike':len(events)+1,'direction':direction,'start_frame':start,'peak_frame':int(peak),'end_frame':int(end),
                       'start_seconds':float(t[start]),'end_seconds':float(t[end]),'duration_seconds':float(t[end]-t[start]),'hip_displacement_standing_spans':dx})
    result={'name':name,'standing_span_px':height,'standing_span_definition':'Median initial 2-second nose-to-mean-ankle vertical span, in upright/reflected image pixels.',
            'boundary_method':'Proposal: Gaussian sigma=3-frame wrist-minus-shoulder height; overhead peaks with prominence >=0.15 standing span and separation>=90 frames. Start/end at 10% departure/90% recovery relative to adjacent local rest levels. Visually review before use. No physical contact in these solo drills.',
            'events':events}
    (folder/'events_proposed.json').write_text(json.dumps(result,indent=2))
    wanted={f for e in events for f in [e['start_frame'],e['peak_frame'],e['end_frame']]};images={}
    cap=cv2.VideoCapture(str(INPUT/(name+'.mp4')));i=0
    while True:
        ok,im=cap.read()
        if not ok:break
        if i in wanted:
            im=upright(im);im=cv2.resize(im,(270,480));cv2.putText(im,f'{i} / {t[i]:.2f}s',(8,25),0,.6,(0,0,255),2);images[i]=im
        i+=1
    cap.release()
    for k in range(0,len(events),5):
        tiles=[]
        for e in events[k:k+5]:
            row=np.hstack([images[e[x]] for x in ['start_frame','peak_frame','end_frame']]);cv2.putText(row,f"{e['strike']} {e['direction']}",(5,465),0,.8,(0,0,255),2);tiles.append(row)
        cv2.imwrite(str(folder/f'events_review_{k//5}.jpg'),np.vstack(tiles))
    print(name,'span',height,'events',[(e['strike'],e['direction'],e['start_frame'],e['end_frame'],round(e['duration_seconds'],2)) for e in events],flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('names',nargs='*',default=NAMES);args=parser.parse_args()
    for n in args.names:propose(n)
