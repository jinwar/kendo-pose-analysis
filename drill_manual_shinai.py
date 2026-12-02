"""Apply auditable visual shaft annotations and export sequential-frame overlays."""
import json
import cv2
import numpy as np
from drill_inference import ROOT,OUT,INPUT,upright


def apply_manual(samples,name,source_sha256,data):
    if data['source_sha256'][name]!=source_sha256:
        raise ValueError(name+' manual marks belong to a different source')
    lookup={(r['strike'],r['phase_index']):r for r in samples}
    for mark in data['marks']:
        if mark['name']!=name:continue
        row=lookup[(mark['strike'],mark['phase_index'])]
        if row['source_frame']!=mark['source_frame']:
            raise ValueError(name+' manual source frame mismatch; review marks again')
        a,b=np.asarray(mark['segment_xy'],dtype=float)
        length=np.linalg.norm(b-a)
        if not np.isfinite([a,b]).all() or length<1:raise ValueError('Invalid manual segment')
        u=(b-a)/length
        grip=np.asarray(row['source_pose_xy'])[[9,10]].mean(0)
        anchor=a+u*np.dot(grip-a,u)
        row['automatic_shinai']=row['shinai']
        row['shinai']={**mark,'angle_radians':float(np.arctan2(u[1],u[0])),
            'anchor_normalized':((anchor-np.asarray(row['anchor_xy']))/row['standing_span_px']*1000).tolist()}
    return samples


def export_review(data):
    folder=OUT/'manual_review';folder.mkdir(exist_ok=True)
    for name in data['source_sha256']:
        marks=[r for r in data['marks'] if r['name']==name]
        wanted={m['source_frame']:m for m in marks};images={}
        cap=cv2.VideoCapture(str(INPUT/(name+'.mp4')));i=0
        while True:
            ok,frame=cap.read()
            if not ok:break
            if i in wanted:
                m=wanted[i];im=upright(frame);a,b=np.asarray(m['segment_xy']).astype(int)
                cv2.line(im,tuple(a),tuple(b),(0,0,255),4,cv2.LINE_AA)
                cv2.circle(im,tuple(a),6,(0,255,0),-1)
                im=cv2.resize(im,(270,480))[:320]
                cv2.rectangle(im,(0,0),(270,25),(255,255,255),-1)
                cv2.putText(im,f"{name} s{m['strike']} p{m['phase_index']} f{i}",(3,17),0,.45,(0,0,0),1)
                images[(m['strike'],m['phase_index'])]=im
            i+=1
        cap.release()
        for offset in range(0,len(marks),12):
            batch=marks[offset:offset+12]
            tiles=[images[(m['strike'],m['phase_index'])] for m in batch]
            cv2.imwrite(str(folder/f'{name}_marked_{offset//12}.jpg'),np.vstack([np.hstack(tiles[j:j+3]) for j in range(0,len(tiles),3)]))
    (folder/'annotations.json').write_text(json.dumps(data,indent=2))
    cards=''.join(f'<h2>{p.stem}</h2><a href="{p.name}"><img src="{p.name}" style="max-width:100%"></a>' for p in sorted(folder.glob('*_marked_*.jpg')))
    (folder/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Manual shinai review</title><body style="font:16px system-ui;max-width:1000px;margin:30px auto"><h1>Manually marked shaft directions</h1><p>Red: visible shaft segment. Green: endpoint nearer the hands. Sequentially decoded source frames; approximate visual annotations, not verified physical tips.</p>'+cards)

if __name__=='__main__':
    export_review(json.loads((ROOT/'drill_manual_shinai.json').read_text()))
