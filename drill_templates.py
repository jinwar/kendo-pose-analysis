"""Average phase-aligned forward/backward solo cuts and compare each person to Sensei."""
import argparse,json,zipfile
from pathlib import Path
import cv2,numpy as np
from drill_inference import ROOT,OUT,NAMES,INPUT,upright
from drill_shinai import estimate
from drill_manual_shinai import apply_manual
from average_strikes import weighted_position,draw_body
from plot_strikes import plt,save
PHASES=np.linspace(0,1,16)
BLUE='#1479b8';ORANGE='#dd5729'


def phase_times(event,times):
    s,p,e=[times[event[k]] for k in ['start_frame','peak_frame','end_frame']]
    return np.interp(PHASES,[0,.5,1],[s,p,e])


def extract(name,annotation):
    folder=OUT/name;raw=[json.loads(x) for x in (folder/'poses.jsonl').read_text().splitlines()]
    times=np.array([r['time_seconds'] for r in raw]);points=np.array([r['person']['keypoints_xy'] for r in raw]);scores=np.array([r['person']['keypoint_scores'] for r in raw])
    span=annotation['standing_span_px'];samples=[];wanted={}
    for e in annotation['events']:
        ts=phase_times(e,times);anchor=points[e['end_frame'],[11,12]].mean(0)
        for i,t in enumerate(ts):
            hi=int(np.searchsorted(times,t));hi=min(hi,len(times)-1);lo=max(0,hi-1)
            weight=0 if hi==lo else (t-times[lo])/(times[hi]-times[lo]);xy=points[lo]*(1-weight)+points[hi]*weight
            conf=np.minimum(scores[lo],scores[hi]);nearest=lo if t-times[lo]<times[hi]-t else hi
            row={'name':name,'strike':e['strike'],'direction':e['direction'],'phase':float(PHASES[i]),'phase_index':i,
                 'playback_time_seconds':float(t),'source_frame':nearest,'pose_bracket_frames':[lo,hi],
                 'keypoints_normalized':((xy-anchor)/span*1000).tolist(),'keypoint_scores':conf.tolist(),
                 'anchor_xy':anchor.tolist(),'standing_span_px':span,'source_pose_xy':points[nearest].tolist()}
            samples.append(row);wanted.setdefault(nearest,[]).append(row)
    cache=folder/'phase_samples.json'
    # Temporal median of one full movement rejects stationary door/wall edges.
    background_frames=[]
    background_cap=cv2.VideoCapture(str(INPUT/(name+'.mp4')))
    background_wanted={r['source_frame'] for r in samples if r['strike']==1}
    for frame_id in range(max(background_wanted)+1):
        ok,im=background_cap.read()
        if not ok:raise ValueError('Background frame decode failed')
        if frame_id in background_wanted:background_frames.append(cv2.resize(upright(im),None,fx=.5,fy=.5))
    background_cap.release()
    background=np.median(background_frames,axis=0).astype(np.uint8)
    # Regenerate only a small set of phase images, preserving full framewise pose inference.
    cap=cv2.VideoCapture(str(INPUT/(name+'.mp4')));idx=0;thumbs={}
    review=folder/'phase_review';review.mkdir(exist_ok=True)
    while True:
        ok,frame=cap.read()
        if not ok:break
        if idx in wanted:
            frame=upright(frame)
            for row in wanted[idx]:
                grip=np.array(row['source_pose_xy'])[[9,10]].mean(0);q=estimate(frame,grip,span,background=background)
                row['shinai']=q
                if q.get('segment_xy'):
                    a,b=np.array(q['segment_xy']);u=(b-a)/np.linalg.norm(b-a)
                    near=a+u*np.dot(grip-a,u)
                    q['anchor_normalized']=((near-np.array(row['anchor_xy']))/span*1000).tolist()
                canvas=frame.copy()
                if q.get('segment_xy'):
                    a,b=np.array(q['segment_xy']).astype(int);cv2.line(canvas,tuple(a),tuple(b),(0,0,255),5,cv2.LINE_AA)
                canvas=cv2.resize(canvas,(270,480));cv2.rectangle(canvas,(0,0),(270,44),(20,20,20),-1)
                cv2.putText(canvas,f"{name} {row['strike']} {row['direction']}",(5,17),0,.42,(255,255,255),1)
                cv2.putText(canvas,f"{row['phase']:.0%} f{idx} {q['method']}",(5,35),0,.4,(255,255,255),1)
                thumbs.setdefault(row['strike'],[]).append((row['phase_index'],canvas))
        idx+=1
    cap.release()
    for strike,items in thumbs.items():
        images=[im for _,im in sorted(items)]
        cv2.imwrite(str(review/f'strike_{strike:02d}.jpg'),np.vstack([np.hstack(images[i:i+4]) for i in range(0,16,4)]))
    cache.write_text(json.dumps(samples,indent=2,allow_nan=False))
    print(name,'phase samples',len(samples),'shinai resolved',sum(r['shinai'].get('segment_xy') is not None for r in samples),flush=True)
    return samples


def average(samples,name,direction):
    frames=[]
    for i in range(16):
        rows=[r for r in samples if r['direction']==direction and r['phase_index']==i]
        joints=[weighted_position([r['keypoints_normalized'][j] for r in rows],[r['keypoint_scores'][j] for r in rows]) for j in range(17)]
        shafts=[r for r in rows if r['shinai'].get('anchor_normalized') and not r['shinai'].get('excluded') and min(r['keypoint_scores'][9:11])>=.3]
        shinai=None
        if len(shafts)>=3:
            w=np.array([np.mean(r['keypoint_scores'][9:11]) for r in shafts]);theta=np.array([r['shinai']['angle_radians'] for r in shafts]);z=np.average(np.exp(1j*theta),weights=w)
            if abs(z)>=.6:
                shinai={'anchor_xy':np.average([r['shinai']['anchor_normalized'] for r in shafts],axis=0,weights=w).tolist(),
                        'angle_radians':float(np.angle(z)),'concentration':float(abs(z)),'n':len(shafts),'n_manual':sum(r['shinai'].get('method')=='manual_visual_direction' for r in shafts),'schematic_length_standing_spans':.65}
        frames.append({'phase':float(PHASES[i]),'joints':joints,'shinai':shinai,'n_strikes':len(rows)})
    return {'name':name,'direction':direction,'frames':frames}


def shaft(ax,q,color):
    if not q:return
    u=np.array([np.cos(q['angle_radians']),np.sin(q['angle_radians'])]);xy=np.array(q['anchor_xy'])+np.array([40,690])[:,None]*u
    ax.plot(xy[:,0],xy[:,1],color=color,lw=2,ls='-',zorder=4)


def figure(templates,title,path):
    fig,axes=plt.subplots(4,4,figsize=(17,17));fig.subplots_adjust(left=.025,right=.99,top=.9,bottom=.075,hspace=.25,wspace=.03)
    for i,ax in enumerate(axes.flat):
        for template,color in templates:
            row=template['frames'][i];draw_body(ax,row['joints'],color,width=1.5,alpha=.85);shaft(ax,row['shinai'],color)
        ax.set_xlim(-950,1450);ax.set_ylim(700,-1250);ax.set_aspect('equal');ax.axis('off')
        ax.set_title(f"Phase {PHASES[i]*100:.0f}%"+(' · start' if i==0 else ' · cut finish' if i==15 else ''),fontsize=11)
    fig.suptitle(title,fontsize=22,fontweight='bold',x=.025,ha='left')
    legend='    '.join(f"{'Blue' if c==BLUE else 'Orange'}: {t['name']} (n={t['frames'][0]['n_strikes']})" for t,c in templates)
    fig.text(.025,.94,legend+'    ·    Read left to right, then down',fontsize=13)
    fig.text(.025,.025,'Phase alignment: start → overhead transition (50%) → cut finish. Standing-span scaling; finish-frame hip at origin.\nSolid shinai: automatic + visually marked directions; schematic length. Slow-motion footage: no real-time speed inferred.',fontsize=11,color='#52606d')
    save(fig,path)


def build(annotations):
    (OUT/'reviewed_annotations.json').write_text(json.dumps(annotations,indent=2))
    manual=json.loads((ROOT/'drill_manual_shinai.json').read_text())
    (OUT/'manual_shinai_annotations.json').write_text(json.dumps(manual,indent=2))
    templates={};audit=[]
    for name in NAMES:
        if annotations[name]['review_status']!='reviewed':raise ValueError(name+' annotations need review')
        samples=json.loads((OUT/name/'phase_samples.json').read_text())
        for event in annotations[name]['events']:
            for phase,key in [(0,'start_frame'),(15,'end_frame')]:
                matches=[r for r in samples if r['strike']==event['strike'] and r['phase_index']==phase]
                if len(matches)!=1 or matches[0]['source_frame']!=event[key]:
                    raise ValueError(name+' phase cache is stale; rerun --extract')
        exclusions={(e['strike'],e['phase_index']):e['reason'] for e in annotations[name].get('shinai_exclusions',[])}
        for row in samples:
            reason=exclusions.get((row['strike'],row['phase_index']))
            if reason:row['shinai'].update(excluded=True,exclusion_reason=reason)
        samples=apply_manual(samples,name,annotations[name]['source_sha256'],manual)
        for direction in ['forward','backward']:
            template=average(samples,name,direction);templates[(name,direction)]=template
            ev=[e for e in annotations[name]['events'] if e['direction']==direction]
            template.update(events=ev,standing_span_px=annotations[name]['standing_span_px'],source_sha256=annotations[name]['source_sha256'],shinai_exclusions=annotations[name]['shinai_exclusions'])
            folder=OUT/'templates';folder.mkdir(exist_ok=True)
            filename=f'{name.lower()}_{direction}'
            (folder/(filename+'.json')).write_text(json.dumps(template,indent=2,allow_nan=False))
            figure([(template,BLUE if name=='Sensei' else ORANGE)],f'{name} · average {direction} strike',folder/filename)
            audit.append({'name':name,'direction':direction,'strikes':len(ev),'mean_playback_duration_s':float(np.mean([e['duration_seconds'] for e in ev])),
                          'shinai_phases_supported':sum(f['shinai'] is not None for f in template['frames'])})
    comparisons=OUT/'comparisons';comparisons.mkdir(exist_ok=True);cards=[];files=[]
    for name in NAMES[1:]:
        for direction in ['forward','backward']:
            filename=f'{name.lower()}_vs_sensei_{direction}';files.append(filename)
            figure([(templates[('Sensei',direction)],BLUE),(templates[(name,direction)],ORANGE)],f'{name} vs Sensei · {direction} strikes',comparisons/filename)
            cards.append(f'<h2>{name} vs Sensei — {direction}</h2><p><a href="comparisons/{filename}.png">PNG</a> · <a href="comparisons/{filename}.svg">SVG</a></p><img loading="lazy" src="comparisons/{filename}.png" alt="{name} {direction} comparison">')
    (OUT/'analysis_summary.json').write_text(json.dumps({'analysis':'Solo drill phase templates','manual_shinai':{'marks':len(manual['marks']),'method':'Assistant visual source-frame shaft directions; three repetitions for each previously missing phase; schematic length.'},'timing':'Slow-motion playback time only; slowdown factor not established. No physical contact.','alignment':'Piecewise linear phase mapping: start 0%, overhead hand transition 50%, cut finish 100%. Pose coordinates linearly interpolated in playback time; shafts estimated on nearest sampled source frame.','space':'Upright/reflected coordinates; constant initial nose-to-ankle standing-span normalization per person; each strike translated once by finish hip midpoint; no per-frame recentering.','templates':audit},indent=2))
    with zipfile.ZipFile(OUT/'six_comparisons.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in files:
            for ext in ['png','svg']:z.write(comparisons/(name+'.'+ext),name+'.'+ext)
    with zipfile.ZipFile(OUT/'eight_templates.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted((OUT/'templates').glob('*')):z.write(p,p.name)
    table=''.join(f"<tr><td>{r['name']}</td><td>{r['direction']}</td><td>{r['strikes']}</td><td>{r['shinai_phases_supported']}/16</td></tr>" for r in audit)
    links=''.join(f'<li>{name}: <a href="templates/{name.lower()}_forward.png">forward</a> · <a href="templates/{name.lower()}_backward.png">backward</a></li>' for name in NAMES)
    (OUT/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><title>Forward and backward strike templates</title><style>body{font:16px system-ui;max-width:1450px;margin:32px auto;padding:20px;color:#243344}img{width:100%}p{line-height:1.6}td,th{padding:8px 18px;text-align:left}a{color:#1479b8}</style>
<h1>Forward and backward strikes — compared with Sensei</h1>
<p>Blue: Sensei. Orange: the named practitioner. Six comparisons, plus eight standalone average templates. Each 4×4 grid shows the full raising and cutting movement at 16 matched phases. Phase 50% aligns the overhead hand transition; 100% is the visually reviewed cut-finish reference, not a physical contact.</p>
<p>These are slow-motion recordings. Phase labels are used instead of milliseconds; stored durations describe playback, not real execution time. Each person is scaled by their initial standing nose-to-ankle span and each strike is translated once to its finish-frame hip midpoint. This removes global size and position differences while retaining approach/retreat. It does not correct camera perspective or enforce anatomical bone lengths.</p>
<p>Joint means use confidence weights with low-confidence observations excluded and distant estimates downweighted. Shinai means require at least three visible shaft estimates and consistent directions. Missing template phases were supplemented by 78 visually marked source-frame shaft directions (three repetitions per missing phase). <a href="manual_shinai_annotations.json">Manual annotations</a> and <a href="manual_review/index.html">source overlays</a> are available. Solid shafts have schematic length; no physical tip or speed is inferred. Missing estimates are omitted. Hidden knees under hakama and out-of-frame weapons remain limitations.</p>
<p><a href="six_comparisons.zip">Six comparison figures (PNG + SVG)</a> · <a href="eight_templates.zip">Eight templates (PNG + SVG + JSON)</a> · <a href="analysis_summary.json">Method and counts</a></p><table><tr><th>Person</th><th>Direction</th><th>Strikes</th><th>Shinai phases</th></tr>'''+table+'</table><h2>Individual templates</h2><ul>'+links+'</ul>'+''.join(cards)+'</html>')
    print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--extract',nargs='*');parser.add_argument('--build',action='store_true');args=parser.parse_args()
    annotations=json.loads((ROOT/'drill_annotations.json').read_text())
    for name in args.extract or []:extract(name,annotations[name])
    if args.build:build(annotations)
