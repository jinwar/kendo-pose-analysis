"""Framewise RTMPose for single-person drills; YOLOX refreshes the crop every 10 frames."""
import argparse,json,time,hashlib,os
from pathlib import Path
import cv2,numpy as np
from rtmlib import YOLOX,RTMPose
from video_timing import timestamps
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/sensei_templates'
NAMES=['Sensei','Joe','Martyna','Jin']
INPUT=Path(os.environ.get('KENDO_DRILL_INPUT_DIR',str(Path.home()/'Downloads')))


def upright(frame):
    # All four supplied recordings are sideways. Rotate, then reflect for right-facing figures.
    return cv2.flip(cv2.rotate(frame,cv2.ROTATE_90_CLOCKWISE),1)


def run(name,detector,pose):
    source=INPUT/(name+'.mp4');folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
    dest=folder/'poses.jsonl'
    if (folder/'complete.json').exists():print(name,'cached',flush=True);return
    times=timestamps(source);cap=cv2.VideoCapture(str(source));box=None;t0=time.time()
    with dest.open('w') as out:
        for i,t in enumerate(times):
            ok,f=cap.read()
            if not ok:raise RuntimeError((name,i,'decode failed'))
            f=upright(f);h,w=f.shape[:2]
            refresh=(i%10==0 or box is None)
            if refresh:
                boxes=np.asarray(detector(f)).reshape(-1,4)
                if len(boxes):
                    # Single foreground practitioner, confirmed in source review.
                    box=max(boxes,key=lambda b:(b[2]-b[0])*(b[3]-b[1])).copy()
                else:box=None
            person=None
            if box is not None:
                # Margin permits normal motion between periodic detector updates.
                bw,bh=box[2:]-box[:2];crop=box+np.array([-.35*bw,-.15*bh,.35*bw,.15*bh]);crop=np.clip(crop,[0,0,0,0],[w-1,h-1,w-1,h-1])
                xy,score=pose(f,bboxes=crop[None,:])
                person={'keypoints_xy':xy[0].tolist(),'keypoint_scores':score[0].tolist(),'bbox_xyxy':box.tolist()}
            out.write(json.dumps({'frame':i,'time_seconds':t,'detector_refreshed':refresh,'person':person})+'\n')
            if i%300==0:print(name,i,'/',len(times),f'{time.time()-t0:.1f}s',flush=True)
    cap.release()
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    (folder/'complete.json').write_text(json.dumps({'source':str(source),'sha256':digest,'frames':len(times),'width':w,'height':h,'transform':'90 degrees clockwise, then horizontal reflection','pipeline':'YOLOX-m every 10 frames with expanded crop; RTMPose-m independently on every decoded frame','seconds':time.time()-t0},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--names',nargs='+',default=NAMES);args=parser.parse_args()
    cv2.setNumThreads(2)
    d=YOLOX(str(ROOT/'models/yolox_m.onnx'),model_input_size=(640,640),score_thr=.5,backend='onnxruntime',device='cpu')
    p=RTMPose(str(ROOT/'models/rtmpose_m.onnx'),backend='onnxruntime',device='cpu')
    for name in args.names:run(name,d,p)
