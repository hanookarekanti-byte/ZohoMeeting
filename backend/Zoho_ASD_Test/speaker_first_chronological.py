import argparse, csv, json, re, shutil, subprocess
from collections import Counter
from pathlib import Path
from typing import Any
import cv2
import numpy as np

ROOT = Path(r"D:\BlockTxm_MultiMeeting\Zoho_ASD_Test")
VIDEO = Path(r"D:\BlockTxm_MultiMeeting\data\recordings\webcamevideoFolder\webcameonVideo.mp4")
PRED = ROOT / "output" / "predictions" / "talknet_predictions_0_600s.json"
SEGMENTS = ROOT / "output" / "timestamps" / "speaker_timestamps_0_600s.json"
OUT = ROOT / "output" / "timestamps" / "speaker_first_chronological_0_600s.json"
SAMPLE_STEP = 0.5
OCR_SCALE = 4
PSM = 11
MIN_CONF = 40.0
def dark_runs(vals, threshold=18):
    idx=np.flatnonzero(vals < threshold)
    if not len(idx): return []
    runs=[]; s=p=int(idx[0])
    for v in idx[1:]:
        i=int(v)
        if i!=p+1: runs.append((s,p)); s=i
        p=i
    runs.append((s,p)); return runs

def dividers(gray, axis):
    means=gray.mean(axis=axis); extent=len(means); maxw=max(8,round(extent*.015))
    return [(s,e) for s,e in dark_runs(means) if 1<=e-s+1<=maxw and extent*.05<=s and e<=extent*.95]

def ranges(extent, divs):
    out=[]; start=0
    for a,b in divs:
        if a>start: out.append((start,a-1))
        start=b+1
    if start<extent: out.append((start,extent-1))
    return out

def gallery_tiles(frame):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    cd=dividers(gray,0); rd=dividers(gray,1)
    cols=ranges(frame.shape[1],cd); rows=ranges(frame.shape[0],rd)
    if not cd or not rd or len(cols)>8 or len(rows)>8: return None
    visx=np.flatnonzero(gray.mean(axis=0)>5); visy=np.flatnonzero(gray.mean(axis=1)>5)
    if len(visx):
        if cols[0][0]==0: cols[0]=(int(visx[0]),cols[0][1])
        if cols[-1][1]==frame.shape[1]-1: cols[-1]=(cols[-1][0],int(visx[-1]))
    if len(visy):
        if rows[0][0]==0: rows[0]=(int(visy[0]),rows[0][1])
        if rows[-1][1]==frame.shape[0]-1: rows[-1]=(rows[-1][0],int(visy[-1]))
    tiles={}
    for ri,(top,bottom) in enumerate(rows):
        for ci,(left,right) in enumerate(cols):
            if right-left>=80 and bottom-top>=60: tiles[(ri,ci)]=(left,top,right,bottom)
    return tiles or None

def pip_tile(frame, face):
    h,w=frame.shape[:2]; x1,y1,x2,y2=[float(face[k]) for k in ('x1','y1','x2','y2')]
    fw=x2-x1; fh=y2-y1
    if fw<=0 or fh<=0 or x1<w*.75 or x2<w*.9 or y1>h*.12 or y2>h*.2 or fw>w*.15 or fh>h*.2: return None
    return (max(0,round(x1-fw*1.5)),max(0,round(y1-fh*.5)),w-1,min(h-1,round(y2+fh*.25)))

def tile_for_xy(x,y,tiles):
    for k,(l,t,r,b) in tiles.items():
        if l<=x<=r and t<=y<=b: return k
    return None

def ocr_tile(frame,tile,tesseract):
    l,t,r,b=tile; th=b-t+1; label_h=max(30,round(th*.22)); top=max(t,b-label_h+1)
    crop=frame[top:b+1,l:r+1]
    crop=cv2.bitwise_not(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)); crop=cv2.resize(crop,None,fx=OCR_SCALE,fy=OCR_SCALE,interpolation=cv2.INTER_CUBIC)
    ok,buf=cv2.imencode('.png',crop)
    if not ok: return None
    res=subprocess.run([tesseract,'stdin','stdout','--psm',str(PSM)],input=buf.tobytes(),capture_output=True,timeout=30)
    if res.returncode: return None
    raw=res.stdout.decode('utf8',errors='replace')
    words=[re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9'-]+$",'',w).strip() for w in raw.split()]
    words=[w for w in words if len(w)>=2 and re.search('[A-Za-z]',w)]
    if not words: return None
    if len(words)>=3 and words[0].lower() in {'may','of'}: words[0]='Mayor'
    titles={'cr','mayor','dr','mr','mrs','ms'}
    title=words[0] if words[0].lower() in titles else ''
    namewords=words[1:] if title else words
    if not namewords or namewords[-1].endswith('-'): return None
    tokens=([title] if title else [])+namewords[:2]
    name=' '.join(tokens).title()
    # Require at least two name-like tokens, ignoring title prefixes.
    parts=[re.sub('[^a-z0-9]','',x.lower()) for x in name.split() if x.lower() not in titles]
    return name if len(parts)>=2 else None

def resolve_tesseract():
    p=shutil.which('tesseract')
    if p: return p
    p=r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    if Path(p).is_file(): return p
    raise FileNotFoundError('Tesseract not found on PATH or standard install path.')

def load_json(p):
    if not p.is_file(): raise FileNotFoundError(p)
    return json.loads(p.read_text(encoding='utf-8'))

def merge_named(named, gap=1.0):
    named=sorted(named,key=lambda x:(x['starting'],x['ending'],x['speaker_name']))
    out=[]
    for item in named:
        if out and out[-1]['speaker_name']==item['speaker_name'] and item['starting']-out[-1]['ending']<=gap and item['starting']>=out[-1]['starting']:
            out[-1]['ending']=max(out[-1]['ending'],item['ending'])
            out[-1]['duration']=round(out[-1]['ending']-out[-1]['starting'],3)
        else: out.append(dict(item))
    return sorted(out,key=lambda x:(x['starting'],x['ending']))

def run(end_seconds=None, sample_step=SAMPLE_STEP):
    pred_data=load_json(PRED); segments=load_json(SEGMENTS); fps=float(pred_data['source_fps'])
    max_end=float(pred_data.get('end_seconds',600))
    end=min(max_end,end_seconds) if end_seconds else max_end
    frames={int(x['frame_number']):x for x in pred_data.get('frames',[])}
    # Work only within active TalkNet segment windows; sampling is dense enough to retry OCR in-window.
    segs=[s for s in segments if float(s['start_seconds'])<end and float(s['end_seconds'])>0]
    cap=cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened(): raise RuntimeError(f'Cannot open video: {VIDEO}')
    vf=float(cap.get(cv2.CAP_PROP_FPS))
    if abs(vf-fps)>.01: cap.release(); raise RuntimeError(f'FPS mismatch video={vf}, predictions={fps}')
    tess=resolve_tesseract(); named=[]; unresolved=[]; ocr_count=0; sample_count=0
    try:
        # Per segment: sample only frames where that segment's track is predicted speaking.
        for si,seg in enumerate(segs,1):
            st=max(0.0,float(seg['start_seconds'])); en=min(end,float(seg['end_seconds']))
            tid=int(seg['track_id']); candidates=[]; seen_tiles=set()
            ts=np.arange(st,en+1e-6,max(0.25,sample_step))
            for sec in ts:
                fno=round(float(sec)*fps); p=frames.get(fno)
                if not p: continue
                active=[face for face in p.get('faces',[]) if int(face.get('track_id',-1))==tid and bool(face.get('speaking',False))]
                if not active: continue
                sample_count+=1
                cap.set(cv2.CAP_PROP_POS_FRAMES,fno); ok,frame=cap.read()
                if not ok: continue
                tiles=gallery_tiles(frame)
                if tiles is None and len(active)==1:
                    pip=pip_tile(frame,active[0]); tiles={(-1,-1):pip} if pip else None
                if not tiles: continue
                face=active[0]
                cx=(float(face['x1'])+float(face['x2']))/2; cy=(float(face['y1'])+float(face['y2']))/2
                key=tile_for_xy(cx,cy,tiles)
                if key is None: continue
                # OCR is restricted to the tile containing this currently-speaking face.
                # Skip if multiple faces are present in that tile to avoid ambiguous attribution.
                all_faces=p.get('faces',[])
                occupants=[]
                for f in all_faces:
                    fx=(float(f['x1'])+float(f['x2']))/2; fy=(float(f['y1'])+float(f['y2']))/2
                    if tile_for_xy(fx,fy,tiles)==key: occupants.append(f)
                if len(occupants)!=1: continue
                tile=tiles[key]
                name=ocr_tile(frame,tile,tess); ocr_count+=1
                if name: candidates.append(name)
            if candidates:
                counts=Counter(candidates); winner,n=counts.most_common(1)[0]
                named.append({'starting':round(st,3),'ending':round(en,3),'speaker_name':winner,'duration':round(en-st,3),'ocr_samples':len(candidates),'name_votes':n,'track_id_internal':tid})
            else:
                unresolved.append({'starting':round(st,3),'ending':round(en,3),'duration':round(en-st,3),'track_id_internal':tid,'reason':'No readable name found in speaking tile during this segment'})
            if si%20==0: print(f'Segments processed: {si}/{len(segs)}')
    finally: cap.release()
    merged=merge_named(named)
    # Drop internal IDs/counts from final user-facing intervals; retain OCR support metrics.
    final=[{'starting':x['starting'],'ending':x['ending'],'speaker_name':x['speaker_name'],'duration':x['duration']} for x in merged]
    payload={'meeting_duration':round(end,3),'speaking_intervals':final,'unresolved_speaking_intervals':sorted(unresolved,key=lambda x:x['starting']),'processing':{'sample_step_seconds':sample_step,'speaking_samples_checked':sample_count,'tile_ocr_calls':ocr_count,'named_segments_before_merge':len(named),'named_intervals_after_merge':len(final)}}
    OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding='utf-8')
    csvpath=OUT.with_suffix('.csv')
    with csvpath.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['starting','ending','speaker_name','duration']); w.writeheader(); w.writerows(final)
    print(f'Named intervals: {len(final)}; unresolved segment windows: {len(unresolved)}; OCR calls: {ocr_count}')
    print(f'JSON: {OUT}\nCSV: {csvpath}')
    return payload

if __name__=='__main__':
    ap=argparse.ArgumentParser(description='Speaker-first OCR mapping: OCR only the tile of TalkNet-speaking faces.')
    ap.add_argument('--end-seconds',type=float,default=None,help='Optional preview duration cap')
    ap.add_argument('--sample-step',type=float,default=SAMPLE_STEP,help='Seconds between samples inside speaking intervals (default 0.5)')
    args=ap.parse_args(); run(args.end_seconds,args.sample_step)
