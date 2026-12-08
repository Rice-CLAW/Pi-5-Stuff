#!/usr/bin/env python3
"""Display-only EMG + quaternion tilt experiment. No GPIO or motor output.
Requires a Kinesis build emitting EMG and orientation JSON on stdout.
Use --probe to inspect events; configure the actual orientation schema explicitly.
"""
import argparse, csv, json, math, queue, subprocess, threading, time, tempfile
from pathlib import Path
from collections import deque
from types import SimpleNamespace
import numpy as np

STALE = .20

class Reader:
    def __init__(self, command):
        self.command = command
        self.q = queue.Queue(maxsize=2048)
        self.failed = threading.Event()
    def __enter__(self):
        self.p = subprocess.Popen(self.command, stdout=subprocess.PIPE, text=True, bufsize=1)
        def run():
            try:
                for line in self.p.stdout:
                    try:
                        e = json.loads(line)
                        if isinstance(e, dict): self.q.put_nowait(e)
                    except json.JSONDecodeError: pass
                    except queue.Full: break
            finally: self.failed.set()
        threading.Thread(target=run, daemon=True).start()
        return self
    def get(self):
        if self.failed.is_set(): raise RuntimeError('Kinesis ended or event queue overflowed')
        try: return self.q.get(timeout=.05)
        except queue.Empty: return None
    def __exit__(self,*_):
        if self.p.poll() is None:
            self.p.terminate()
            try: self.p.wait(timeout=3)
            except subprocess.TimeoutExpired: self.p.kill(); self.p.wait()

class RMS:
    """250 ms sequence-based windows; tolerate up to 8 missing batches."""
    def __init__(self, min_batches=24):
        self.min_batches = min_batches
        self.reset()
    def reset(self):
        self.buf = deque()
        self.seq = None
        self.next_end = None
        self.received = self.missing = self.windows = self.rejected = 0
    def push(self,e):
        try:
            seq=int(e['sequence']); x=np.asarray(e['samples'],float)
            if x.shape!=(16,8) or not np.isfinite(x).all(): raise ValueError()
        except (ValueError,TypeError,KeyError): return None
        if self.seq is not None:
            if seq <= self.seq: return None
            self.missing += seq-self.seq-1
        self.received += 1
        self.seq=seq
        if self.next_end is None: self.next_end=seq+31
        self.buf.append((seq,x))
        while self.buf and self.buf[0][0]<seq-37: self.buf.popleft()
        if seq<self.next_end: return None
        end=self.next_end+(seq-self.next_end)//6*6
        self.next_end=end+6
        blocks=[b for k,b in self.buf if end-31<=k<=end]
        if len(blocks)<self.min_batches:
            self.rejected+=1
            return None
        x=np.concatenate(blocks); x-=x.mean(axis=0)
        self.windows+=1
        return float(np.sqrt(np.mean(x*x,axis=0)).mean())

def rotation(q):
    q=np.asarray(q,float)
    if q.shape!=(4,) or not np.isfinite(q).all() or np.linalg.norm(q)<1e-9: raise ValueError('bad quaternion')
    w,x,y,z=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)], [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)], [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def cue(old,new,vertical,minimum,tolerance):
    # Difference in forearm elevation, excluding horizontal sweeps and axial roll.
    a=math.asin(float(np.clip(old@vertical,-1,1)))
    b=math.asin(float(np.clip(new@vertical,-1,1)))
    change=math.degrees(b-a)
    total=math.degrees(math.acos(float(np.clip(old@new,-1,1))))
    if abs(change)<minimum or abs(change)<total*math.cos(math.radians(tolerance)): return 'NONE',change
    return ('UP' if change>0 else 'DOWN'),change

def vector(s):
    v=np.asarray([float(x) for x in s.split(',')]); n=np.linalg.norm(v)
    if v.shape!=(3,) or not np.isfinite(v).all() or n==0: raise ValueError('expected nonzero x,y,z')
    return v/n

def quaternion(e,args):
    q=e
    for key in args.quat_field.split('.'): q=q[key]
    if isinstance(q,dict): q=[q[k] for k in 'wxyz']
    elif args.order=='xyzw': q=[q[3],*q[:3]]
    r=rotation(q)
    return (r.T if args.inverse else r)@args.axis

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--address',required=True); p.add_argument('--kinesis',default='.venv/bin/kinesis-linux')
    p.add_argument('--motion-flag',action='append',default=[],help='Verified CLI option; use --motion-flag=--OPTION')
    p.add_argument('--probe',action='store_true'); p.add_argument('--orientation-event'); p.add_argument('--quat-field',default='quaternion')
    p.add_argument('--order',choices=['wxyz','xyzw'],default='wxyz'); p.add_argument('--inverse',action='store_true')
    p.add_argument('--axis',type=vector,help='Sensor axis pointing elbow to wrist, e.g. 1,0,0; verify first')
    p.add_argument('--vertical',type=vector,help='Verified quaternion world-up vector, e.g. 0,0,1')
    p.add_argument('--min-batches',type=int,default=24,help='Minimum observed batches per 32-batch EMG window (default 24)')
    p.add_argument('--on',type=float,default=70); p.add_argument('--off',type=float,default=50)
    p.add_argument('--degrees',type=float,default=12); p.add_argument('--tolerance',type=float,default=30)
    p.add_argument('--imu-timeout',type=float,default=1.5,help='Display-only host arrival timeout')
    p.add_argument('--imu-window',type=float,default=1.2,help='Device-time orientation history in seconds')
    p.add_argument('--output',type=Path,default=Path.home()/'emg_imu_runs')
    a=p.parse_args()
    if not math.isfinite(a.imu_timeout) or not math.isfinite(a.imu_window) or not .2<=a.imu_timeout<=3 or not .2<=a.imu_window<=3: p.error('Invalid IMU timing')
    if not 16<=a.min_batches<=32: p.error('--min-batches must be 16 to 32')
    if not 0<a.off<a.on<=100 or not 0<a.degrees<90 or not 0<a.tolerance<90: p.error('Invalid thresholds')
    if not a.probe and (not a.orientation_event or a.axis is None or a.vertical is None): p.error('Verify motion event, forearm axis and world-up first; use --probe')
    a.output.mkdir(parents=True,exist_ok=True); out=Path(tempfile.mkdtemp(prefix='hybrid-',dir=a.output)); print('Saving:',out)
    cmd=[str(Path(a.kinesis).resolve()),'listen','--address',a.address,'--raw-emg',*a.motion_flag]
    with Reader(cmd) as reader, (out/'events.jsonl').open('w') as raw:
        def read():
            e=reader.get()
            if e is not None: raw.write(json.dumps(e)+'\n')
            return e
        if a.probe:
            end=time.monotonic()+30; seen=set()
            while time.monotonic()<end:
                e=read()
                if e is not None and e.get('event') not in seen:
                    seen.add(e.get('event')); print(e if e.get('event')!='emg_batch' else 'emg_batch received',flush=True)
            print('Event types:',seen); return
        rms=RMS(a.min_batches); first=time.monotonic()+75; emg_seen=imu_seen=False
        def stamp(e):
            t=float(e['received_at']); now=time.monotonic()
            if not 0<=now-t<=STALE: raise ValueError('stale timestamp')
            return t
        while time.monotonic()<first and not (emg_seen and imu_seen):
            e=read()
            if e is None: continue
            try:
                if e.get('event')=='emg_batch': stamp(e); emg_seen=True
                if e.get('event')==a.orientation_event: quaternion(e,a); int(e['timestamp_us']); imu_seen=True
            except (ValueError,KeyError,TypeError,IndexError): continue
        if not (emg_seen and imu_seen): raise RuntimeError('Both timestamped streams required; check --probe and CLI options')
        def capture(prompt,seconds):
            input(prompt+' Press Enter to start. '); start=time.monotonic(); end=start+seconds; rms.reset(); vals=[]
            while time.monotonic()<end:
                e=read()
                if e is None or e.get('event')!='emg_batch': continue
                try: t=stamp(e)
                except (ValueError,KeyError,TypeError): continue
                if t<start: continue
                v=rms.push(e)
                if v is not None and t-start>=.75: vals.append(v)
            print(f'Relax. Received {rms.received} batches, {rms.missing} missing, {rms.windows} valid windows ({len(vals)} after settling), {rms.rejected} rejected.',flush=True)
            if len(vals)<10: raise RuntimeError('Too few valid EMG windows; inspect packet loss and retry. For display-only testing, --min-batches 20 is available.')
            return np.asarray(vals)
        rest=capture('Relax forearm.',3); motion=capture('Move arm normally without deliberate wrist contraction.',5); ref=capture('Hold a strong comfortable contraction; stop if uncomfortable.',3)
        reference=float(ref.mean());
        if reference<=0 or not np.isfinite(reference): raise RuntimeError('Invalid reference')
        summary={'reference':reference,'motion_max_pct':float(motion.max()/reference*100),'rest_max_pct':float(rest.max()/reference*100),'on':a.on,'off':a.off}
        (out/'calibration.json').write_text(json.dumps(summary,indent=2)); print(summary)
        if max(summary['motion_max_pct'],summary['rest_max_pct'])>=a.off: print('WARNING: non-command EMG overlaps thresholds; display-only experiment.')
        print('Verify UP/DOWN with known movements. No motor output. Ctrl+C to stop.')
        hist=deque(); last_device=None; last_raw=None; device_time=0.; last_imu=last_emg=-math.inf; pct=0.; state='REARM'; candidate=None; rms.reset(); last_print=0
        with (out/'live.csv').open('w',newline='') as f:
            writer=csv.writer(f); writer.writerow(['host_time','rms_pct','tilt_change_deg','cue','display_command','imu_age_s','imu_device_span_s'])
            while True:
                e=read(); now=time.monotonic(); direction='NONE'; delta=math.nan
                if e is not None:
                    try:
                        if e.get('event')==a.orientation_event:
                            t=float(e['received_at'])
                            if not 0<=now-t<=a.imu_timeout: raise ValueError('stale IMU')
                            v=quaternion(e,a)
                            raw_tick=int(e['timestamp_us']) & 0xffffffff
                            if last_raw is None:
                                step=0.
                            else:
                                step=((raw_tick-last_raw)&0xffffffff)/1e6
                                if step==0: continue
                                if step>3:
                                    hist.clear(); state='REARM'; candidate=None
                                    step=0.
                            device_time+=step; last_raw=raw_tick
                            hist.append((device_time,v)); last_imu=t
                            while len(hist)>1 and device_time-hist[0][0]>a.imu_window: hist.popleft()
                        elif e.get('event')=='emg_batch':
                            t=stamp(e); v=rms.push(e)
                            if v is not None: pct=v/reference*100; last_emg=t
                    except (ValueError,KeyError,TypeError,IndexError): pass
                imu_age=now-last_imu
                span=hist[-1][0]-hist[0][0] if len(hist)>1 else 0.
                if imu_age<=a.imu_timeout and span>=.10:
                    direction,delta=cue(hist[0][1],hist[-1][1],a.vertical,a.degrees,a.tolerance)
                if now-last_emg>STALE or imu_age>a.imu_timeout:
                    state='REARM'; candidate=None
                    if imu_age>a.imu_timeout: hist.clear()
                elif pct<a.off:
                    state='IDLE'; candidate=None
                elif state=='IDLE':
                    if pct>=a.on:
                        if candidate is None: candidate=now
                        if now-candidate>=.10 and direction!='NONE' and e is not None and e.get('event')==a.orientation_event and now-last_imu<.15: state='EXTENSION' if direction=='UP' else 'FLEXION'
                        elif now-candidate>a.imu_timeout: state='REARM'
                    else: candidate=None
                display=state if state in ('EXTENSION','FLEXION') else 'STOP'
                if now-last_print>=.10:
                    tilt=f'{delta:+6.1f}' if math.isfinite(delta) else '   N/A'
                    print(f'\rEMG {pct:6.1f}% | tilt {tilt} deg | {direction:4} | {display:9} | IMU age {imu_age:4.2f}s span {span:4.2f}s   ',end='',flush=True)
                    writer.writerow([now,pct,delta,direction,display,imu_age,span]); f.flush(); last_print=now

if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: print('\nSTOP — test ended')
    except (RuntimeError,OSError,ValueError) as e: raise SystemExit(f'STOP — {e}')
