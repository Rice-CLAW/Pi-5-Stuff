

#!/usr/bin/env python3
"""Display-only quaternion diagnostic; uses Reader from test_emg_imu_fixed.py."""
import argparse, csv, math, time
from pathlib import Path
from collections import deque, Counter
import numpy as np
from test_emg_imu_fixed import Reader, rotation

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--address',required=True)
    p.add_argument('--kinesis',default='.venv/bin/kinesis-linux')
    p.add_argument('--seconds',type=float,default=60)
    p.add_argument('--output',type=Path,default=Path('imu_diagnostic.csv'))
    a=p.parse_args()
    counts=Counter(); hist=deque(); last=None; last_print=0.; gaps=[]
    with Reader([str(Path(a.kinesis).resolve()),'listen','--address',a.address,'--raw-emg']) as reader, a.output.open('x',newline='') as f:
        w=csv.writer(f); w.writerow(['host_time','sequence','w','x','y','z','gap_s','age_s','rotation_deg',*[f'{mode}_{s}_up_{u}_delta_deg' for mode in ('direct','inverse') for s in 'XYZ' for u in 'XYZ']])
        start=time.monotonic(); print('Move slowly: raise/lower by bending elbow, then rotate palm, then sweep sideways. No motor output.',flush=True)
        while time.monotonic()-start<a.seconds:
            e=reader.get(); now=time.monotonic()
            if e is not None:
                counts[e.get('event')]+=1
                if e.get('event')=='orientation':
                    try:
                        t=float(e['received_at']); q=np.asarray(e['values'],float); r=rotation(q)
                    except (KeyError,TypeError,ValueError):
                        counts['invalid_orientation']+=1; continue
                    gap=math.nan if last is None else t-last
                    if last is not None and gap<=0: continue
                    if last is not None: gaps.append(gap)
                    last=t; hist.append((t,r))
                    while len(hist)>1 and t-hist[1][0]>=.8: hist.popleft()
                    old=hist[0][1]; span=t-hist[0][0]
                    angle=math.degrees(math.acos(float(np.clip((np.trace(old.T@r)-1)/2,-1,1))))
                    # Matrix row=world axis, column=sensor axis; transposed for inverse convention.
                    d=np.degrees(np.arcsin(np.clip(r,-1,1))-np.arcsin(np.clip(old,-1,1)))
                    vals=np.concatenate([d.T.ravel(),d.ravel()]); w.writerow([t,e.get('sequence'),*q,gap,now-t,angle,*vals]); f.flush()
            if now-last_print>=.5:
                last_print=now
                if last is None: print('Waiting for orientation; events:',dict(counts),flush=True); continue
                if now-last>1: print(f'Orientation stale: {now-last:.2f}s | count {counts["orientation"]}',flush=True); continue
                print(f'IMU n={counts["orientation"]} gap={gap:.3f}s age={now-last:.3f}s span={span:.2f}s rotation={angle:.1f} deg | world Z: X={d[2,0]:+.1f} Y={d[2,1]:+.1f} Z={d[2,2]:+.1f} | inverse Z: X={d[0,2]:+.1f} Y={d[1,2]:+.1f} Z={d[2,2]:+.1f}',flush=True)
    print('Event counts:',dict(counts)); print('Median orientation interval:',np.median(gaps) if gaps else 'unavailable'); print('Saved:',a.output)
if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: print('\nStopped')
