"""Closed loop with pictures drawn from the real corridor photo and the real detector."""
import sys, os, math; sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.environ['SCRIPTS'])
import numpy as np, cv2, ctypes, time
import perception_geometry as PG; from physical_lane_geometry import detect_physical_lane, estimate_tape_end, reaches_lookahead
from world import World, lib; from lane_fusion import LaneFusion
K = np.array([[613.86816,0,332.43115],[0,620.19641,235.87418],[0,0,1]]); h=.17; p=math.radians(4.7); c,s=math.cos(p),math.sin(p)
Rm=np.array([[c,0,s],[0,1,0],[-s,0,c]])@np.array([[0,0,1],[-1,0,0],[0,-1,0.]]); tr=np.array([0,0,h]); H=PG.compute_ground_to_image_homography(K,Rm,tr); Hi=np.linalg.inv(H)
B,size=PG.build_bev_warp_matrix(K,Rm,tr,x_min=.05,x_max=1.35,y_min=-.75,y_max=.75,resolution=.005,ground_z=0.); V=PG.compute_bev_valid_mask(B,size,(640,480),Rm,tr,x_max=1.35,y_max=.75,resolution=.005,ground_z=0.)
base=cv2.imread(os.environ['FRAME']); rng=np.random.default_rng(1)
from tilting_lane import TiltingLane
def tilt(t,x): return math.radians(2.1+WOB*1.3*math.sin(5*t)*(x>.02)+WOB*2.3*(x>1.5)+WOB*1.0*(0.02<x<.6))
def rot(q):
    c,s=math.cos(q),math.sin(q); return np.array([[c,0,s],[0,1,0],[-s,0,c]])@np.array([[0,0,1],[-1,0,0],[0,-1,0.]])
WOB=0
class Eye:
    def __init__(self): self.t=TiltingLane(K,(0,0,h),(640,480),.435,math.radians(2.1)); self.tr=[]
    def look(self,w):
        C,D=math.cos(w.p),math.sin(w.p); M=np.array([[C,-D,0],[D,C,w.y-OFF],[0,0,1.]]); q0=tilt(w.t,w.x)
        Ht=PG.compute_ground_to_image_homography(K,rot(q0),tr)
        im=cv2.warpPerspective(base,H@M@np.linalg.inv(Ht),(640,480),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
        for g0,g1 in tuple(w.gaps)+((w.end,99),):
            r0,r1=max(.12,g0-w.x),min(6,g1-w.x)
            if r1<=.12 or r0>=5: continue
            for yy in (.2175,-.2175):
                g=np.array([[r0,yy-.045+OFF0,1],[r0,yy+.045+OFF0,1],[r1,yy+.045+OFF0,1],[r1,yy-.045+OFF0,1.]]).T; q=Ht@np.linalg.inv(M)@g; q=(q[:2]/q[2]).T
                m=np.zeros((480,640),np.uint8); cv2.fillConvexPoly(m,np.int32(q),255); im=np.where(m[...,None]>0,cv2.blur(np.roll(im,90 if yy>0 else -90,1),(15,5)),im)
        im=np.clip(im+rng.normal(0,4,im.shape),0,255).astype(np.uint8)
        r=self.t.look(im)
        if r['lateral'] is None: return False,0,0,None,False
        self.tr.append(abs(math.degrees(r['pitch']-q0))); return True,r['lateral'],r['heading'],r['end'],r['strong']
RES=[]; OFF=OFF0=0.; w0=World(); r=Eye().look(w0); print('photo straight: lateral %.3f heading %.2f deg'%(r[1],math.degrees(r[2])))
B0=math.atan(math.tan(r[2])); C0=r[1]-.75*math.tan(r[2])     # where the lane really is in the photo
OFF0=C0
def go(name,**kw):
    y0=kw.pop('y',0); w=World(y=y0,**kw); f=LaneFusion(); lib.core_calibrated(w.core,1); eye=Eye(); q=[];k=0;run=False;log=[];seen=0;tot=0
    while w.t<45:
        w.step();k+=1
        if k%4==0:
            b=ctypes.create_string_buffer(140); lib.core_telemetry(w.core,b,140,int(w.t*1000)); i=b.value.decode()[1:].split('*')[0].split(','); f.add_pose(w.t,*map(float,i[3:6]))
        if k%16==0: m=eye.look(w); q.append((w.t,m)); tot+=1; seen+=bool(m[4])
        if k%16==0 and os.environ.get('RES') and run and m[4]:
            e=min([g[0]-w.x for g in w.gaps if g[0]>w.x]+[w.end-w.x if w.end>w.x else 99,99]); b=max([g[1]-w.x for g in w.gaps if g[1]-w.x>0 and g[0]-w.x<0]+[0])
            RES.append((e,b,100*(m[1]+(w.y-C0)/math.cos(w.p)+.75*math.tan(w.p)-.75*math.tan(B0)),math.degrees(m[2]+w.p-B0)))
        while q and w.t-q[0][0]>float(os.environ.get('LAG','.45')):
            t,m=q.pop(0)
            f.add_frame(t,m[0],m[1],m[2],m[4])
            if m[3] and run: f.add_end(t,m[3])
        if k%8==0 and w.t>1.5: w.send(f'L,{f.s[0]:.4f},{f.s[1]:.5f},{f.goal:.3f}')
        if not run and w.t>3: run=bool(w.send('G'))
        # lane truth in the photo: y = C0 + tan(B0) x at the camera, constant along the endless picture
        if run: log.append((w.x,w.y-C0,w.p))
        if run and w.out[2]>=4 and w.vl+w.vr<.01: break
    far=[a for a in log if a[0]>2]; print(f'{name:14s} stop {w.x:.2f} m  goal {f.goal:.2f}  strong {seen}/{tot}  offset after 2 m: min {100*min(a[1] for a in far):+.1f} max {100*max(a[1] for a in far):+.1f} cm  tilt err med {np.median(eye.tr):.2f} max {max(eye.tr):.2f}',flush=True)
CASES={'a':('straight',dict()),'b':('offset+angle',dict(y=.04,yaw=.05,right=.85)),'c':('gap 3-5 m',dict(gaps=((3,5),),drift=.0008)),'d':('ends 9.9 m',dict(end=9.9)),'e':('ends 5 m',dict(end=5.,y=-.03))}
WOB=float(os.environ.get('WOB','0'))
n,kw=CASES[sys.argv[1]]; go(n,**kw)

if RES:
    for lo in np.arange(.2,1.7,.1):
        r=[x for x in RES if lo<=x[0]<lo+.1]
        if r: print('RES tape end in %.1f m: n %d side err cm mean %+.1f max %.1f | heading err deg mean %+.1f max %.1f'%(lo,len(r),np.mean([x[2] for x in r]),max(abs(x[2]) for x in r),np.mean([x[3] for x in r]),max(abs(x[3]) for x in r)))
    for lo in np.arange(.0,1.4,.1):
        r=[x for x in RES if x[1]>0 and lo<=x[1]<lo+.1]
        if r: print('RES tape restarts in %.1f m: n %d side %+.1f max %.1f | heading %+.1f max %.1f'%(lo,len(r),np.mean([x[2] for x in r]),max(abs(x[2]) for x in r),np.mean([x[3] for x in r]),max(abs(x[3]) for x in r)))
