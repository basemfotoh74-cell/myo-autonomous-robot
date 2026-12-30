"""Closed loop with pictures drawn from the real corridor photo and the real detector."""
import sys, os, math; sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.environ['SCRIPTS'])
import numpy as np, cv2, ctypes, time
import perception_geometry as PG; from physical_lane_geometry import detect_physical_lane, estimate_tape_end, reaches_lookahead
from world import World, lib; from lane_fusion import LaneFusion
K = np.array([[613.86816,0,332.43115],[0,620.19641,235.87418],[0,0,1]]); h=.17; p=math.radians(4.7); c,s=math.cos(p),math.sin(p)
Rm=np.array([[c,0,s],[0,1,0],[-s,0,c]])@np.array([[0,0,1],[-1,0,0],[0,-1,0.]]); tr=np.array([0,0,h]); H=PG.compute_ground_to_image_homography(K,Rm,tr); Hi=np.linalg.inv(H)
B,size=PG.build_bev_warp_matrix(K,Rm,tr,x_min=.05,x_max=1.35,y_min=-.75,y_max=.75,resolution=.005,ground_z=0.); V=PG.compute_bev_valid_mask(B,size,(640,480),Rm,tr,x_max=1.35,y_max=.75,resolution=.005,ground_z=0.)
UU,VV=np.meshgrid(np.arange(640.),np.arange(480.)); base=cv2.imread(os.environ['FRAME']); rng=np.random.default_rng(1)
from tilting_lane import TiltingLane
def tilt(t,x): return math.radians(2.1+WOB*1.3*math.sin(5*t)*(x>.02)+WOB*2.3*(x>1.5)+WOB*1.0*(0.02<x<.6))
def rot(q):
    c,s=math.cos(q),math.sin(q); return np.array([[c,0,s],[0,1,0],[-s,0,c]])@np.array([[0,0,1],[-1,0,0],[0,-1,0.]])
WOB=0; TB=0.
class Eye:
    def __init__(self): self.t=TiltingLane(K,(0,0,h),(640,480),.435,math.radians(2.1)); self.tr=[]
    def look(self,w,hint=None):
        cx,cy=w.x+w.ahead*math.cos(w.p),w.y+w.ahead*math.sin(w.p)  # the camera is in front of the axle
        C,D=math.cos(w.p),math.sin(w.p); M=np.array([[C,-D,0],[D,C,cy-OFF],[0,0,1.]]); q0=tilt(w.t,cx)
        Ht=PG.compute_ground_to_image_homography(K,rot(q0),tr)
        # Real floor for both lanes: the left lane reuses the photo of the right one.
        uv=np.stack([UU,VV,np.ones_like(UU)]).reshape(3,-1); g=np.linalg.inv(Ht)@uv; floor=(VV.ravel()>K[1,2]-K[1,1]*math.tan(q0)+6)
        g=g[:2]/np.where(abs(g[2])<1e-9,1e-9,g[2]); r=C*g[0]-D*g[1]; Y=D*g[0]+C*g[1]+cy-OFF0-TB*r
        two=w.width if hasattr(w,'ltape') and w.width else 0
        if two:
            Z=np.where(Y>.2175,Y-two,Y); Z=np.where((Y>.2175)&(Z<-.2),-.19+abs(Z+.2)*.3,Z); Z=np.where(Z>.26,.15-np.minimum(Z-.26,3)%.25,Z)
        else: Z=Y
        q=H@np.stack([np.clip(r,.3,30),Z+OFF0+TB*r,np.ones_like(r)]); mx=np.where(floor,q[0]/q[2],-9).reshape(480,640).astype(np.float32); my=np.where(floor,q[1]/q[2],-9).reshape(480,640).astype(np.float32)
        im=cv2.remap(base,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(110,190,190))
        for g0,g1 in w.ltape:      # tape of the left lane, painted dark like the real one
            r0,r1=max(.12,g0-cx),min(6,g1-cx)
            if r1<=.12: continue
            f=lambda r,yy:[r,yy+OFF0+TB*r,1.]
            N=np.array([[C,-D,0],[D,C,cy-OFF],[0,0,1.]]); rr=np.linspace(r0,r1,30); yy=w.width+.2175
            P=[f(a,yy-.012) for a in rr]+[f(a,yy+.012) for a in rr[::-1]]; q=np.linalg.inv(N)@np.array(P).T; keep=q[0]>.13
            if keep.sum()<3: continue
            q=Ht@q[:,keep]; q=(q[:2]/q[2]).T; m=np.zeros((480,640),np.uint8); cv2.fillPoly(m,[np.int32(q)],255); m=cv2.GaussianBlur(m,(3,3),0)[...,None]/255.*.62; im=im*(1-m)+np.array([45,50,48])*m
        for x0,x1,y0,y1 in sorted(w.boxes,reverse=True):
            N=np.linalg.inv(np.array([[C,-D,0],[D,C,cy-OFF],[0,0,1.]])); pts=[]
            for X in (x0,x1):
                for Y in (y0,y1):
                    r=X-cx; q=N@np.array([r,Y+OFF0+TB*r,1.])
                    if q[0]<.13: break
                    for Z in (0.,.3): v=K@(rot(q0).T@(np.array([q[0],q[1],Z])-tr)); pts.append(v[:2]/v[2])
            if len(pts)==8: cv2.fillConvexPoly(im:=np.ascontiguousarray(im),cv2.convexHull(np.int32(np.clip(pts,-3000,3000))),(70,120,160))
        im=np.clip(im+rng.normal(0,4,im.shape),0,255).astype(np.uint8)
        r=self.t.look(im,hint=hint); self.im=im; self.r=r
        if r['lateral'] is None: return False,0,0,None,False
        self.tr.append(abs(math.degrees(r['pitch']-q0))); return True,r['lateral'],r['heading'],r['end'],r['strong']
OFF=OFF0=0.
W=.435
class W0(World): ltape=()
w0=W0(); w0.boxes=(); r=Eye().look(w0); B0=r[2]; C0=r[1]-.75*math.tan(B0); OFF0=C0; TB=math.tan(B0)
WOB=float(os.environ.get('WOB','0'))
def go(name,width=W,box=.15,gap=None,**kw):
    bx=((4.,4.3,-box,box),(8.,8.3,width-box,width+box)); w=World(boxes=bx,width=width,track=.9,tau=.5,noise=.5,**kw)
    w.ltape=((-1,99),) if gap is None else ((-1,gap[0]),(gap[1],99))
    f=LaneFusion(); f.lane_width=W; lib.core_calibrated(w.core,1); w.send(f'M,{W},2.0'); eye=Eye(); q=[];k=0;run=False;log=[];hint=None;lane=0;chg=0;stat={0:[0,0,0],1:[0,0,0],2:[0,0,0]};shots=[]
    while w.t<45:
        w.step();k+=1
        if k%4==0:
            b=ctypes.create_string_buffer(160); lib.core_telemetry(w.core,b,160,int(w.t*1000)); i=b.value.decode()[1:].split('*')[0].split(','); f.add_pose(w.t,*map(float,i[3:6])); lane=int(i[10]); chg=int(i[11])
            if f.frames>=15:
                rel=f.s[1]-float(i[5])+f.s[2]; e=f.offset(float(i[3]),float(i[4]))-lane*W; hint=(-e/math.cos(rel)+.75*math.tan(rel)+.35*math.tan(f.s[1]-float(i[5])),rel)
        if k%16==0:
            m=eye.look(w,hint); q.append((w.t,m)); p=2 if chg else lane; stat[p][0]+=1; stat[p][1]+=bool(m[0]); stat[p][2]+=bool(m[4])
            for a in ((.5,3.05,3.35,3.6,3.9,5.5,7.4,9.) if len(shots)<8 else ()):
                if a==(.5,3.05,3.35,3.6,3.9,5.5,7.4,9.)[len(shots)] and w.x>=a:
                    v=eye.r['bev'].copy(); M_=eye.r['mask']; v2=cv2.cvtColor(M_,cv2.COLOR_GRAY2BGR)
                    if eye.r['lateral'] is not None:
                        for z in (v,v2): cv2.polylines(z,[np.array([(round((.75-y)/.005),round((1.35-x)/.005)) for x,y in eye.r['points']],np.int32)],False,(0,255,0),2)
                    shots.append(np.vstack([cv2.resize(eye.im,(300,225)),v,v2])); break
        while q and w.t-q[0][0]>.1:
            t,m=q.pop(0); f.add_frame(t,m[0],m[1],m[2],m[4])
        if k%8==0 and w.t>1.5: w.send(f'L,{f.s[0]:.4f},{f.s[1]:.5f},{f.goal:.3f}')
        if not run and w.t>3: run=bool(w.send('G'))
        if run: log.append((w.x,100*(w.y),w.p))
        if run and w.out[2]>=4 and w.vl+w.vr<.01: break
    g=lambda lo,hi,c:'%+.1f..%+.1f'%(min(a[1]-100*c for a in log if lo<a[0]<hi),max(a[1]-100*c for a in log if lo<a[0]<hi)) if any(lo<a[0]<hi for a in log) else '--'
    print(f"{name:22s} stop {w.x:.2f} event-state {w.out[2]} | right {g(1.5,2.8,0)} | left {g(4.7,6.7,width)} | right again {g(8.9,10,0)} cm | box gap {100*w.clear:.0f} cm | frames total/found/strong right {stat[0]} left {stat[1]} changing {stat[2]}",flush=True)
    if os.environ.get('SHOT'): cv2.imwrite(os.environ['SHOT'],np.hstack(shots))
C={'a':('normal',{}),'b':('off centre',dict(y=.03,yaw=.04,right=.88)),'c':('width 47 cm',dict(width=.47)),'d':('left tape gap 5-6 m',dict(gap=(5,6),box=.2))}
n,kw=C[sys.argv[1]]; go(n,**kw)
