"""Build data.js for the demo: ten MNIST test images, inked along a pen path.
Every partial image is classified by the real 19-byte program.
usage: data.py test.raw lambda-b19 digit19.lmb features > data.js   (features = train/features.c compiled)"""
import json, subprocess, sys
import numpy as np
from PIL import Image

def thin(b):
    b=np.pad(b,1).astype(int)
    while True:
        ch=False
        for s in(0,1):
            N=[np.roll(b,sh,(0,1)) for sh in((1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1),(0,1),(1,1))]
            B=sum(N);A=sum((N[i]==0)&(N[(i+1)%8]==1) for i in range(8))
            c=(N[0]*N[2]*N[4]==0)&(N[2]*N[4]*N[6]==0) if s==0 else (N[0]*N[2]*N[6]==0)&(N[0]*N[4]*N[6]==0)
            r=(b==1)&(B>=2)&(B<=6)&(A==1)&c
            if r.any(): b[r]=0;ch=True
        if not ch:return b[1:-1,1:-1]
def walk(img, Y_):
    up=np.array(Image.fromarray(img).resize((112,112),Image.BICUBIC));sk=thin(up>110);pts=set(map(tuple,np.argwhere(sk)))
    if len(pts)<20:return None
    nb=lambda p:[(p[0]+a,p[1]+b) for a in(-1,0,1) for b in(-1,0,1) if(a or b)and(p[0]+a,p[1]+b)in pts]
    ends=[p for p in pts if len(nb(p))==1]
    cur=min(ends or pts,key=lambda p:p[0]*1.0+p[1]*(.6 if Y_ in(2,3,7) else -.3 if Y_ in(0,5,6,8,9) else 0))
    path=[cur];seen={cur};lifts=0
    while True:
        best=None
        d=np.array(path[-1])-np.array(path[max(0,len(path)-7)])
        for r in range(1,5):
            c=[(cur[0]+a,cur[1]+b) for a in range(-r,r+1) for b in range(-r,r+1)]
            c=[q for q in c if q in pts and q not in seen]
            if c:
                best=max(c,key=lambda q:(np.dot(np.array(q)-cur,d)/(np.linalg.norm(np.array(q)-cur)*(np.linalg.norm(d)+1e-6)))-.25*np.hypot(q[0]-cur[0],q[1]-cur[1]));break
        if best is None:
            rest=[q for q in pts-seen if min(abs(q[0]-s[0])+abs(q[1]-s[1]) for s in seen)>5]
            if len(rest)<6 or lifts:break
            lifts+=1;best=min(rest,key=lambda q:(len(nb(q))!=1,q[0]))
        for q in nb(cur):
            if len(path)>3 and abs(q[0]-best[0])+abs(q[1]-best[1])<=1:seen.add(q)
        cur=best;path.append(cur);seen.add(cur)
    left=[q for q in pts-seen if min(abs(q[0]-s[0])+abs(q[1]-s[1]) for s in seen)>5]
    return np.array(path,float),lifts,len(left)/len(pts)
def times(img,path):
    p=(path+.5)/4;k=np.ones(7)/7
    q=np.pad(p,((3,3),(0,0)),'edge');p=np.stack([np.convolve(q[:,i],k,'valid') for i in(0,1)],1)
    s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];s/=s[-1]
    g=np.stack(np.mgrid[0:28,0:28],-1)+.5;d=np.linalg.norm(g[:,:,None]-p[None,None],axis=-1)
    return s[d.argmin(-1)],p,s

PICKS = json.loads(open(sys.path[0] + "/picks.json").read())
DRAW = 66
X = np.fromfile(sys.argv[1], np.uint8).reshape(-1, 28, 28)
frames, pens = [], []
for digit, index in enumerate(PICKS):
    img = X[index]
    path = walk(img, digit)[0]
    if digit == 9:
        path = path[::-1]
    if digit == 4:                      # hook first, then the long downstroke
        cut = np.abs(np.diff(path, axis=0)).sum(1).argmax() + 1
        path = np.concatenate([path[cut:], path[:cut]])
    jump = np.abs(np.diff(path, axis=0)).sum(1).argmax() + 1 if digit == 4 else None
    parts = [path] if jump is None else [path[:jump], path[jump:]]
    pts, clock, up = [], [], 0.0
    lengths = [np.hypot(*np.diff(q, axis=0).T).sum() for q in parts]
    gap = .1 if len(parts) > 1 else 0
    for q, n in zip(parts, lengths):
        _, p, s = times(img, q)
        pts.append(p); clock.append(up + s * (1 - gap) * n / sum(lengths)); up = clock[-1][-1] + gap
    p, s = np.concatenate(pts), np.concatenate(clock)
    g = np.stack(np.mgrid[0:28, 0:28], -1) + .5
    when = s[np.linalg.norm(g[:, :, None] - p[None, None], axis=-1).argmin(-1)]
    for f in range(1, DRAW + 1):
        t = f / DRAW
        t = t * t * (3 - 2 * t) * .5 + t * .5
        shown = np.clip((t - when) / .03 + (1 if f == DRAW else 0), 0, 1)
        frames.append(np.round(img * shown).astype(np.uint8))
        pens.append([round(float(np.interp(t, s, p[:, k])), 3) for k in (1, 0)])
        k = np.searchsorted(s, t)
        lifted = 0 < k < len(s) and s[k] - s[k - 1] > .05
        if f == DRAW or lifted: pens[-1] = None
raw = np.stack(frames).tobytes()
said = subprocess.run([sys.argv[2], "--batch", sys.argv[3]], input=raw, capture_output=True, check=True).stdout.split()
feat = np.frombuffer(subprocess.run([sys.argv[4]], input=raw, capture_output=True, check=True).stdout, np.float32).reshape(-1, 22)
out = [dict(px="".join(f"{v:02x}" for v in f.ravel()), pen=pen, says=int(s), x=[round(float(v), 4) for v in x], ink=bool((f > 40).sum() > 3))
       for f, pen, s, x in zip(frames, pens, said, feat)]
final = [int(said[(d + 1) * DRAW - 1]) for d in range(10)]
print("final predictions", final, file=sys.stderr)
for d in range(10): print(d, "".join(s.decode() for s in said[d * DRAW:(d + 1) * DRAW]), file=sys.stderr)
assert final == list(range(10))
print("const DRAW=%d,PROGRAM=%s,FRAMES=%s;" % (DRAW, json.dumps(open(sys.argv[3], "rb").read().hex()), json.dumps(out, separators=(",", ":"))))
