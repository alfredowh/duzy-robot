import os,sys,time,statistics as st,struct
from cell_api import Cell
c=Cell(os.environ["CELL_HOST"],os.environ["CELL_TOKEN"])
def stats(a):
    a=sorted(a);return "min %.0f med %.0f p95 %.0f max %.0f ms (n=%d)"%(a[0]*1e3,st.median(a)*1e3,a[min(len(a)-1,int(len(a)*.95+.5)-1 if len(a)>1 else 0)]*1e3,a[-1]*1e3,len(a))
def dims(b):
    i=2
    while i<len(b):
        if b[i]!=0xFF:i+=1;continue
        m=b[i+1]
        if m in(0xC0,0xC1,0xC2):return struct.unpack(">HH",b[i+5:i+9])[::-1]
        i+=2+struct.unpack(">H",b[i+2:i+4])[0]
t=[]
for _ in range(20):
    s=time.perf_counter();c.state();t.append(time.perf_counter()-s);time.sleep(0.1)
print("state",stats(t))
for cam in("cam1","cam2"):
    t=[];sz=[]
    for _ in range(10):
        s=time.perf_counter();b=c.image(cam);t.append(time.perf_counter()-s);sz.append(len(b));time.sleep(0.3)
    print(cam,stats(t),"bytes",min(sz),int(st.mean(sz)),max(sz),"res",dims(b))
