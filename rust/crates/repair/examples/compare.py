"""Measure against look4 and write Python (left) and Rust (right) pairs for review."""
import sys,os,json
from pathlib import Path
import cv2,numpy as np
cv2.setNumThreads(2)
root=Path(os.environ["WT2DCS_REF"])
def read(path):return json.loads(path.read_text())
def compare(tag):
    here=Path(tag)
    data=read(here/'scene.json')
    did=root/'look4/did'/tag
    expected=read(did.with_suffix('.json'))
    results=[(j,q) for j,q in enumerate(read(here/'results.json')) if q['take']]
    old=expected['repairs']
    if old:sheet=cv2.imread(str(did.with_suffix('.jpg')))
    pictures=[]
    for i in range(max(old,len(results))):
        none=np.zeros((200,600,3),np.uint8)
        left=sheet[i//2*200:i//2*200+200,i%2*600:i%2*600+600] if i<old else none
        right=np.fromfile(here/f'picture{results[i][0]}.rgb','u1').reshape(200,600,3)[...,::-1] if i<len(results) else none
        pictures.append(np.hstack([left,right]))
    counts=np.zeros(6,np.int64)
    for i,((name,w,h),_) in enumerate(data['pics']):
        updates=[j for j,q in results if q['texture']==i]
        new=root/'look4/new'/tag/(name+'.png')
        if not updates and name not in expected['changed']:continue
        start=np.memmap(here/name,dtype='u1',mode='r',shape=(w*h,3))
        target=cv2.imread(str(new)).reshape(-1,3)[:,::-1] if name in expected['changed'] else start
        rgb=start.copy()
        touched=np.zeros(len(start),bool)
        for j in updates:
            a=np.fromfile(here/f'changes{j}.bin',dtype=[('at','u4'),('c','u1',3)])
            touched[a['at']]=True
            rgb[a['at']]=a['c']
        diff=np.any(start!=target,axis=1)
        ours=np.any(start!=rgb,axis=1)
        wrong=np.max(cv2.absdiff(rgb,target),axis=1)>8
        u=diff|ours
        counts+=[diff.sum(),ours.sum(),u.sum(),(wrong&u).sum(),(ours&~diff).sum(),touched.sum()]
    print(tag,old,len(results),*counts,'%.4f'%(100*counts[3]/max(1,counts[2])),flush=True)
    return pictures,counts

pics=[]
total=np.zeros(6,np.int64)
for tag in sys.argv[1:]:
    ps,c=compare(tag)
    pics.extend(ps)
    total+=c
for i in range(0,len(pics),10):
    cv2.imwrite(f'review{i//10}.jpg',cv2.resize(np.vstack(pics[i:i+10]),None,fx=.67,fy=.67,interpolation=cv2.INTER_AREA),[1,94])
print('total',*total,'%.4f'%(100*total[3]/max(1,total[2])))
