"""Reconstruct in order. Check the independent per-mesh proofs in parallel."""
import gzip,json,os
from collections import Counter
from multiprocessing import get_context
import verify as v
from mixed445 import certify

def check(task):
    index,corners,word,inner,faces,line=task
    kind,data=json.loads(line)
    assert kind in ('plain','power')
    if kind=='plain':
        cap=v.certify(v.incidence(faces,corners,word,inner),data)
    else:
        cap=certify(([4]*4,list(corners),word,inner,faces),data)
    if not cap<v.ball(v.TARGET):
        raise ArithmeticError((index,cap))
    try: cs=float(cap.mid())
    except Exception:
        try: cs=float(cap)
        except Exception: cs=str(cap)
    return kind,cs,index

def cases(count):
    with gzip.open('scan.jsonl.gz','rt') as stream:
        for cs,ss,inner in v.inventories(16,v.budget*v.SCALE,v.slack):
            count['inventories']+=1
            for prof,corners,word,rim in v.screen(cs,ss,inner):
                count['orders']+=1
                for faces in v.disks(rim,inner):
                    assert list(corners)==[0,4,8,12] and list(prof)==[4]*4
                    count['meshes']+=1
                    yield count['meshes']-1,corners,word,inner,faces,next(stream)
        assert next(stream,None) is None

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    import jointdegree,rimfloor
    v.price.cache_clear()
    assert v.table[4,5,5]==500000 and v.table[4,5,6]==400000
    count=Counter();caps=[]
    n=int(os.environ.get('CIRCLE_WORKERS','3'))
    if n==1:
        for kind,cs,i in map(check,cases(count)):count[kind]+=1;caps.append((cs,i,kind))
    else:
        # Keep census counters in the producer and proof counters in the consumer.
        completed=Counter()
        with get_context('spawn').Pool(n) as pool:
            for kind,cs,i in pool.imap_unordered(check,cases(count),chunksize=2):
                completed[kind]+=1;caps.append((cs,i,kind))
        count.update(completed)
    print(count,flush=True)
    caps.sort(key=lambda t:str(t[0]) if isinstance(t[0],str) else -t[0]);print("CAPS top",caps[:15],flush=True)
    assert count['meshes']==count['power']+count['plain']==16433
    assert (count['inventories'],count['orders'])==(1210, 88620)
    print("Verified T=16",v.TARGET)
