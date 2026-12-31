"""Low-priority background download of the remaining view videos."""
import os, subprocess, time
os.chdir('data/raw')
todo=[l.strip() for l in open('vid_todo.txt') if l.strip()]
B="https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-robodojo/resolve/main"
miss=[f for f in todo if not (os.path.exists(f) and os.path.getsize(f)>1000)]
print('missing',len(miss),flush=True)
for i,f in enumerate(miss):
    os.makedirs(os.path.dirname(f),exist_ok=True)
    subprocess.run(['nice','-n','19','curl','-sL','--max-time','180','--limit-rate','2M',
                    '--retry','1','-o',f,B+'/'+f])
    if (i+1)%200==0: print('done',i+1,flush=True)
print('DL_DONE',flush=True)
