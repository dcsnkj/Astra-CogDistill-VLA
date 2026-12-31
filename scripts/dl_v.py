import os, subprocess, sys, time
os.chdir('data/raw')
todo=[l.strip() for l in open('vid_todo.txt') if l.strip()]
B="https://huggingface.co/datasets/Agent-as-Policy/agent-as-policy-robodojo/resolve/main"
done=0
for i,f in enumerate(todo):
    if os.path.exists(f) and os.path.getsize(f)>1000: continue
    os.makedirs(os.path.dirname(f),exist_ok=True)
    r=subprocess.run(['curl','-sL','--max-time','180','--retry','2','-o',f,B+'/'+f])
    done+=1
    if done%100==0:
        n=sum(1 for r_,d,fs in os.walk('videos') for x in fs if x.endswith('.mp4'))
        print(f'{done} downloaded, total {n}',flush=True)
print('DONE total',sum(1 for r_,d,fs in os.walk('videos') for x in fs if x.endswith('.mp4')),flush=True)
