import os,json
from huggingface_hub import snapshot_download
p=snapshot_download(repo_id="Qwen/Qwen3.5-4B", local_dir="models/Qwen3.5-4B",
                    allow_patterns=["*.json","*.safetensors","*.txt","*.jinja"])
print("done",p)
print(sorted(os.listdir(p)))
