from huggingface_hub import snapshot_download
p=snapshot_download(repo_id="Qwen/Qwen3-VL-4B-Instruct", local_dir="models/Qwen3-VL-4B-Instruct",
                    allow_patterns=["*.json","*.safetensors","*.txt","*.jinja"])
print("done",p)
