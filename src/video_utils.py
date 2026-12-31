"""Frame extraction via the system ffmpeg (no extra python deps)."""
import json, os, subprocess, tempfile
from PIL import Image

def probe(path):
    out = subprocess.run(['ffprobe','-v','quiet','-print_format','json',
                          '-show_streams', path], capture_output=True, text=True)
    d = json.loads(out.stdout or '{}')
    for s in d.get('streams', []):
        if s.get('codec_type') == 'video':
            return {'width': s['width'], 'height': s['height'],
                    'frames': int(s.get('nb_frames', 0) or 0),
                    'fps': s.get('r_frame_rate')}
    return {}

def frame_at(path, idx, size=None):
    """Return a PIL image for frame `idx` (0-based)."""
    vf = f'select=eq(n\\,{idx})'
    if size:
        vf += f',scale={size[0]}:{size[1]}'
    cmd = ['ffmpeg','-v','quiet','-i',path,'-vf',vf,'-vsync','0',
           '-frames:v','1','-f','image2pipe','-pix_fmt','rgb24','-vcodec','png','-']
    out = subprocess.run(cmd, capture_output=True)
    if not out.stdout:
        return None
    import io
    return Image.open(io.BytesIO(out.stdout)).convert('RGB')

def n_frames(path):
    out = subprocess.run(['ffprobe','-v','error','-select_streams','v:0',
                          '-count_packets','-show_entries','stream=nb_read_packets',
                          '-of','csv=p=0', path], capture_output=True, text=True)
    try:
        return int((out.stdout or '0').strip())
    except Exception:
        return 0
