"""soil-env-versions (11-29): reads the package versions of the Kaggle image our GPU kernels run in, and the current
revision of the model sources they load by name, for WRITEUP.md section 3.  Nothing is trained; writes versions.json.
Local form (versions of the laptop's packages, no network): python -P kernels/soil-env-versions/run.py smoke
"""
import json, os, platform, sys, urllib.request
from importlib import metadata

SMOKE = 'smoke' in sys.argv
OUT = os.path.join(os.environ.get('SOIL_SCR', 'D:/kaggle/soil/cache/smoke'), 'env_versions') if SMOKE else '/kaggle/working'
os.makedirs(OUT, exist_ok=True)
out = {'where': 'laptop' if SMOKE else 'kaggle', 'python': sys.version.split()[0], 'platform': platform.platform()}
for f in ('/etc/build_date', '/etc/git_commit'):          # written into Kaggle's docker-python image when it is built
    if os.path.exists(f):
        out[f] = open(f).read().strip()[:100]
out['env'] = {k: os.environ[k][:150] for k in ('KAGGLE_KERNEL_RUN_TYPE', 'KAGGLE_DOCKER_IMAGE', 'KAGGLE_CONTAINER_NAME') if k in os.environ}
pk = {}
for p in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'scikit-image', 'pillow', 'torch', 'torchvision', 'transformers', 'huggingface-hub', 'safetensors',
          'opencv-python', 'opencv-python-headless', 'opencv-contrib-python', 'xformers', 'kaggle'):
    try:
        pk[p] = metadata.version(p)
    except Exception:
        pk[p] = None
out['packages'] = pk
try:
    import torch, torchvision
    out['torch'] = dict(version=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                        n_gpu=torch.cuda.device_count() if torch.cuda.is_available() else 0)
    out['resnet_weights'] = {n: getattr(torchvision.models, n + '_Weights').IMAGENET1K_V1.url for n in ('ResNet18', 'ResNet34', 'ResNet50')}
except Exception as e:
    out['torch'] = repr(e)[:200]


def get(url):
    try:
        return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'python-urllib'}), timeout=30).read())
    except Exception as e:
        return {'error': repr(e)[:200]}


if not SMOKE:   # public metadata of the two sources the kernels load by name (no download of code or weights)
    g = get('https://api.github.com/repos/facebookresearch/dinov2/commits/main')
    out['dinov2_main'] = g if 'error' in g else dict(sha=g.get('sha'), date=((g.get('commit') or {}).get('committer') or {}).get('date'))
    h = get('https://huggingface.co/api/models/facebook/sam-vit-huge')
    out['sam_vit_huge'] = h if 'error' in h else dict(sha=h.get('sha'), lastModified=h.get('lastModified'))
json.dump(out, open(os.path.join(OUT, 'versions.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
