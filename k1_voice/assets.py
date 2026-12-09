"""Fetch versioned local assets without storing weights or meshes in Git."""
import hashlib
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
ROBOT = ROOT / '.assets/ai_sapiens'
ROBOT_URL = 'https://github.com/ROBOTIS-GIT/ai_sapiens.git'
ROBOT_REVISION = '0f1ca21e657c27aacd8a84d9ad3f1c7284c1aa03'
SCENE_DIR = 'ai_sapiens_description/mujoco/k1_rev2'
MESH_DIR = 'ai_sapiens_description/meshes/k1_rev2'
POLICY_DIR = 'ai_sapiens_sim2real/assets/k1/locomotion/velocity/walk_default'
SCENE = ROBOT / SCENE_DIR / 'scene.xml'
POLICY = ROBOT / POLICY_DIR
PD = Path(__file__).with_name('sim') / 'k1-rev2-hop-pd.yaml'
SHA256 = {
    SCENE:'b323c5b9d80a8d416da34c4aff083f61a96d34c66365c6a9c6d34b733f9450a3',
    SCENE.with_name('k1.xml'):'2baf63f7bf113b09719707e5e22ccb125a3cd272758e256524d535a2a0133462',
    POLICY/'exported/policy.onnx':'be72f4c1ecc00a48be79a4dfbd80c50743b2bb25ebbb1342539235fe29e71c34',
    POLICY/'params/sim2real.yaml':'f3c5bf714425040578d0cba9c7a47515ef5602f60605728ea132800729594df7',
    PD:'d354c6b8d86ceee2bd27a28d14b4944d39c10fb591ddfd3f6cda668f070f4a3c',
}
MODELS = {
    'mlx': ('mlx-community/whisper-large-v3-turbo', 'a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb',
            'weights.safetensors','951ed3fc1203e6a62467abb2144a96ce7eafca8fa77e3704fdb8635ff3e7f8a6',
            ('weights.safetensors','config.json')),
    'faster': ('Systran/faster-whisper-small','536b0662742c02347bc0e980a01041f333bce120',
               'model.bin','3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671',
               ('model.bin','config.json','vocabulary.txt','tokenizer.json')),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require_robot():
    for path, expected in SHA256.items():
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'Asset missing or modified: {path.relative_to(ROOT)}. Run python -m k1_voice setup.')


def fetch_robot():
    ROBOT.mkdir(parents=True, exist_ok=True)
    def git(*args):
        return subprocess.run(['git', '-C', str(ROBOT), *args], check=True,
                              env=dict(os.environ, GIT_TERMINAL_PROMPT='0'))
    if not (ROBOT/'.git').exists():
        if any(ROBOT.iterdir()):
            raise ValueError('Robot asset path is nonempty. Move it before setup.')
        git('init', '-q')
    if all(path.is_file() and sha256(path) == h for path,h in SHA256.items()):
        return
    status = subprocess.check_output(['git','-C',str(ROBOT),'status','--porcelain'],text=True)
    if status:
        raise ValueError('Robot asset checkout contains changes. Move it before setup.')
    remotes = subprocess.check_output(['git','-C',str(ROBOT),'remote'],text=True).split()
    if 'origin' not in remotes:
        git('remote','add','origin',ROBOT_URL)
    elif subprocess.check_output(['git','-C',str(ROBOT),'remote','get-url','origin'],text=True).strip() != ROBOT_URL:
        raise ValueError('Robot asset checkout points to an unexpected remote.')
    git('config','remote.origin.promisor','true')
    git('config','remote.origin.partialclonefilter','blob:none')
    git('fetch','--depth=1','--no-tags','--filter=blob:none','origin',ROBOT_REVISION)
    git('sparse-checkout','set','--cone',SCENE_DIR,MESH_DIR,POLICY_DIR)
    git('checkout','--detach',ROBOT_REVISION)
    require_robot()


def model_path(backend):
    return ROOT / '.models' / backend


def require_model(backend, folder):
    """Validate the files declared for a pinned ASR snapshot."""
    _, _, weights, expected, files = MODELS[backend]
    missing = [name for name in files if not (folder / name).is_file()]
    if missing:
        names = ', '.join(missing)
        raise ValueError(
            f'Incomplete {backend} snapshot ({names}). '
            f'Move any incomplete local model aside before running python -m k1_voice setup --asr {backend}.'
        )
    if sha256(folder / weights) != expected:
        raise ValueError(f'Unexpected {backend} weights checksum. Restore the pinned model before continuing.')


def fetch_model(backend):
    from huggingface_hub import snapshot_download
    repo, revision, _, _, files = MODELS[backend]
    folder = model_path(backend)
    if folder.exists() or folder.is_symlink():
        require_model(backend, folder)
        return
    source = Path(snapshot_download(repo, revision=revision, token=False, allow_patterns=files))
    require_model(backend, source)
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.symlink_to(source.resolve(), target_is_directory=True)
