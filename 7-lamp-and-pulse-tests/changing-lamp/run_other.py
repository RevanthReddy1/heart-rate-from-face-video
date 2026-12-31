# the joined model's four waves on whole face videos of another dataset. Any free process takes the next video.
# python run_other.py ubfc|scamps|dlcn [names,separated,by,commas] [--keep]
import sys, os, json, time, glob, io, shutil, warnings; warnings.filterwarnings('ignore'); os.environ.setdefault('OMP_NUM_THREADS', '1')
DS = sys.argv[1]; ONLY = sys.argv[2].split(',') if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else None
V = 'foml_v3/'; SAVE_TO = os.environ.get('SAVE_TO', f'{V}new_model_other_datasets_2026-12-24/{DS}/waves'); TMP = f'/tmp/w/tmp_{DS}'; LOCK = f'/tmp/w/lock_{DS}'
sys.path[:0] = ['/tmp/w', '/tmp/w/fixed', '/tmp/w/dlcn']
for d in (SAVE_TO, TMP, LOCK, TMP + '/steady'): os.makedirs(d, exist_ok=True)
import numpy as np, pandas as pd, cv2, h5py, imageio_ffmpeg, mediapipe as mp, torch, requests
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
sys.argv = ['x', '1', TMP + '/steady']; import steady_masks as sm
import video_to_wave as vw, faces_dlcn as fd
sys.argv = ['x', 'front@1,side@1', 'front', '0']; exec(open('/tmp/w/waves_val.py').read().split('items, done =')[0]); torch.set_num_threads(1); cv2.setNumThreads(1)
SMOOTH, MODEL = 5, '/tmp/w/face_landmarker.task'
def new_landmarker(): return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.VIDEO, num_faces=1))
nb = [''.join(c['source']) for c in json.load(open('/tmp/w/26-prepare-mcd-faces-val.ipynb'))['cells']]; exec(nb[5])
src = open('/tmp/w/run_joined.py').read(); a = src.index('from scipy.ndimage'); exec(src[a:src.index('def get(rel')])      # steady(), the same function
PIC = {}                                                         # the pictures of the video being read: fps and a function that gives them in RGB
def read_video(path, seconds): return PIC['fps'], lambda: (np.ascontiguousarray(f[..., ::-1]) for f in PIC['rgb']())            # for face_video of 26 (BGR, whole video)
def frames(path): yield PIC['fps']; yield from PIC['rgb']()                                                                       # for video_to_wave
vw.frames = frames; mcd_marks = vw.marks
if DS == 'dlcn':
    mcd_outline = outline
    def outline(open_frames, fps):                               # as faces_dlcn.py: brighter picture with a grey border for the face finder only
        x = np.stack([f[..., ::-1] for f in open_frames()]); P, miss = fd.outline(x, MODEL); return P, miss, x.shape[1:3]
    def marks(path):                                             # as video_to_wave.marks, with that picture
        lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path='/tmp/w/fixed/fl.task'), running_mode=vision.RunningMode.VIDEO, num_faces=1)); P = []; miss = 0; nan = np.full((468, 2), np.nan, np.float32)
        for k, f in enumerate(PIC['rgb']()):
            q = nan
            if k % 4 == 0:
                x = fd.for_finder(f); r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=x), int(round(k * 1000 / PIC['fps'])))
                if r.face_landmarks: q = np.array([(p.x * x.shape[1] - fd.BORDER, p.y * x.shape[0] - fd.BORDER) for p in r.face_landmarks[0]], np.float32)[:468]
                else: miss += 1
            P.append(q)
        lm.close(); P = np.stack(P)
        if miss >= (len(P) + 3) // 4: raise RuntimeError('no face')
        return pd.DataFrame(P.reshape(len(P), -1)).interpolate(limit_direction='both').rolling(5, center=True, min_periods=1).mean().to_numpy(np.float32).reshape(P.shape)
    vw.marks = marks
def small(n, fps):
    vw.H, vw.W = PIC['size']; vw.T_OUT = int((n - 1) / fps * 30) + 1; w = vw.waves(None, fps); t = np.arange(n) / fps
    return {a: np.interp(t, np.arange(len(x)) / 30., x.astype(float)).astype(np.float32) for a, x in w.items()}
def get(url, path):
    for k in range(12):
        try:
            with requests.get(url, stream=True, timeout=(30, 120)) as r:
                if r.status_code == 429: time.sleep(int(r.headers.get('retry-after', 15)) + 5 * k); continue
                r.raise_for_status(); size = int(r.headers['Content-Length']) if 'Content-Encoding' not in r.headers and 'Content-Length' in r.headers else None
                with open(path + '.part', 'wb') as f:
                    for b in r.iter_content(1 << 20): f.write(b)
            if size and os.path.getsize(path + '.part') != size: raise RuntimeError('short file')
            os.rename(path + '.part', path); return True
        except Exception as e: print(path, 'retry', repr(e)[:120], flush=True); time.sleep(10 + 10 * k)
    raise RuntimeError('download failed')
def ubfc(n):
    raw = f'/tmp/w/ubfc/raw/{n}.avi'
    if not os.path.exists(raw): get(f'https://huggingface.co/datasets/thachha901/UBFC/resolve/main/UBFC/{n}/vid.avi', raw)
    g = imageio_ffmpeg.read_frames(raw, pix_fmt='rgb24'); m = next(g); g.close(); w, h = m['size']
    def rgb():
        g = imageio_ffmpeg.read_frames(raw, pix_fmt='rgb24', output_params=['-fps_mode', 'passthrough']); next(g)
        for b in g: yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
        g.close()
    return dict(fps=float(m['fps']), rgb=rgb, size=(h, w)), raw
def scamps(n):
    raw = f'/tmp/w/scamps/raw/{n}.mat'
    while not os.path.exists(raw): time.sleep(2)
    with h5py.File(raw, 'r') as f: d = f['RawFrames']; v = np.concatenate([np.clip(np.round(d[..., t:t + 100] * 255), 0, 255).astype(np.uint8).T for t in range(0, d.shape[-1], 100)])
    return dict(fps=30., rgb=lambda: iter(v), size=v.shape[1:3]), raw
def dlcn(n):
    p, v = int(n[6:9]), int(n[-2:]); rel = DL[n]; raw = f'/tmp/w/dlcn/raw/{rel}'
    for _ in range(900):                                         # dlcn/prefetch.py brings them in the same order
        if os.path.exists(raw): break
        time.sleep(2)
    with h5py.File(io.BytesIO(open(raw, 'rb').read()), 'r') as f: x, y = f['imgs'][()], np.asarray(f['bvp'][()]).ravel()
    T = min(len(x), len(y)); T -= T % 10; x = x[:T]; return dict(fps=30., rgb=lambda: iter(x), size=x.shape[1:3]), raw
DL = {f'dlcn_P{int(l[1:].split("_")[0]):03d}_v{int(l.strip()[:-3].split("_")[1]):02d}': l.strip() for l in open('/tmp/w/dlcn/todo.txt') if l.strip()}
SRC = dict(ubfc='rhythmformer_check_ubfc_2026-12-22', dlcn='rhythmformer_check_dlcn_2026-12-23', scamps='rhythmformer_check_scamps_2026-12-23')[DS]
names = pd.read_csv(f'{V}{SRC}/windows.csv.gz', usecols=['recording']).recording.unique().tolist()
if DS == 'scamps': names = [n for n in open('/tmp/w/scamps/s/test_names.txt').read().split() if n in names]
if DS == 'dlcn': names = [names[i] for i in np.random.default_rng(24).permutation(len(names))]
CHECK = set(names[:2] + names[-2:])
def take(n):
    try: os.close(os.open(f'{LOCK}/{n}', os.O_CREAT | os.O_EXCL)); return True
    except FileExistsError: return False
for n in ONLY or names:
    o = f'{SAVE_TO}/{n}.npz'
    if os.path.exists(o) or not take(n): continue
    t0 = time.time(); r = dict(name=n); say = []; q = f'{TMP}/{n}'
    try: P, raw = globals()[DS](n); PIC.clear(); PIC.update(P)
    except Exception as e: print(n, 'FAILED', repr(e)[:200], flush=True); os.remove(f'{LOCK}/{n}'); continue
    t1 = time.time(); fps = PIC['fps']; r['fs'] = fps
    try:
        faces, masks, move, miss, box = face_video(None, 10 ** 9); masks = masks.reshape(len(masks), SIZE, SIZE); T = len(faces); r.update(no_face=miss, T=T)
        np.save(q + '.npy', faces); np.save(q + '_mask.npy', np.packbits(steady(faces, masks, fps).reshape(T, -1), axis=1))
        for a in ('front', 'side'): r['est_' + a] = wave(NETS[a], q + '.npy', fps, T, 1.0)
        if n in CHECK or ONLY: np.save(q + '_mask.npy', np.packbits(masks.reshape(T, -1), axis=1)); r['old_outline'] = wave(NETS['front'], q + '.npy', fps, T, 1.0)
    except Exception as e: say.append('RF ' + repr(e)[:150])
    t2 = time.time()
    try:
        for a, w in small(T, fps).items(): r['est_' + a] = w
    except Exception as e: say.append('small ' + repr(e)[:150])
    r['problem'] = ' | '.join(say); np.savez_compressed(q + '_out.npz', **r); shutil.copyfile(q + '_out.npz', o + '.part'); os.replace(o + '.part', o)
    for f in ([] if '--keep' in sys.argv or os.environ.get('KEEP') else [raw]) + [q + '.npy', q + '_mask.npy', q + '_out.npz']:
        if os.path.exists(f): os.remove(f)
    print(f'{time.strftime("%H:%M:%S")} {n}: read {t1 - t0:.0f} s, RhythmFormer {t2 - t1:.0f} s, small {time.time() - t2:.0f} s, no face {r.get("no_face", 1):.1%} {r["problem"]}', flush=True)
print('no more videos', flush=True)
