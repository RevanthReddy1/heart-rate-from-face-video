# makes the photo, no-pulse and control copies again with the repaired step (remove_rhythm.py) and reads them; the other copies are taken from copies.py. usage: copies2.py slot slots
import copies; from copies import *; from remove_rhythm import rhythm_log, take_out
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); slot, slots = int(sys.argv[1]), int(sys.argv[2]); torch.set_num_threads(1); cv2.setNumThreads(1)
def net(p): m = RhythmFormer(); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)); return m.eval()
nets = {"R36": net(W + "/fs36.pt"), "R27": net(W + "/rf27.pt")}; copies.remove = lambda A, phase: (A.reshape(len(A), 6, 3) - rhythm_log(A.reshape(len(A), 6, 3).astype(np.float32), phase)).reshape(A.shape)      # used inside light()
names = pd.read_csv(H + "/videos.csv").recording.tolist(); os.makedirs(W + "/pred2", exist_ok=True)
for n in names[slot::slots]:
    o = f"{W}/pred2/{n}.npz"
    if os.path.exists(o): continue
    t0 = time.time(); z = np.load(f"{W}/pred/{n}.npz"); r = {k: z[k] for k in z.files if not k.endswith(("_photo", "_nopulse", "_nopulse_1", "_placebo"))}; info = json.loads(str(z["info"]))
    V = np.load(f"{W}/faces/{n}.npy").astype(np.float32); T = len(V); M = np.unpackbits(np.load(f"{W}/faces/{n}_mask.npy"), axis=1, count=SIZE * SIZE).reshape(T, SIZE, SIZE).astype(np.float32); phase, _ = beats(z["ppg"]); mid = T // 2
    rng = np.random.default_rng(1 + sum(map(ord, n))); photo = V[mid][None] * light(V, M, mid, phase)[0] + rng.standard_normal(V.shape, np.float32) * np.array(info["noise"], np.float32)
    C = {"photo": (photo, np.repeat(M[mid][None], T, 0)), "nopulse": (take_out(V, phase), M), "nopulse_1": (take_out(V, phase, (1,)), M), "placebo": (take_out(V, phase * info["factor"]), M)}
    for c, (v, m) in C.items():
        r["rgb_" + c] = face_colour(v, m)
        for k, q in nets.items():
            if not (k == "R27" and c == "nopulse_1"): r[f"{k}_{c}"], r[f"{k}raw_{c}"] = read(q, v, m, (V, M))
    np.savez(o[:-4] + ".tmp.npz", **r); os.rename(o[:-4] + ".tmp.npz", o); print(n, f"{time.time() - t0:.0f} s", flush=True)
