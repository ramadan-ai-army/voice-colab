# self-contained: cfg sweep for pitch match, then the full take with the winner
import base64, os, numpy as np, soundfile as sf, torch, requests
try:
    import librosa
except ImportError:
    os.system("pip -q install librosa")
    import librosa
import sys, types
try:
    import wetext  # noqa
except ImportError:
    _w = types.ModuleType("wetext")
    class _N:
        def __init__(self, *a, **k):
            pass
        def normalize(self, s, *a, **k):
            return s
    _w.Normalizer = _N
    sys.modules["wetext"] = _w
from voxcpm import VoxCPM

TOK = os.environ["GH_TOK"]
SEGS = ["أهلاً بيكم في أول جنية.", "أنا رمضان، والقناة دي بتجرب تكسب فلوس من النت،", "وبتكتب كل رقم بيحصل قدامكم زي ما هو.", "وأي حاجة هتتعمل هنا هتتكتب بالورقة والقلم."]
PROMPT18 = "الشركة عندها صفحة مخصوصة للعرب المصري ومصر مكتوبة فيها بالاسم الأرقام المعلنة لحد سابعة دولار ونصف الساعة ومعظم اللي بيشتغلوا بيعملوا من خمسة لعشر ساعات في الأسبوع والدفع أسبوعي على تحويل بانكي أمريكي أو Paypal أو RTM بس قبل الرقم"
PROMPT10 = "الشركة عندها صفحة مخصوصة للعرب المصري ومصر مكتبة فيها بالاسم الأرقام المعلنة لحد سابعة دولار ونصف الساعة ومعظم اللي بيشتغلوا بيقرأة"
TARGET_F0 = 138.0
BASE = "https://api.github.com/repos/ramadan-ai-army/voice-clone/contents/"
H = {"Authorization": "token " + TOK, "Accept": "application/vnd.github.raw"}
HJ = {"Authorization": "token " + TOK, "Accept": "application/vnd.github+json"}

def fetch(name, dest):
    r = requests.get(BASE + name, headers=H, timeout=180)
    open(dest, "wb").write(r.content)
    print("fetch", name, r.status_code, os.path.getsize(dest), flush=True)
    return dest

def push(path, name):
    b = base64.b64encode(open(path, "rb").read()).decode()
    u = BASE + name
    r0 = requests.get(u, headers=HJ)
    d = {"message": name, "content": b}
    if r0.status_code == 200:
        d["sha"] = r0.json()["sha"]
    print("push", name, requests.put(u, headers=HJ, json=d).status_code, flush=True)

def medf0(w, sr):
    y = np.asarray(w, dtype=np.float32).reshape(-1)
    y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    f = librosa.yin(y, fmin=60, fmax=350, sr=16000)
    f = f[np.isfinite(f)]
    return float(np.median(f)) if len(f) else 0.0

ref = fetch("ref_ramadan_18s.wav", "/content/ref18.wav")
ref10 = fetch("ref_ramadan_10s.wav", "/content/ref10.wav")

model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
sr = model.tts_model.sample_rate


ref = fetch("ref_ramadan_18s.wav", "/content/ref18.wav")

model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
sr = model.tts_model.sample_rate

CFG = 1.5
parts = []
for i, t in enumerate(SEGS):
    w = model.generate(text=t, reference_wav_path=ref, prompt_wav_path=ref,
                       prompt_text=PROMPT18, cfg_value=CFG, inference_timesteps=10)
    print("seg", i, round(len(np.asarray(w).reshape(-1)) / sr, 2), flush=True)
    parts.append(np.asarray(w, dtype=np.float32).reshape(-1))
    torch.cuda.empty_cache()
gap = np.zeros(int(0.35 * sr), dtype=np.float32)
out = parts[0]
for p in parts[1:]:
    out = np.concatenate([out, gap, p])
sf.write("sample5.wav", out, sr)
print("FINAL cfg", CFG, "DURATION", round(len(out) / sr, 2), "f0", round(medf0(out, sr), 1), flush=True)
push("sample5.wav", "sample5_out.wav")
print("ALLDONE", flush=True)
