# cfg sweep for pitch match, then full take with the winner
import base64, numpy as np, soundfile as sf, torch, requests, os
try:
    import librosa
except ImportError:
    os.system("pip -q install librosa")
    import librosa
from voxcpm import VoxCPM

SEGS = ["أهلاً بيكم في أول جنية.", "أنا رمضان، والقناة دي بتجرب تكسب فلوس من النت،", "وبتكتب كل رقم بيحصل قدامكم زي ما هو.", "وأي حاجة هتتعمل هنا هتتكتب بالورقة والقلم."]
PROMPT18 = "الشركة عندها صفحة مخصوصة للعرب المصري ومصر مكتوبة فيها بالاسم الأرقام المعلنة لحد سابعة دولار ونصف الساعة ومعظم اللي بيشتغلوا بيعملوا من خمسة لعشر ساعات في الأسبوع والدفع أسبوعي على تحويل بانكي أمريكي أو Paypal أو RTM بس قبل الرقم"
PROMPT10 = "الشركة عندها صفحة مخصوصة للعرب المصري ومصر مكتبة فيها بالاسم الأرقام المعلنة لحد سابعة دولار ونصف الساعة ومعظم اللي بيشتغلوا بيقرأة"
TARGET_F0 = 138.0

def medf0(w, sr):
    y = np.asarray(w, dtype=np.float32).reshape(-1)
    y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    f = librosa.yin(y, fmin=60, fmax=350, sr=16000)
    f = f[np.isfinite(f)]
    return float(np.median(f)) if len(f) else 0.0

u10 = "https://api.github.com/repos/ramadan-ai-army/voice-clone/contents/ref_ramadan_10s.wav"
r = requests.get(u10, headers={"Authorization": "token " + TOK, "Accept": "application/vnd.github.raw"}, timeout=120)
open("/content/ref10.wav", "wb").write(r.content)
ref10 = "/content/ref10.wav"
print("ref10", r.status_code, os.path.getsize(ref10), flush=True)

model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
sr = model.tts_model.sample_rate

VARIANTS = [
    ("cfg20", 2.0, ref, PROMPT18),
    ("cfg15", 1.5, ref, PROMPT18),
    ("cfg12", 1.2, ref, PROMPT18),
    ("cfg15p10", 1.5, ref10, PROMPT10),
]

H2 = {"Authorization": "token " + TOK, "Accept": "application/vnd.github+json"}
BASE = "https://api.github.com/repos/ramadan-ai-army/voice-clone/contents/"

def push(path, name):
    b = base64.b64encode(open(path, "rb").read()).decode()
    u = BASE + name
    r0 = requests.get(u, headers=H2)
    d = {"message": name, "content": b}
    if r0.status_code == 200:
        d["sha"] = r0.json()["sha"]
    print("push", name, requests.put(u, headers=H2, json=d).status_code, flush=True)

results = []
for name, cfg, pref, ptxt in VARIANTS:
    w = model.generate(text=SEGS[1], reference_wav_path=ref, prompt_wav_path=pref,
                       prompt_text=ptxt, cfg_value=cfg, inference_timesteps=10)
    f = medf0(w, sr)
    fn = "test_" + name + ".wav"
    sf.write(fn, w, sr)
    dur = round(len(np.asarray(w).reshape(-1)) / sr, 2)
    results.append((abs(f - TARGET_F0), name, cfg, pref, ptxt, f, dur))
    print("TEST", name, "f0", round(f, 1), "dur", dur, flush=True)
    push(fn, "sweep_" + name + ".wav")
    torch.cuda.empty_cache()

results.sort()
best = results[0]
print("BEST", best[1], "f0", round(best[5], 1), flush=True)
_, bname, bcfg, bpref, bptxt, bf0, _ = best

parts = []
for i, t in enumerate(SEGS):
    w = model.generate(text=t, reference_wav_path=ref, prompt_wav_path=bpref,
                       prompt_text=bptxt, cfg_value=bcfg, inference_timesteps=10)
    print("seg", i, round(len(np.asarray(w).reshape(-1)) / sr, 2), flush=True)
    parts.append(np.asarray(w, dtype=np.float32).reshape(-1))
    torch.cuda.empty_cache()
gap = np.zeros(int(0.35 * sr), dtype=np.float32)
out = parts[0]
for p in parts[1:]:
    out = np.concatenate([out, gap, p])
sf.write("sample4.wav", out, sr)
print("FINAL", bname, "DURATION", round(len(out) / sr, 2), "f0", round(medf0(out, sr), 1), flush=True)
push("sample4.wav", "sample4_out.wav")
