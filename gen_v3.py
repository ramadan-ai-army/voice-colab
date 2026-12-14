# VoxCPM2 natural-pace take: no style prefix (the model speaks parenthetical hints aloud)
import base64, numpy as np, soundfile as sf, torch, requests
from voxcpm import VoxCPM

SEGS = [
 "أهلاً بيكم في أول جنية.",
 "أنا رمضان، والقناة دي بتجرب تكسب فلوس من النت،",
 "وبتكتب كل رقم بيحصل قدامكم زي ما هو.",
 "وأي حاجة هتتعمل هنا هتتكتب بالورقة والقلم.",
]
PROMPT_TEXT = """الشركة عندها صفحة مخصوصة للعرب المصري ومصر مكتوبة فيها بالاسم الأرقام المعلنة لحد سابعة دولار ونصف الساعة ومعظم اللي بيشتغلوا بيعملوا من خمسة لعشر ساعات في الأسبوع والدفع أسبوعي على تحويل بانكي أمريكي أو Paypal أو RTM بس قبل الرقم"""
OUT = "sample3.wav"

model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
sr = model.tts_model.sample_rate
parts = []
for i, t in enumerate(SEGS):
    w = model.generate(text=t, reference_wav_path=ref, prompt_wav_path=ref,
                       prompt_text=PROMPT_TEXT, cfg_value=2.0, inference_timesteps=10)
    print("seg", i, round(len(w) / sr, 2), "s", flush=True)
    parts.append(np.asarray(w, dtype=np.float32).reshape(-1))
    torch.cuda.empty_cache()
gap = np.zeros(int(0.35 * sr), dtype=np.float32)
out = parts[0]
for p in parts[1:]:
    out = np.concatenate([out, gap, p])
sf.write(OUT, out, sr)
print("DURATION", round(len(out) / sr, 2), "s at", sr, flush=True)

BASE = "https://api.github.com/repos/ramadan-ai-army/voice-clone/contents/"
H2 = {"Authorization": f"token {TOK}", "Accept": "application/vnd.github+json"}
u = BASE + "sample3_out.wav"
b = base64.b64encode(open(OUT, "rb").read()).decode()
r0 = requests.get(u, headers=H2)
d = {"message": "sample3 natural pace", "content": b}
if r0.status_code == 200:
    d["sha"] = r0.json()["sha"]
print("upload", requests.put(u, headers=H2, json=d).status_code, flush=True)
