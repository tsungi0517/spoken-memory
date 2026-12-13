"""Build the Spoken Memory Colab notebooks from the cell sources below.

usage: python tools/build_nb.py <full.ipynb> [<web.ipynb>]
  full：逐步執行版（每步印出中間結果，最後也有網頁）
  web ：網頁版（「全部執行」後直接開網頁，不需要逐格操作）
"""
import json, sys

# 每次改動都要升版本：改這兩行，並用新檔名重建。README.md 的版本表也要加一行。
# 各格裡的 @@VER@@／@@DATE@@ 會自動換成下面的值；標題裡的 @@N@@ 會依各筆記本實際包含的步驟自動編號，@@P@@＝目前步驟號。
VER = "v2.17.2"
DATE = "2026-12-14"
REPO_URL = "https://github.com/tsungi0517/spoken-memory"   # 推上 GitHub 後填實際網址

RAW = []   # (cell_type, source, only)；only=None 兩份都放，"full"／"web" 只放其中一份
def md(s, only=None): RAW.append(("markdown", s.strip(chr(10)), only))
def code(s, only=None): RAW.append(("code", s.strip(chr(10)), only))

md(r'''
# Spoken Memory @@VER@@（@@DATE@@）｜逐步執行版

**流程：** 一段台語錄音 → **Breeze ASR 26** 辨識 → **Qwen3 4B** 依話題切成一個或多個故事、每個故事先列事實再寫草稿，並寫一句照片場景描述 → **Qwen3-VL-Embedding-2B** 從照片庫挑出每個故事最相近的幾張（CV 部分）→ **最後**由家人對照原音校對文字、選照片 → 匯出可列印 HTML／ZIP。

**這是逐步執行版：** 每一步的中間結果都印出來，方便檢查和除錯；最後一步一樣有網頁介面。只想用網頁操作的話，請改用同版本的 `Spoken_Memory_@@VER@@_Web.ipynb`。

**操作：**
1. Colab →「執行階段」→「變更執行階段類型」→ GPU（T4 即可）。
2. 從第 1 步往下執行。安裝套件那一步第一次跑完會**自動重新啟動工作階段**（可能出現「工作階段已重新啟動」或「當機」的提示，是正常的），之後再從第 1 步往下跑即可，不會重裝。

**模型來源：** [MediaTek-Research/Breeze-ASR-26](https://huggingface.co/MediaTek-Research/Breeze-ASR-26)（CTranslate2 版 [paulpengtw/faster-whisper-Breeze-ASR-26](https://huggingface.co/paulpengtw/faster-whisper-Breeze-ASR-26)）、[Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)、[Qwen/Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B)（官方 helper：[QwenLM/Qwen3-VL-Embedding](https://github.com/QwenLM/Qwen3-VL-Embedding)）。

**測試狀態：** 逐步流程在 v2～v2.2、網頁在 v2.4～v2.7 已於 Colab T4 跑通；版本紀錄見專題資料夾的 `README.md`。

**授權與隱私：** 測試音檔與照片僅限授權範圍內使用；正式使用長者錄音前先取得同意，並讓當事人確認整理結果。網頁的公開連結任何拿到網址的人都能開，不要外流。
''', only="full")

md(r'''
# Spoken Memory @@VER@@（@@DATE@@）｜網頁版

把長輩的台語錄音整理成可以保存的故事：**Breeze ASR 26** 辨識 → **Qwen3 4B** 依話題切成故事、寫草稿 → **Qwen3-VL-Embedding-2B** 從照片庫推薦配圖 → 家人在網頁上對照原音校對、選照片 → 匯出可列印的頁面。

## 怎麼用（不用逐格操作）

1. Colab →「執行階段」→「變更執行階段類型」→ **T4 GPU**。
2. 「執行階段」→「**全部執行**」。第一次會安裝套件，裝完會**自動重新啟動工作階段**（可能出現「工作階段已重新啟動」或「當機」的提示，是正常的）。
3. 重新連上後，**再按一次「全部執行」**。這次會下載模型（約 3～5 分鐘），最後一格會出現 `https://xxxx.gradio.live` 的網址，點開就是操作網頁。
4. 在網頁上：上傳照片庫 ZIP → 錄音或上傳音檔 → 開始整理 → 校對、選照片 → 匯出。

最後一格會一直顯示「執行中」，這是網頁伺服器在跑，不是當掉。網址每次啟動都不同，有效期限以最後一格印出的訊息為準，Colab 斷線就會失效；重跑最後一格會產生新網址。

**授權與隱私：** 正式使用長者錄音前先取得同意，並讓當事人確認整理結果。公開網址任何拿到的人都能開，不要外流。
''', only="web")

md("## @@N@@. 確認 GPU")
code(r'''
import subprocess
# 這裡不 import torch：安裝前沒載入任何要升級的套件，裝完就不必重新啟動（v2.17）
NOTEBOOK_VERSION = "@@VER@@ (@@DATE@@)"   # 版本紀錄見 README.md
NOTEBOOK_TAG = "@@VER@@"
print("筆記本版本：", NOTEBOOK_VERSION)
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True)
if gpu.returncode == 0 and gpu.stdout.strip():
    print("GPU：", gpu.stdout.strip())
else:
    print("目前是 CPU 環境。請改用 GPU 執行階段；Qwen3 4-bit 與照片嵌入都需要 NVIDIA GPU。")
''')

md(r'''
## @@N@@. 安裝套件（第一次會自動重新啟動）

沿用已在 Colab 跑通的版本組合，加上照片配對需要的 `qwen-vl-utils`、網頁介面需要的 `gradio`，並下載官方 Qwen3-VL-Embedding helper 程式。**不要另外安裝或降版 torch**，用 Colab 內建版本即可。

第一次執行會安裝，裝完**自動重新啟動工作階段**（bitsandbytes 需要重新啟動才能正常載入）。重新連上後再從頭執行，這格會偵測到已安裝而直接略過。
''')
code(r'''
import os, sys, subprocess, time
from pathlib import Path

DEPS_MARK = Path("/content/.spoken_memory_deps_v2")   # 套件組合改變時換個名字，就會強制重裝
UPGRADED = ("torch", "transformers", "huggingface_hub", "av", "bitsandbytes", "accelerate", "gradio")
if DEPS_MARK.exists():
    print("✅ 套件已安裝，略過安裝。")
else:
    # 安裝前已經載入過要升級的套件，才需要重新啟動；乾淨的工作階段直接往下跑（v2.17）
    preloaded = [m for m in UPGRADED if m in sys.modules]
    print("安裝套件中（約 1～2 分鐘）…")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                    "huggingface-hub>=1.32,<2", "transformers==5.22.2",
                    "faster-whisper", "av==17.1.0", "accelerate", "bitsandbytes", "opencc-python-reimplemented", "jedi",
                    "nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*",
                    "qwen-vl-utils>=0.0.14", "gradio"], check=True)
    if not Path("/content/Qwen3-VL-Embedding").exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1",
                        "https://github.com/QwenLM/Qwen3-VL-Embedding.git", "/content/Qwen3-VL-Embedding"], check=True)
    DEPS_MARK.touch()
    if not preloaded:
        print("✅ 安裝完成，不用重新啟動，繼續往下執行。")
    else:
        print("✅ 安裝完成。安裝前已載入", preloaded, "，工作階段即將自動重新啟動（可能出現「當機」的提示，是正常的）。")
        print("👉 重新連上後，請再執行一次（網頁版：再按一次「執行階段 → 全部執行」）。")
        time.sleep(2)
        os.kill(os.getpid(), 9)
''')

md("### @@P@@.1 確認套件")
code(r'''
from pathlib import Path
import transformers, huggingface_hub, av
from faster_whisper import WhisperModel
import qwen_vl_utils
import nvidia.cublas, nvidia.cudnn
try:
    import bitsandbytes as bnb
    import bitsandbytes.functional  # 安裝後沒重啟時，這行會失敗
    print("bitsandbytes:", bnb.__version__)
except Exception as e:
    print("⚠️ bitsandbytes 無法正常載入：", repr(e))
    print("   請先「執行階段 → 重新啟動工作階段」再從頭執行（不會重裝）。仍失敗時，載入 Qwen3 時會自動改用不量化的 float16。")

CUBLAS_LIB_DIR = Path(next(iter(nvidia.cublas.__path__))) / "lib"
CUDNN_LIB_DIR  = Path(next(iter(nvidia.cudnn.__path__))) / "lib"
assert av.__version__.split(".")[0] == "17", "PyAV 版本不符，請重跑安裝格並重啟"
for path in (CUBLAS_LIB_DIR / "libcublas.so.12", CUDNN_LIB_DIR / "libcudnn.so.9"):
    if not path.exists():
        raise FileNotFoundError(f"缺少 CUDA 函式庫：{path}；請刪除 /content/.spoken_memory_deps_v2 後重新執行安裝那一格")

EMBED_REPO = Path("/content/Qwen3-VL-Embedding")
EMBED_HELPER = next(EMBED_REPO.glob("**/qwen3_vl_embedding.py"), None)
if EMBED_HELPER is None:
    raise FileNotFoundError("找不到 qwen3_vl_embedding.py，請刪除 /content/.spoken_memory_deps_v2 後重新執行安裝那一格")

import gradio
print("Transformers:", transformers.__version__)
print("Hugging Face Hub:", huggingface_hub.__version__)
print("PyAV:", av.__version__)
print("Gradio:", gradio.__version__)
print("Qwen3-VL-Embedding helper:", EMBED_HELPER)
print("faster-whisper import: OK")
%pip check
''')

md(r'''
## @@N@@. 設定

- `CONTENT_MODE`：`"life_story"`＝長者口述回憶（預設）；`"reading"`＝文章朗讀測試（舊測試音檔「洗衣服＋筍包」兩篇朗讀用這個）。網頁上可以另外切換。
- `DRAFT_METHOD`：`"facts_first"`＝先列事實再寫（預設）；`"direct"`＝直接從逐字稿寫。
- `TOP_K`：每個故事推薦幾張照片（網頁上可調 3～8）。
- `PHOTO_SOURCE`：`"upload_zip"`＝執行時上傳一個照片 ZIP；`"drive"`＝讀 Google 雲端硬碟資料夾 `PHOTO_DRIVE_DIR`。網頁上也可以直接上傳照片庫 ZIP。
- `USE_VAD`：開啟後會略過無聲段，減少結尾幻聽；若發現句子被截掉，改成 `False` 再試。
''', only="full")
code(r'''
UI_ONLY = False                  # 逐步執行版固定 False；只想用網頁請改用 _Web 筆記本
CONTENT_MODE = "life_story"      # "life_story"（長者口述，預設）或 "reading"（文章朗讀測試）
DRAFT_METHOD = "facts_first"     # "facts_first" 或 "direct"
MAX_TEST_SECONDS = None          # None=全段；300=只測前 5 分鐘（只影響第 4 步）
USE_VAD = True
TOP_K = 3
PHOTO_SOURCE = "upload_zip"      # "upload_zip" 或 "drive"
PHOTO_DRIVE_DIR = "/content/drive/MyDrive/CV_Final_Project/photos"
MAX_STORIES_UI = 6               # 網頁最多顯示幾個故事；超過的併入最後一個
SHARE_LINK = True                # 網頁是否產生公開連結（每次啟動網址不同）

assert CONTENT_MODE in ("life_story", "reading")
assert DRAFT_METHOD in ("facts_first", "direct")
assert PHOTO_SOURCE in ("upload_zip", "drive")

from pathlib import Path
WORK_ROOT = Path("/content")

# 選用：在 Colab 左側「金鑰」加入 HF_TOKEN，可避免 Hugging Face 未登入的限速警告
import os
try:
    from google.colab import userdata
    os.environ.setdefault("HF_TOKEN", userdata.get("HF_TOKEN"))
    print("已讀取 HF_TOKEN")
except Exception:
    print("未設定 HF_TOKEN（可略過，只是下載可能較慢）")
''', only="full")

md(r'''
## @@N@@. 設定

這些都是網頁打開時的預設值，網頁上可以再改。通常不用動。
''', only="web")
code(r'''
UI_ONLY = True                   # 網頁版：模型載入後直接開網頁
CONTENT_MODE = "life_story"      # 網頁預設的內容類型："life_story"＝長者口述回憶；"reading"＝文章朗讀測試
DRAFT_METHOD = "facts_first"     # 網頁預設的草稿寫法："facts_first"＝先列事實再寫；"direct"＝直接寫
TOP_K = 3                        # 網頁預設每個故事推薦幾張照片（網頁上可調 3～8）
USE_VAD = True                   # 辨識時略過無聲段；句子被截掉時改 False
MAX_STORIES_UI = 6               # 網頁最多顯示幾個故事；超過的併入最後一個
SHARE_LINK = True                # 產生公開網址（每次啟動網址不同）
PHOTO_SOURCE = "upload_zip"      # 沒設 PHOTO_LIBRARY_URL 時，照片庫在網頁上上傳
MAX_TEST_SECONDS = None

# 一鍵跑完（v2.17）：照片庫從 GitHub 下載；雲端硬碟 DRIVE_DIR/audio/ 裡的錄音全部自動跑一次，
# 結果 ZIP 存到 DRIVE_DIR/results/，之後照常開網頁。預設關閉（v2.17.1），要批次測試再把 AUTO_RUN 改 True。
PHOTO_LIBRARY_URL = "@@REPO_URL@@/raw/main/photo_library/photos_200_v4.zip"   # None＝在網頁上傳
DRIVE_DIR = "/content/drive/MyDrive/Spoken_Memory"   # 掛載雲端硬碟時會跳出授權視窗
AUTO_RUN = False

from pathlib import Path
WORK_ROOT = Path("/content")

import os
try:
    from google.colab import userdata
    os.environ.setdefault("HF_TOKEN", userdata.get("HF_TOKEN"))
    print("已讀取 HF_TOKEN")
except Exception:
    print("未設定 HF_TOKEN（可略過，只是下載可能較慢）")
''', only="web")

md(r'''
## @@N@@. 上傳台語錄音並播放

執行後會出現「選擇檔案」，選一段 `.mp3`／`.wav`／`.m4a`。
''', only="full")
code(r'''
from pathlib import Path
import subprocess

def upload_audio():
    from google.colab import files
    uploaded = files.upload()
    if len(uploaded) != 1:
        raise RuntimeError("請一次只上傳一個 MP3/WAV/M4A 音檔")
    original = Path(next(iter(uploaded))).resolve()
    if original.suffix.lower() not in {".mp3", ".wav", ".m4a"}:
        raise ValueError(f"不支援的音檔格式：{original.suffix}")
    path = original
    if MAX_TEST_SECONDS is not None:
        clipped = WORK_ROOT / "spoken_memory_test_clip.wav"
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-i", str(original),
                        "-t", str(MAX_TEST_SECONDS), "-ar", "16000", "-ac", "1", str(clipped)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        path = clipped
        print(f"只取前 {MAX_TEST_SECONDS:g} 秒測試；原始音檔未變更。")
    return original, path

if UI_ONLY:
    print("網頁模式：錄音請在網頁上傳。")
else:
    from IPython.display import Audio, display
    original_audio_path, audio_path = upload_audio()
    print("原始音檔：", original_audio_path.name)
    print("處理模式：", "長者口述故事" if CONTENT_MODE == "life_story" else "文章朗讀測試")
    display(Audio(filename=str(audio_path)))
''', only="full")

md(r'''
## @@N@@. Breeze ASR 26 辨識

在獨立子程序執行（避免 `libcublas.so.12` 問題）。開 VAD、過濾結尾短重複片段、`s2tw` 只轉字形。這格定義 `transcribe()`，網頁也用同一個函式。
''')
code(r'''
import os, re, sys, json, subprocess, time, contextlib
import torch, av
from pathlib import Path
from opencc import OpenCC

# 各步驟耗時（秒），匯出時存進 stories.json 的 "timings"（v2.16）
TIMINGS = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}

@contextlib.contextmanager
def timed(key):
    t = time.perf_counter()
    try:
        yield
    finally:
        TIMINGS[key] = round(time.perf_counter() - t, 1)

asr_script = r"""
import argparse, ctypes, json
from pathlib import Path
from faster_whisper import WhisperModel

parser = argparse.ArgumentParser()
parser.add_argument("--audio", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--device", choices=["cuda", "cpu"], required=True)
parser.add_argument("--compute_type", required=True)
parser.add_argument("--vad", choices=["on", "off"], required=True)
args = parser.parse_args()

if args.device == "cuda":
    ctypes.CDLL("libcublas.so.12")
    ctypes.CDLL("libcudnn.so.9")

asr_model = WhisperModel("paulpengtw/faster-whisper-Breeze-ASR-26",
                         device=args.device, compute_type=args.compute_type)
use_vad = args.vad == "on"

def run(word_ts):
    gen, info = asr_model.transcribe(
        args.audio, language="zh", task="transcribe", beam_size=5,
        vad_filter=use_vad,
        vad_parameters={"min_silence_duration_ms": 700, "speech_pad_ms": 300} if use_vad else None,
        condition_on_previous_text=False,
        word_timestamps=word_ts,      # 逐字時間：用來找出講話中的停頓（常是換話題的地方）
    )
    out = []
    for s in gen:
        if not s.text.strip():
            continue
        d = {"start": float(s.start), "end": float(s.end), "text": s.text.strip()}
        if word_ts and s.words:
            d["words"] = [{"start": float(w.start), "end": float(w.end), "word": w.word} for w in s.words]
        out.append(d)
    return out

try:
    segments = run(True)
except Exception as e:                # 逐字時間失敗就退回一般辨識，不影響後面流程
    print("逐字時間失敗，改用一般辨識：", repr(e)[:200], flush=True)
    segments = run(False)
Path(args.output).write_text(json.dumps({"segments": segments}, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"辨識完成：{len(segments)} 個語音片段（{'含' if any('words' in s for s in segments) else '無'}逐字時間）", flush=True)
"""

work_dir = WORK_ROOT / "spoken_memory_work"; work_dir.mkdir(parents=True, exist_ok=True)
asr_script_path = work_dir / "run_breeze_asr.py"; asr_script_path.write_text(asr_script, encoding="utf-8")
cc = OpenCC("s2tw")

# Whisper 在音檔結尾常補出影片片尾語（訓練資料多是影片字幕），跟錄音內容無關
OUTRO = re.compile(r"(謝謝|谢谢|感謝|感谢)(大家|各位|您)?的?(收看|觀看|观看|收聽|收听|聆聽|聆听)"
                   r"|訂閱|订阅|按讚|点赞|點贊|字幕(由|提供|製作|制作)|下(期|集|次)再(見|见)")

def drop_tail_echo(segments, max_chars=8):
    """移除結尾的 Whisper 幻聽片段（只看最後幾段）：
    - 很短、且字都在前文出現過（重複前文）；
    - 片段長度幾乎是 0 秒的短句（音檔已結束還吐字；v2.8「好啊 好啊…」、v2.10「阿彌陀佛…」、v2.11「好啊」都是 0 秒）；
    - 影片片尾語（「謝謝大家收看」「請訂閱」這類）。
    片尾語不一定是最後一段（v2.13 實跑：「謝謝大家收看」後面還有一段約 0.5 秒的「好啊」，逐段往前檢查會在「好啊」停住），
    所以先看最後 3 段：有片尾語、而且它後面只剩很短的片段，就從片尾語開始整段切掉。"""
    def plain_tail(s):
        return re.sub(r"[\s.…，。、！？!?,]", "", s["text"])
    segs = list(segments)
    for k in range(max(1, len(segs) - 3), len(segs)):
        t = plain_tail(segs[k])
        if len(t) <= 16 and OUTRO.search(t) and all(len(plain_tail(s)) <= max_chars for s in segs[k + 1:]):
            print("移除疑似結尾幻聽片段：", " / ".join(s["text"] for s in segs[k:]))
            segs = segs[:k]
            break
    while len(segs) > 1:
        raw = segs[-1]["text"]
        tail = re.sub(r"[\s.…，。、！？!?,]", "", raw)
        before = "".join(s["text"] for s in segs[:-1])
        # 重複前文只看 1.5 秒內的短片段（v2.8 結尾「去船隊那裡撿垃圾」是 5 秒的真話，字剛好都在前文出現過）
        echo = (len(tail) <= max_chars and all(ch in before for ch in tail)
                and segs[-1]["end"] - segs[-1]["start"] <= 1.5)
        zero = len(tail) <= max_chars and segs[-1]["end"] - segs[-1]["start"] < 0.3
        outro = len(tail) <= 16 and bool(OUTRO.search(tail))
        if not (echo or zero or outro):
            break
        print("移除疑似結尾幻聽片段：", raw)
        segs.pop()
    return segs

def collapse_repeats(text, min_times=3):
    """同一個詞組連續重複 min_times 次以上（Whisper 常在背景雜音處幻聽），只留一次。
    例：「要塑膠袋嗎 塑膠袋 要塑膠袋嗎 塑膠袋 要塑膠袋嗎 塑膠袋」→「要塑膠袋嗎 塑膠袋」；重複 2 次的正常說話不動。"""
    toks = text.split()
    for k in range(1, 5):                      # 以 1～4 個詞為一組
        i, out = 0, []
        while i < len(toks):
            unit, n = toks[i:i + k], 1
            while len(unit) == k and toks[i + n * k:i + (n + 1) * k] == unit:
                n += 1
            if len(unit) == k and n >= min_times:
                out += unit; i += n * k
            else:
                out.append(toks[i]); i += 1
        toks = out
    # 近似重複：連續 min_times 個以上的短詞組（≤6 字）都含同一段 3 字以上的字串，且那段字至少佔每個詞組一半
    # （「要買塑膠袋嗎 塑膠袋 要塑膠袋嗎」）→ 只留第一個。「落網的時候 或是釣餌的時候」這類正常列舉不會被動到。
    def grams(t):
        return {t[j:j + 3] for j in range(len(t) - 2)}
    def close(t, common):
        return len(t) <= 6 and bool(common & grams(t)) and 3 / len(t) >= 0.5
    i, out = 0, []
    while i < len(toks):
        common, j = grams(toks[i]), i + 1
        while j < len(toks) and close(toks[j], common):
            common &= grams(toks[j]); j += 1
        if close(toks[i], common or grams(toks[i])) and j - i >= min_times:
            out.append(toks[i]); i = j
        else:
            out.append(toks[i]); i += 1
    text = " ".join(out)
    return re.sub(r"(.{2,12}?)\1{%d,}" % (min_times - 1), r"\1", text)   # 沒有空白的「塑膠袋塑膠袋塑膠袋」

PAUSE_SPLIT = 1.0   # 片段內停頓超過這麼多秒就切開，讓故事分界能落在停頓上

def split_at_pauses(segments, gap=PAUSE_SPLIT):
    """有逐字時間時：在片段內的長停頓處把片段切開；並替每個片段記下「前面停頓了幾秒」。"""
    out = []
    for s in segments:
        words = s.get("words") or []
        if not words:
            out.append({k: v for k, v in s.items() if k != "words"})
            continue
        cur = [words[0]]
        for w in words[1:]:
            if w["start"] - cur[-1]["end"] >= gap:
                out.append({"start": cur[0]["start"], "end": cur[-1]["end"], "text": "".join(x["word"] for x in cur).strip()})
                cur = []
            cur.append(w)
        out.append({"start": cur[0]["start"], "end": cur[-1]["end"], "text": "".join(x["word"] for x in cur).strip()})
    out = [s for s in out if s["text"]]
    for k, s in enumerate(out):
        s["pause_before"] = round(s["start"] - out[k - 1]["end"], 2) if k else 0.0
    return out

def seg_bigrams(text):
    t = re.sub(r"[^㐀-鿿]", "", text)
    return {t[j:j + 2] for j in range(len(t) - 1)}

def clean_repeats(segments):
    """片段內的連續重複壓成一次；前後片段文字幾乎一樣（兩字組合重疊 ≥80%）時只留第一個。
    （v2.8 用停頓切片段後，「要買塑膠袋嗎 塑膠袋」被分在兩個片段，片段內的過濾就擋不到。）"""
    segs = []
    for s in segments:
        t = collapse_repeats(s["text"])
        if t != s["text"]:
            print("壓掉疑似幻聽的重複：", s["text"][:60], "→", t[:60])
        if segs:
            a, b = seg_bigrams(segs[-1]["text"]), seg_bigrams(t)
            if a and b and len(a & b) / len(a | b) >= 0.8:
                print("移除和前一段幾乎一樣的片段：", t[:60])
                continue
        segs.append({**s, "text": t})
    return segs

def format_time(sec):
    m, s = divmod(int(sec), 60)
    return f"{m:02d}:{s:02d}"

def timestamped(segments):
    return "\n".join(f"[{format_time(s['start'])} - {format_time(s['end'])}] {s['text']}" for s in segments)

def transcribe(path, use_vad=None):
    """音檔 → [{'start','end','text'}]（繁體字形）。"""
    import nvidia.cublas, nvidia.cudnn
    path = Path(path).resolve()
    use_vad = USE_VAD if use_vad is None else use_vad
    with av.open(str(path), mode="r", metadata_errors="ignore") as probe:
        duration = probe.duration / 1_000_000 if probe.duration else None
    print("音檔解碼檢查：OK", f"| 長度約 {int(duration)//60} 分 {int(duration)%60} 秒" if duration else "")

    child_env = os.environ.copy()
    child_env["LD_LIBRARY_PATH"] = os.pathsep.join([
        str(Path(next(iter(nvidia.cublas.__path__))) / "lib"),
        str(Path(next(iter(nvidia.cudnn.__path__))) / "lib"),
        child_env.get("LD_LIBRARY_PATH", ""),
    ])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "int8_float16" if device == "cuda" else "int8"
    result_path = work_dir / "breeze_asr_result.json"
    result_path.unlink(missing_ok=True)
    import gc; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()   # 子程序看不到主程序快取的記憶體，先還給 GPU
    proc = subprocess.run([sys.executable, str(asr_script_path), "--audio", str(path),
                           "--output", str(result_path), "--device", device,
                           "--compute_type", compute_type, "--vad", "on" if use_vad else "off"],
                          env=child_env, capture_output=True, text=True)
    if proc.returncode != 0 or not result_path.exists():
        raise RuntimeError("Breeze ASR 執行失敗：\n" + (proc.stderr or proc.stdout or "")[-1500:])
    print(proc.stdout.strip())

    raw = json.loads(result_path.read_text(encoding="utf-8"))["segments"]
    # 先依停頓切開：結尾幻聽若和正文黏在同一段，切開後才會單獨成一段、能被移除
    segments = clean_repeats(drop_tail_echo(split_at_pauses(raw)))
    for s in segments:
        s["text"] = cc.convert(s["text"])
    if not segments:
        raise RuntimeError("ASR 沒有產生文字，請檢查音訊格式、音量；也可把 USE_VAD 改成 False 再試。")
    return segments

if UI_ONLY:
    print("網頁模式：已準備好語音辨識（網頁上使用）。")
else:
    with timed("asr"):
        asr_segments = transcribe(audio_path)
    print(timestamped(asr_segments))
    print(f"辨識耗時 {TIMINGS['asr']} 秒")
''')

md("## @@N@@. 清理 GPU 快取（Breeze 子程序結束時已釋放模型）")
code(r'''
import gc, torch
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
print("可載入 Qwen3。")
''')

md("## @@N@@. 載入 Qwen3 4B Instruct（4-bit）並定義生成函式")
code(r'''
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

if not torch.cuda.is_available():
    raise RuntimeError("Qwen3 4-bit 需要 NVIDIA GPU，請先切換 GPU 執行階段")

model_id = "Qwen/Qwen3-4B-Instruct-2507"
_t_load = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(model_id)
if "qwen_model" in globals():
    print("Qwen3 已在記憶體中，沿用（同一執行階段重跑時不重複載入）")
else:
    try:
        qwen_model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto", dtype=torch.float16,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=torch.float16),
        )
        print("Qwen3 以 4-bit 載入")
    except Exception as e:
        # 常見原因：安裝後沒重啟（bitsandbytes 沒有 functional）。改用不量化 float16，T4 放得下（約 8 GB）。
        print("⚠️ 4-bit 載入失敗，改用 float16：", str(e).splitlines()[0][:200])
        import gc; gc.collect(); torch.cuda.empty_cache()
        qwen_model = AutoModelForCausalLM.from_pretrained(model_id, device_map="cuda", dtype=torch.float16)
        print("Qwen3 以 float16 載入")
qwen_model.eval()
TIMINGS["load_qwen"] = round(time.perf_counter() - _t_load, 1)
print("載入耗時：", TIMINGS["load_qwen"], "秒")
print("GPU 已用：", round(torch.cuda.memory_allocated() / 1024**3, 1), "GB")

SYSTEM_PROMPT = "你是台灣長者口述歷史整理助手。使用繁體中文；只採用使用者提供的事實，不虛構資訊。"

def run_qwen(user_prompt: str, max_new_tokens: int = 900) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(qwen_model.device)
    with torch.inference_mode():
        generated = qwen_model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                        pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(generated[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()

print("已載入", model_id)
''')

md(r'''
## @@N@@. 依話題切成多個故事

ASR 每個片段約 30～40 秒，一段裡可能同時有前一個故事的結尾和下一個故事的開頭，所以辨識時會記下逐字時間，在超過 1 秒的停頓處把片段切開；再把逐字稿切成約 30 字的小單位並編號，超過 1.5 秒的停頓會標在編號旁，請 Qwen3 回傳「第幾號到第幾號是同一個故事」。故事內容一律取自原始逐字稿，模型在這一步不改字。以模型給的每個故事**起點**為準，重疊或缺口都自動修正，起點離明顯停頓只差 1～2 號時會對齊到停頓；完全讀不到時才退回「整段當一個故事」。
''')
code(r'''
import json, re

def extract_json(text):
    """從模型輸出取出第一個 JSON 物件（容許 ```json 包裹或前後多話）。"""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None

def repair_ranges(stories, n):
    """以模型給的每個故事「起點」為準：每個故事從自己的起點到下一個故事起點的前一號。
    模型給的終點若與下一個起點重疊或留下缺口，都歸給前一個故事（話題還沒換）。"""
    starts = {}
    for s in stories or []:
        try:
            a = int(s["start_line"])
        except (KeyError, TypeError, ValueError):
            continue
        a = max(1, min(a, n))
        starts.setdefault(a, str(s.get("title", "")).strip())
    if not starts:
        return None
    keys = sorted(starts)
    fixed = []
    for k, a in enumerate(keys):
        b = keys[k + 1] - 1 if k + 1 < len(keys) else n   # 最後一個故事涵蓋到結尾
        fixed.append({"start_line": 1 if k == 0 else a, "end_line": b,
                      "title": starts[a] or f"故事 {k + 1}"})
    return fixed

def make_units(segments, max_chars=30):
    """依 ASR 的空白斷句，把片段切成約 max_chars 字的小單位，記下所屬片段以推回時間。"""
    units = []
    for si, seg in enumerate(segments):
        buf, first = "", True
        for phrase in seg["text"].split():
            if buf and len(buf) + len(phrase) + 1 > max_chars:
                units.append({"text": buf, "seg": si, "pause": seg.get("pause_before", 0.0) if first else 0.0})
                buf, first = phrase, False
            else:
                buf = f"{buf} {phrase}".strip()
        if buf:
            units.append({"text": buf, "seg": si, "pause": seg.get("pause_before", 0.0) if first else 0.0})
    return units

PAUSE_MARK = 1.5   # 停頓超過這麼多秒，就在編號旁標示給模型看

def snap_to_pauses(spans, units, reach=2):
    """模型給的故事起點若離一個明顯停頓只差 1～2 號，就移到停頓處（換話題通常會停一下）。"""
    starts = [sp["start_line"] for sp in spans]
    for k in range(1, len(starts)):
        a = starts[k]
        near = [j for j in range(max(starts[k - 1] + 1, a - reach), min(len(units), a + reach) + 1)
                if units[j - 1]["pause"] >= PAUSE_MARK]
        if near:
            best = max(near, key=lambda j: (units[j - 1]["pause"], -abs(j - a)))
            if k + 1 >= len(starts) or best < starts[k + 1]:
                starts[k] = best
    return repair_ranges([{"start_line": a, "title": sp["title"]} for a, sp in zip(starts, spans)], len(units))

def split_stories(segments, max_stories=None):
    """ASR 片段 → (故事清單, 模型原始輸出)。每個故事有 title／lines／time／source。"""
    units = make_units(segments)
    numbered = "\n".join(f"{i}. " + (f"【停頓 {u['pause']:.1f} 秒】" if u["pause"] >= PAUSE_MARK else "") + u["text"]
                         for i, u in enumerate(units, start=1))
    segment_prompt = f"""下面是一段台語錄音的逐字稿，切成有編號的小段。講述者可能在同一段錄音裡講了好幾件不同的事。
請依「話題」把編號分成一個或多個故事：同一件事、同一段經歷放在一起；話題明顯轉換（例如換了一篇、換了人物或事件）才切開。不要切得太碎，每個故事至少要有完整的一件事。
標有【停頓 N 秒】的那一號前面有較長的停頓。停頓多半只是換氣、想事情或錄音剪接，不代表換話題；只有內容真的換成另一件事時才切開，而且優先切在停頓處。
同一件事的前因後果（例如為什麼要做、過程中遇到的困難、最後的結果）即使中間停頓好幾次，也要放在同一個故事。寧可少切，不要多切。
標題用 4～12 個字，只用這段逐字稿裡出現的人、事、物點出主要事件或主題，不要用「……的經歷」「……與互動」這種籠統的寫法。
只輸出 JSON，格式如下，不要其他文字：
{{"stories": [{{"title": "標題", "start_line": 1, "end_line": 20}}]}}
規則：編號從 1 開始，連續涵蓋到第 {len(units)} 號；每個號碼只能屬於一個故事。

【逐字稿】
{numbered}
"""
    seg_raw = run_qwen(segment_prompt, max_new_tokens=600)
    parsed = extract_json(seg_raw)
    spans = repair_ranges(parsed.get("stories") if isinstance(parsed, dict) else None, len(units))
    if spans is None:
        print("⚠️ 讀不到模型的分段結果，改用「整段當一個故事」。模型原始輸出：\n", seg_raw)
        spans = [{"start_line": 1, "end_line": len(units), "title": "故事 1"}]
    else:
        snapped = snap_to_pauses(spans, units)
        if [s["start_line"] for s in snapped] != [s["start_line"] for s in spans]:
            print("故事起點對齊到停頓處：", [s["start_line"] for s in spans], "→", [s["start_line"] for s in snapped])
        spans = snapped
    if max_stories and len(spans) > max_stories:   # 太多就把後面的併進最後一個
        spans = spans[:max_stories]
        spans[-1]["end_line"] = len(units)

    stories = []
    for sp in spans:
        us = units[sp["start_line"] - 1: sp["end_line"]]
        stories.append({
            "title": sp["title"],
            "lines": (sp["start_line"], sp["end_line"]),
            "time": (format_time(segments[us[0]["seg"]]["start"]), format_time(segments[us[-1]["seg"]]["end"])),
            "source": " ".join(u["text"] for u in us),
        })
    return stories, seg_raw

if UI_ONLY:
    print("網頁模式：已準備好切故事（網頁上使用）。")
else:
    with timed("split_stories"):
        stories, seg_raw = split_stories(asr_segments)
    print(f"切故事耗時 {TIMINGS['split_stories']} 秒")
    print("模型原始分段：", seg_raw.strip()[:300])
    for i, st in enumerate(stories, start=1):
        print(f"\n=== 故事 {i}：{st['title']}（第 {st['lines'][0]}–{st['lines'][1]} 號，約 {st['time'][0]}–{st['time'][1]}）===")
        print(st["source"][:300] + ("……" if len(st["source"]) > 300 else ""))
''')

md(r'''
## @@N@@. 每個故事寫草稿＋照片場景描述

- `facts_first`：先列出明確提到的事實，再只根據這些事實和原文寫草稿。
- `direct`：直接從原文寫草稿。
- 草稿寫完會自動檢查：原文沒有的段落（模型自己加的解釋或感想）會拿掉，並在網頁上提醒；整篇都不像原文時改用「原文＋標點」。
- 另外為每個故事寫兩個**英文**照片描述：主要事件（2～6 個英文字）和一句場景描述，給下一步的照片配對用（官方建議多語情境用英文指令）。

這一格要讓模型連續生成好幾次，T4 上兩個故事約 5～10 分鐘；每完成一個階段會印一行進度，最後印「全部完成」。
''')
code(r'''
import re, time

KEEP_RULE = "逐字稿是語音辨識結果，可能有辨識錯誤。遇到看不懂、語意不通或疑似辨識錯誤的詞句，照原樣保留在原來的位置；不要解釋、評論或猜測它的意思，不要寫「聽錯了」「聽不懂」這類原文沒有的句子，也不要自行替換成別的詞。這條只管字詞；標點符號和分段仍然一定要照下面的格式要求加上，不能只是照抄用空白隔開的逐字稿。"
FORMAT_RULE = "格式要求：一定要加上全形標點符號（，。、？！「」），並依內容分成 3～8 個段落，段落之間空一行。只輸出正文，不要標題、說明或 markdown。"
FACT_FORMAT = "最多 12 點，每點一行，以「- 」開頭；不要標題、分類、粗體或其他 markdown。"
CJK = re.compile(r"[㐀-鿿　-〿＀-￯]+")
NO_GUESS = "看不懂或疑似辨識錯誤的詞句，照原樣用「」引用並寫「需確認」；不要猜它原本應該是什麼詞，也不要說它是誤寫。"
GUESS_MARK = re.compile(r"應為|應該是|應是|之誤|誤寫|誤辨|誤聽|聽錯|辨識錯")
ALT_MARK = re.compile(r"是否為|是不是|還是")   # 只在已經是疑問句時才算猜測；一般事實裡的「或」不動

def plain(text):
    return re.sub(r"[\s，。、？！「」：；,.?!:;…]", "", text)

def clean_facts(facts, source=""):
    """事實清單裡猜原本是什麼詞的句子，改成只列原文：「- 需確認：「原文1」「原文2」」。
    - 「X 應為 Y 之誤寫」「X 是否為 Y 的誤辨」（v2.10、v2.11 都出現）；
    - 引用兩個以上詞並問「是否為／還是」（換個說法猜另一個詞）。
    有給逐字稿時，引號內的字要真的出現在逐字稿裡才保留（沒出現的就是模型猜的詞）；
    同一段原文只列一次。回傳 (清單, 改掉幾行)。"""
    src = plain(source)
    out, changed, asked = [], 0, set()
    for line in facts.splitlines():
        quotes = re.findall(r"「([^」]+)」", line)
        guess = GUESS_MARK.search(line) or (len(quotes) >= 2 and ALT_MARK.search(line))
        if guess:
            changed += 1
            if not quotes:      # 沒有引號：拿掉含猜測的括號說明，剩下的整句當成要確認的原文
                rest = re.sub(r"[（(][^）)]*[）)]", "", line).strip(" -")
                quotes = [rest] if rest and not GUESS_MARK.search(rest) else []
            keep = []
            for q in quotes:
                # 已列過、或只是已列原文裡的一小段（「打牌」在「最近打牌讓我太忙」裡）就不再列
                if (not src or plain(q) in src) and not any(plain(q) in a for a in asked):
                    asked.add(plain(q)); keep.append(f"「{q}」")
            if keep:
                out.append("- 需確認：" + "".join(keep))
            continue
        if "需確認" in line and quotes:
            if plain(quotes[0]) in asked:
                changed += 1
                continue
            asked.add(plain(quotes[0]))
        out.append(line)
    return chr(10).join(out), changed

def story_rules(content_mode):
    if content_mode == "life_story":
        return ("列出長者明確提到的人物、地點、時間、事件、感受，以及不確定、需要向長者確認的地方。沒提到的不要猜。" + NO_GUESS,
                "整理成第一人稱、通順的繁體中文故事。保留原本順序、台語語感和講述者的用字；只補必要的連接詞、刪掉明顯的口誤重複，不得添加沒提到的時間、人物、對話或經歷，也不要加上解釋、評論、感想或總結。"
                "逐字稿可能夾雜訪問者的問句或旁人插話（通常是簡短的問句），這些不是講述者的經歷，不要寫成講述者的話。")
    return ("列出這段朗讀文章明確提到的人物、事件、場景、時間、情緒或主旨。不要假設是朗讀者本人的經歷。" + NO_GUESS,
            "忠實整理成通順的繁體中文文章，保留原敘事人稱和原文字詞，只修正明顯不通順處，不得補寫或創作。開頭若有「第幾篇」和篇名，不要放進正文。")

def draft_budget(text):
    # 中文約 1～1.5 字一個 token；夠寫完整篇，但不留太多空間讓模型自己加內容（v2.7 短故事被寫成 3 倍長）
    return min(4096, int(len(text.replace(" ", "")) * 1.2) + 80)

NOVEL_LIMIT = 0.4    # 段落裡「原文沒出現過的兩字組合」超過這個比例，就當成模型自己加的內容
                     # （實測：照原文整理的段落 0～0.04，自己加的解釋感想 0.77～0.82）
RESTATE_LIMIT = 0.5  # 段落的兩字組合有這麼多比例已出現在前面段落，就當成重寫前文
                     # （實測 v2.2～v2.11 全部草稿：正常段落 0～0.34，重寫前文 0.6，整段重複 1.0）

def bigrams(text):
    t = re.sub(r"[^㐀-鿿]", "", text)
    return [t[j:j + 2] for j in range(len(t) - 1)]

def check_draft(draft, source):
    """拿掉原文沒有的段落，並檢查有沒有漏掉原文。回傳 (草稿或 None, 提醒清單)；None＝整篇都不像原文。"""
    src = set(bigrams(source))
    paras = [p.strip() for p in re.split(r"\n\s*\n", draft) if p.strip()]
    keep, dropped, restated, seen = [], 0, 0, set()
    for p in paras:
        bg = bigrams(p)
        if len(bg) >= 8 and sum(b not in src for b in bg) / len(bg) > NOVEL_LIMIT:
            dropped += 1
        elif len(bg) >= 8 and seen and sum(b in seen for b in bg) / len(bg) >= RESTATE_LIMIT:
            restated += 1           # 用的詞都來自原文，但只是把前面的段落換句話再寫一次
        else:
            keep.append(p)
            seen |= set(bg)
    notes = []
    if dropped:
        notes.append(f"已拿掉 {dropped} 段原文沒有的內容（模型自己加的解釋或感想）")
    if restated:
        notes.append(f"已拿掉 {restated} 段把前文換句話重寫的段落")
    if not keep:
        return None, notes
    if not re.search(r"[。！？!?」』）)…~～]$", keep[-1]):
        notes.append("草稿最後一句可能沒寫完（模型寫到字數上限），請對照「逐字稿原文」補上")
    text = "\n\n".join(keep)
    sb, db = bigrams(source), set(bigrams(text))
    if sb and sum(b in db for b in sb) / len(sb) < 0.75:
        notes.append("草稿可能漏掉部分原文，請對照「逐字稿原文」")
    return text, notes

def english_line(prompt, fallback, max_new_tokens=60):
    """請模型輸出一行英文；夾中文就請它翻一次，再不行就把中文字拿掉。"""
    out = clean_query(run_qwen(prompt, max_new_tokens=max_new_tokens), fallback)
    if CJK.search(out):
        fixed = clean_query(run_qwen("Rewrite this in natural English. English only, no Chinese characters. "
                                     "Output it only.\n\n" + out, max_new_tokens=max_new_tokens), fallback)
        out = fixed if not CJK.search(fixed) else (CJK.sub(" ", fixed).strip() or fallback)
    # 否定句會讓向量反而靠近被否定的東西（v2.8「no wedding items」）：拿掉 no／not／without 開頭的子句
    cut = re.sub(r"[,;]?\s*\b(?:with no|without|no|not|never)\b[^,.;]*", "", out, flags=re.I).strip(" ,;")
    out = cut if len(cut.split()) >= 2 else out
    return " ".join(out.split()).rstrip(".")

def clean_query(text, fallback):
    """取第一行非空白文字，去掉引號；空的就用故事標題。"""
    lines = [l.strip().strip('"“”') for l in text.strip().splitlines() if l.strip()]
    return lines[0] if lines else fallback

def punct_ratio(text):
    """全形句讀佔全文的比例；正常草稿約 0.08～0.12，照抄逐字稿時接近 0。"""
    return sum(text.count(c) for c in "，。？！") / max(1, len(text))

def first_copy(text):
    """模型有時把同一段輸出好幾次（中間用 --- 隔開）：只留第一份。"""
    text = re.split(r"\n\s*[-—＝=*]{3,}\s*(?:\n|$)", text.strip())[0].strip()
    head = text[:30]
    if len(head) >= 15:
        j = text.find(head, len(head))
        if j > 0:
            text = text[:j].strip()
    return text

def add_punctuation(draft):
    """逐段替沒有標點的草稿加標點。回傳 (新草稿, 成功段數, 需要補的段數)。
    每段補完都要：有標點、長度在原段 0.8～1.3 倍；否則該段保留原樣。"""
    paras = [p.strip() for p in re.split(r"\n\s*\n", draft) if p.strip()]
    out, n_ok, n_need = [], 0, 0
    for p in paras:
        if punct_ratio(p) >= 0.03:
            out.append(p)
            continue
        n_need += 1
        fixed = first_copy(run_qwen(f"""請為【原文】加上全形標點符號（，。、？！「」），把字詞之間的空白換成適當的標點。
只加標點：不要增加、刪除或更改任何字詞，不要重複輸出，不要加分隔線或說明。只輸出加好標點的這一段文字，輸出一次就好。

【原文】
{p}
""", max_new_tokens=int(len(p) * 1.5) + 80))
        if punct_ratio(fixed) >= 0.03 and 0.8 * len(p) <= len(fixed) <= 1.3 * len(p):
            out.append(fixed)
            n_ok += 1
        else:
            out.append(p)
    return "\n\n".join(out), n_ok, n_need

LATIN = re.compile(r"[A-Za-z]")

def mostly_english(text):
    """英文字母超過中文字數的一半就算「寫成英文」（中文草稿偶爾夾英文單字不算）。"""
    n_cjk = sum(len(m) for m in CJK.findall(text))
    return len(LATIN.findall(text)) > 0.5 * max(1, n_cjk)

def run_qwen_zh(prompt, max_new_tokens, what, log=print):
    """跑一次；若輸出變成英文，加註「全部用繁體中文」再跑一次。"""
    out = run_qwen(prompt, max_new_tokens=max_new_tokens)
    if mostly_english(out):
        log(f"{what}寫成英文，改用繁體中文重寫一次")
        out2 = run_qwen(prompt + "\n請全部用繁體中文輸出，不要用英文。\n", max_new_tokens=max_new_tokens)
        if not mostly_english(out2):
            return out2
        log(f"{what}重寫後仍是英文，保留原樣（請人工修正）")
    return out

def make_logger(sink=None):
    """回傳 log(msg)：印出帶秒數的進度；sink 是 list 時也存一份（給網頁顯示）。"""
    t0 = time.time()
    def log(msg):
        line = f"[{int(time.time() - t0):>4d} 秒] {msg}"
        print(line, flush=True)
        if sink is not None:
            sink.append(line)
    return log

def write_story(st, n_st, total, content_mode, draft_method, log=print):
    """替一個故事補上 facts／draft／photo_query。"""
    FACT_RULE, WRITE_RULE = story_rules(content_mode)
    log(f"故事 {n_st}/{total}「{st['title']}」開始（原文 {len(st['source'])} 字）")
    if draft_method == "facts_first":
        st["facts"] = run_qwen_zh(f"""請整理以下逐字稿的事實，只根據原文。
{FACT_RULE}
{FACT_FORMAT}

【逐字稿】
{st['source']}
""", 700, f"故事 {n_st}：事實清單", log)
        st["facts"], n_guess = clean_facts(st["facts"], st["source"])
        if n_guess:
            log(f"故事 {n_st}：事實清單有 {n_guess} 處在猜原本的詞或重複，已改成只列「需確認：原文」")
        log(f"故事 {n_st}：事實清單完成，開始寫草稿")
        draft_prompt = f"""{WRITE_RULE}
{KEEP_RULE}
{FORMAT_RULE}

【逐字稿】
{st['source']}

【已確認的事實】
{st['facts']}
"""
    else:
        st["facts"] = ""
        draft_prompt = f"""{WRITE_RULE}
{KEEP_RULE}
{FORMAT_RULE}

【逐字稿】
{st['source']}
"""
    draft = run_qwen_zh(draft_prompt, draft_budget(st["source"]), f"故事 {n_st}：草稿", log)
    # 先拿掉原文沒有的段落，再逐段補標點（v2.8 順序相反：有標點的多餘段落被拿掉後，剩下的段落都沒標點）
    checked, st["checks"] = check_draft(draft, st["source"])
    if checked is None:                   # 整篇都不像原文：改用「原文＋標點」，至少保證不亂寫
        st["checks"].append("草稿和原文差太多，改用原文加標點，請人工整理")
        checked = st["source"]
    paras = [p for p in re.split(r"\n\s*\n", checked) if p.strip()]
    if any(punct_ratio(p) < 0.03 for p in paras):   # 模型有時只照抄逐字稿、沒加標點：只補沒有標點的段落
        log(f"故事 {n_st}：有段落幾乎沒有標點，逐段補加標點")
        checked, n_ok, n_need = add_punctuation(checked)
        if n_ok < n_need:
            st["checks"].append(f"{n_need - n_ok} 段補標點沒有成功，保留原樣，請人工加標點")
    st["draft"] = checked
    for note in st["checks"]:
        log(f"故事 {n_st}：⚠️ {note}")
    log(f"故事 {n_st}：草稿完成（{len(st['draft'])} 字），寫照片描述")

    story_block = f"Title: {st['title']}\n" + (f"Facts:\n{st['facts']}\n" if st.get("facts") else "") + f"Story:\n{st['draft']}"
    # 照片用兩個描述一起找：主要事件（避免被細節蓋過，例如整篇在講結婚）＋場景句（人物、地點、物品）
    st["photo_event"] = english_line(f"""What is this whole story mainly about? Answer with a short English noun phrase (2 to 6 words)
naming the main life event or activity in THIS story that a photo could show. Use only things this story actually mentions.
Judge the whole story, not only its last or most unusual detail; the title is a strong hint. English only. Output the phrase only.

{story_block}
""", st["title"], max_new_tokens=20)
    st["photo_query"] = english_line(f"""Read this Taiwanese-Mandarin story and write ONE short English sentence describing a photo that would fit it.
The story is mainly about: {st['photo_event']}. Start with that, then add who, where and key objects.
Rules:
- English only. Do not use any Chinese characters; translate the names of foods, objects and places that THIS story mentions into English.
- Use only people, actions, places and objects that the story states. Do NOT add bystanders, facial expressions, the condition of objects, ages, years or decades.
- Describe only what would be visible in the photo. Never write negations such as "no ...", "not ...", "without ...".
- At most 25 words. Output the sentence only.

{story_block}
""", st["title"])
    return st

if UI_ONLY:
    print("網頁模式：已準備好寫草稿（網頁上使用）。")
else:
    log = make_logger()
    log("整格約需數分鐘，請等到出現「全部完成」")
    with timed("draft_all"):
        for n_st, st in enumerate(stories, start=1):
            with timed(f"draft_story_{n_st}"):
                write_story(st, n_st, len(stories), CONTENT_MODE, DRAFT_METHOD, log)
    log(f"全部完成（寫草稿共 {TIMINGS['draft_all']} 秒）")
    for i, st in enumerate(stories, start=1):
        print(f"=== 故事 {i}：{st['title']} ===")
        if st["facts"]:
            print("【事實】\n" + st["facts"])
        print("【草稿】\n" + st["draft"])
        for note in st.get("checks", []):
            print("⚠️", note)
        print("【照片：主要事件】", st["photo_event"])
        print("【照片：場景】", st["photo_query"], "\n")
''')

md(r'''
## @@N@@. 準備照片庫

- `upload_zip`：執行後上傳一個 ZIP（裡面放 JPG／PNG）。網頁版改在網頁上傳。
- `drive`：先把照片放到雲端硬碟 `PHOTO_DRIVE_DIR`，執行時會要求授權掛載。

照片向量會存成 `_embeddings.npz` 快取在照片資料夾，同一批照片第二次執行不用重算。
''')
code(r'''
import zipfile
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def list_photos(folder):
    return sorted(p.resolve() for p in Path(folder).rglob("*")
                  if p.suffix.lower() in IMG_EXTS and not p.name.startswith(("._", ".")))

def unzip_photos(zip_path, dest):
    """把照片 ZIP 解到 dest（已解過就不重解），回傳 dest。"""
    dest = Path(dest)
    if not (dest.exists() and list_photos(dest)):
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(dest)
    if not list_photos(dest):
        raise FileNotFoundError("ZIP 裡找不到 JPG／PNG 照片")
    return dest

photo_dir = None
if UI_ONLY and globals().get("PHOTO_LIBRARY_URL"):
    import urllib.request
    lib_zip = WORK_ROOT / Path(PHOTO_LIBRARY_URL).name
    if not lib_zip.exists():
        print("下載照片庫：", PHOTO_LIBRARY_URL)
        urllib.request.urlretrieve(PHOTO_LIBRARY_URL, lib_zip)
    photo_dir = unzip_photos(lib_zip, WORK_ROOT / "photo_library")
elif PHOTO_SOURCE == "drive":
    from google.colab import drive
    drive.mount("/content/drive")
    photo_dir = Path(PHOTO_DRIVE_DIR)
elif not UI_ONLY:
    from google.colab import files
    up = files.upload()
    if len(up) != 1 or not next(iter(up)).lower().endswith(".zip"):
        raise RuntimeError("請上傳一個照片 ZIP 檔")
    photo_dir = unzip_photos(next(iter(up)), WORK_ROOT / "photo_library")

if photo_dir is None:
    print("網頁模式：照片庫請在網頁上傳。")
else:
    n_photos = len(list_photos(photo_dir))
    if n_photos == 0:
        raise FileNotFoundError(f"{photo_dir} 裡找不到照片")
    print(f"照片庫：{n_photos} 張（{photo_dir}）")
''')

md(r'''
## @@N@@. Qwen3-VL-Embedding-2B：照片與故事配對（CV 部分）

照片和兩個照片描述（主要事件、場景）都轉成 2048 維向量（已正規化），照片對兩個描述的內積（餘弦相似度）取平均後排序，取前 `TOP_K` 張。Qwen3 4B 仍保留在 GPU 上；4-bit 時 T4 上兩個模型可同時放下；若載入 Qwen3 時改用了 float16（約 8 GB），照片配對可能記憶體不足，先執行 `del qwen_model; torch.cuda.empty_cache()` 再跑這格。
''')
code(r'''
import sys, numpy as np, torch
sys.path.insert(0, str(EMBED_HELPER.parent))
from qwen3_vl_embedding import Qwen3VLEmbedder

_t_load = time.perf_counter()
if "embedder" in globals():
    print("嵌入模型已在記憶體中，沿用")
else:
    embedder = Qwen3VLEmbedder(
        model_name_or_path="Qwen/Qwen3-VL-Embedding-2B",
        max_pixels=768 * 768,          # 縮小圖片解析度，加快 200 張照片的計算
        dtype=torch.float16,           # T4 不支援 bf16 加速；若此參數名報錯，改成 torch_dtype=torch.float16
    )

TIMINGS["load_embedder"] = round(time.perf_counter() - _t_load, 1)
QUERY_INSTRUCTION = "Retrieve photos that match the scene described in the user's story."

@torch.no_grad()
def embed(items, bs):
    out = []
    for i in range(0, len(items), bs):
        out.append(embedder.process(items[i:i + bs]).float().cpu())
    return torch.cat(out).numpy()

LIBRARY = {"dir": None, "paths": [], "emb": None}   # 目前使用的照片庫（逐步執行和網頁共用）

def set_library(folder):
    """讀入一個照片資料夾並算好（或讀快取）向量，設為目前照片庫。回傳張數。"""
    folder = Path(folder)
    paths = list_photos(folder)
    if not paths:
        raise FileNotFoundError(f"{folder} 裡找不到照片")
    cache = folder / "_embeddings.npz"
    names = [str(p.relative_to(folder.resolve())) for p in paths]
    emb = None
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        if [str(x) for x in data["names"]] == names:
            emb = data["emb"]
            print("使用快取的照片向量")
    if emb is None:
        t = time.perf_counter()
        emb = embed([{"image": str(p)} for p in paths], bs=4)
        TIMINGS["photo_library_embed"] = round(time.perf_counter() - t, 1)
        TIMINGS["photo_library_size"] = len(paths)
        np.savez(cache, names=np.array(names), emb=emb)
        print("照片向量計算完成：", emb.shape)
    LIBRARY.update(dir=folder, paths=paths, emb=emb)
    return len(paths)

def match_photos(stories, top_k):
    """替每個故事補上 photo_candidates（依相似度由高到低）。"""
    if LIBRARY["emb"] is None:
        raise RuntimeError("還沒有照片庫")
    k = min(int(top_k), len(LIBRARY["paths"]))
    # 每個故事兩個查詢：場景句＋主要事件；相似度取平均，主要事件才不會被細節蓋過（v2.7 結婚的故事配到登山照）
    texts = [q for st in stories for q in (st["photo_query"], st.get("photo_event") or st["photo_query"])]
    query_emb = embed([{"text": t, "instruction": QUERY_INSTRUCTION} for t in texts], bs=8)
    sims = query_emb @ LIBRARY["emb"].T
    for n, st in enumerate(stories):
        scene, event = sims[2 * n], sims[2 * n + 1]
        row = (scene + event) / 2
        top = np.argsort(-row)[:k]
        st["photo_candidates"] = [{"path": str(LIBRARY["paths"][j]), "score": float(row[j]),
                                   "scene": float(scene[j]), "event": float(event[j])} for j in top]
    return stories

import base64, io
from PIL import Image

def thumb_b64(path, size=360):
    img = Image.open(path).convert("RGB")
    img.thumbnail((size, size))
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()

if photo_dir is not None:
    set_library(photo_dir)
if UI_ONLY:
    print("網頁模式：照片模型已載入（網頁上使用）。")
else:
    with timed("photo_match"):
        match_photos(stories, TOP_K)
    print(f"照片配對耗時 {TIMINGS['photo_match']} 秒")
''')

md("### @@P@@.1 顯示每個故事的推薦照片", only="full")
code(r'''
if not UI_ONLY:
    from IPython.display import HTML, display
    for i, st in enumerate(stories, start=1):
        cards = "".join(
            f'<figure style="margin:0;text-align:center"><img src="data:image/jpeg;base64,{thumb_b64(c["path"])}" '
            f'style="max-height:220px;border-radius:6px"><figcaption>#{k} · {Path(c["path"]).name} · {c["score"]:.3f}</figcaption></figure>'
            for k, c in enumerate(st["photo_candidates"]))
        display(HTML(f'<h3>故事 {i}：{st["title"]}</h3><p>主要事件：{st["photo_event"]}｜場景：{st["photo_query"]}</p>'
                     f'<div style="display:flex;gap:12px;flex-wrap:wrap">{cards}</div>'))
''', only="full")

md(r'''
## @@N@@. 家人校對與選照片（逐步執行用；網頁上直接操作，不用填這格）

一邊播放原音（上傳錄音那一步）一邊看草稿。需要修改的故事，把完整修正版貼進 `EDITS`；在 `PHOTO_CHOICE` 填要用哪幾張推薦照片（0 開始，上面卡片的 `#` 編號）：一張填數字 `0`，多張填清單 `[0, 2]`，不要照片填 `None`。沒填的故事保留原草稿、使用第 0 張。
''', only="full")
code(r'''
EDITS = {
    # 1: """故事 1 的完整修正版""",
}
PHOTO_CHOICE = {
    # 1: [0, 2],   # 故事 1 用第 0、2 張
    # 2: None,     # 故事 2 不放照片
}
TITLE_EDITS = {
    # 1: "新的標題",
}

def apply_review(stories, edits=None, titles=None, choices=None):
    """把校對結果寫回每個故事：final_text／final_title／final_photos（路徑清單）。"""
    for i, st in enumerate(stories, start=1):
        st["final_text"] = (edits or {}).get(i, st["draft"]).strip()
        st["final_title"] = ((titles or {}).get(i) or st["title"]).strip()
        c = (choices or {}).get(i, 0)
        idx = [] if c is None else ([c] if isinstance(c, int) else list(c))
        st["final_photos"] = [st["photo_candidates"][j]["path"] for j in idx if 0 <= j < len(st["photo_candidates"])]
    return stories

if not UI_ONLY:
    apply_review(stories, EDITS, TITLE_EDITS, PHOTO_CHOICE)
    for i, st in enumerate(stories, start=1):
        names = "、".join(Path(p).name for p in st["final_photos"]) or "不使用"
        print(f"故事 {i}：{st['final_title']}｜照片：{names}｜{'已修改' if i in EDITS else '原草稿'}")
''', only="full")

md(r'''
## @@N@@. 匯出（可列印 HTML＋ZIP）

ZIP 內含：ASR 原文與時間戳、分段結果、每個故事的事實／草稿／定稿、照片配對分數與各步驟耗時（`stories.json`）、以及 `story.html`（每個故事一頁、選定的照片已內嵌，瀏覽器直接列印或另存 PDF）。不含原始音檔和照片原檔。
''')
code(r'''
import json
from html import escape
from zipfile import ZipFile

def build_html(stories, content_mode):
    note = ("依口述錄音由 Breeze ASR 26 轉錄、Qwen3 4B 整理、Qwen3-VL-Embedding-2B 推薦照片；經講述者確認後保存。"
            if content_mode == "life_story" else
            "文章朗讀測試：內容不是朗讀者本人經歷，請核對原文並遵守音檔授權。")
    sections = []
    for st in stories:
        photos = st.get("final_photos") or []
        cls = "photos one" if len(photos) == 1 else "photos"
        imgs = "".join(f'<img src="data:image/jpeg;base64,{thumb_b64(p, 1200)}" alt="">' for p in photos)
        imgs = f'<div class="{cls}">{imgs}</div>' if photos else ""
        paras = "".join(f"<p>{escape(p)}</p>" for p in st["final_text"].split("\n") if p.strip())
        sections.append(f'<section><h1>{escape(st["final_title"])}</h1>{imgs}{paras}</section>')
    return f"""<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8"><title>我們的故事</title>
<style>
:root{{color-scheme:light;--bg:#FFFCF0;--tx:#100F0F;--tx-2:#6F6E69;--accent:#BC5215}}
body{{font-family:'Noto Serif TC','Noto Sans TC',serif;max-width:760px;margin:40px auto;padding:0 20px;line-height:2;font-size:19px;color:var(--tx);background:var(--bg)}}
h1{{font-size:28px;margin-top:0;padding-bottom:6px;border-bottom:2px solid var(--accent)}}
.photos{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:12px 0 20px}}
.photos img{{width:100%;height:220px;object-fit:cover;border-radius:6px}}
.photos.one{{display:block}} .photos.one img{{display:block;width:auto;max-width:100%;height:auto;max-height:420px;margin:0 auto}}
section{{page-break-after:always;padding-bottom:24px}} .note{{font-size:13px;color:var(--tx-2)}}
</style></head><body>{''.join(sections)}<p class="note">{escape(note)}</p></body></html>"""

def export_all(stories, segments, out_dir, zip_path, meta):
    """寫出 asr_raw／asr_timestamps／stories.json／story.html 並打包 ZIP。回傳 (html_path, zip_path)。"""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    timings = dict(globals().get("TIMINGS", {}))
    timings["audio_seconds"] = round(max((s["end"] for s in segments), default=0), 1)
    meta = {**meta, "timings": timings}
    (out_dir / "asr_raw.txt").write_text("\n".join(s["text"] for s in segments), encoding="utf-8")
    (out_dir / "asr_timestamps.txt").write_text(timestamped(segments), encoding="utf-8")
    (out_dir / "stories.json").write_text(json.dumps(
        {"notebook_version": NOTEBOOK_VERSION, **meta, "stories": stories}, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path = out_dir / "story.html"
    html_path.write_text(build_html(stories, meta.get("content_mode", "reading")), encoding="utf-8")
    zip_path = Path(zip_path)
    with ZipFile(zip_path, "w") as z:
        for p in sorted(out_dir.iterdir()):
            if p.is_file():
                z.write(p, arcname=p.name)
    return html_path, zip_path

def run_pipeline(audio, content_mode, draft_method, top_k, log=print, on_step=None):
    """整條流程：辨識 → 切故事 → 寫草稿 → 配對照片，並記錄各步驟耗時。回傳 (segments, stories)。
    on_step(第幾步, 說明, segments=None) 給網頁更新進度條；網頁和一鍵跑完共用（v2.17）。"""
    step = on_step or (lambda *a, **k: None)
    for k in [k for k in TIMINGS if k.startswith(("asr", "split", "draft", "photo_match", "pipeline"))]:
        del TIMINGS[k]   # 清掉上一次執行的紀錄，模型載入與照片庫時間保留
    with timed("pipeline_total"):
        step(0, "正在辨識台語錄音…")
        log("① 語音辨識中（Breeze ASR 26）…")
        with timed("asr"):
            segments = transcribe(audio)
        log(f"辨識完成：{len(segments)} 個片段。② 依話題切故事…")
        step(1, f"辨識完成（{len(segments)} 個片段），正在依話題切成故事…", segments)
        with timed("split_stories"):
            stories, _ = split_stories(segments, max_stories=MAX_STORIES_UI)
        names = "、".join(f"「{s['title']}」" for s in stories)
        log(f"切成 {len(stories)} 個故事：{names}。③ 寫草稿…")
        with timed("draft_all"):
            for n_st, st in enumerate(stories, start=1):
                step(2, f"切成 {len(stories)} 個故事：{names}。正在寫第 {n_st}／{len(stories)} 個故事…")
                with timed(f"draft_story_{n_st}"):
                    write_story(st, n_st, len(stories), content_mode, draft_method, log)
        step(3, "草稿完成，正在從照片庫挑選照片…")
        log("④ 配對照片…")
        with timed("photo_match"):
            match_photos(stories, top_k)
    log("各步驟耗時（秒）：" + "、".join(f"{k}={TIMINGS[k]}" for k in
                                 ("asr", "split_stories", "draft_all", "photo_match", "pipeline_total")))
    return segments, stories

if UI_ONLY:
    print("網頁模式：已準備好匯出（網頁上使用）。")
else:
    from google.colab import files
    html_path, zip_path = export_all(
        stories, asr_segments, WORK_ROOT / "spoken_memory_output",
        WORK_ROOT / f"Spoken_Memory_{NOTEBOOK_TAG}_{DRAFT_METHOD}.zip",
        {"content_mode": CONTENT_MODE, "draft_method": DRAFT_METHOD, "top_k": TOP_K, "source": "notebook"})
    print("完成：", zip_path)
    files.download(str(zip_path))
''')

md(r'''
## @@N@@. 一鍵跑完：雲端硬碟裡的錄音自動整理

`AUTO_RUN = True` 時，會掛載雲端硬碟（第一次會跳出授權視窗），把 `DRIVE_DIR/audio/` 裡每個錄音都跑完整條流程，結果 ZIP 存到 `DRIVE_DIR/results/`。照片先用每個故事推薦的前 `TOP_K` 張、文字用草稿，方便之後比對與計時；正式成品仍要在網頁上由家人校對。
''', only="web")
code(r'''
import shutil, traceback
AUDIO_EXTS = {".mp3", ".wav", ".m4a"}
if AUTO_RUN and DRIVE_DIR:
    from google.colab import drive
    drive.mount("/content/drive")
    audio_dir, out_dir = Path(DRIVE_DIR) / "audio", Path(DRIVE_DIR) / "results"
    audio_dir.mkdir(parents=True, exist_ok=True); out_dir.mkdir(parents=True, exist_ok=True)
    audios = sorted(p for p in audio_dir.iterdir() if p.suffix.lower() in AUDIO_EXTS)
    if not audios:
        print(f"{audio_dir} 裡沒有錄音，略過自動整理。")
    if LIBRARY["emb"] is None and audios:
        raise RuntimeError("還沒有照片庫：請設定 PHOTO_LIBRARY_URL")
    for a in audios:
        print(f"\n===== {a.name} =====")
        local = WORK_ROOT / a.name
        shutil.copy(a, local)   # 從雲端硬碟複製到本機再辨識，避免讀檔中斷
        log = make_logger()
        try:
            segments, stories = run_pipeline(str(local), CONTENT_MODE, DRAFT_METHOD, TOP_K, log)
        except Exception:
            traceback.print_exc(); print(f"❌ {a.name} 失敗，跳過，繼續下一個"); continue
        for st in stories:
            st["final_title"], st["final_text"] = st["title"], st["draft"]
            st["final_photos"] = [c["path"] for c in st["photo_candidates"][:TOP_K]]
        stamp = time.strftime("%Y%m%d_%H%M%S")
        _, zp = export_all(stories, segments, WORK_ROOT / "auto_output" / f"{stamp}_{a.stem}",
                           WORK_ROOT / "auto_output" / f"Spoken_Memory_{NOTEBOOK_TAG}_{a.stem}_{stamp}.zip",
                           {"content_mode": CONTENT_MODE, "draft_method": DRAFT_METHOD, "top_k": TOP_K,
                            "source": "auto_run", "audio_file": a.name})
        shutil.copy(zp, out_dir / zp.name)
        print("已存到雲端硬碟：", out_dir / zp.name)
else:
    print("AUTO_RUN 關閉，直接開網頁。")
''', only="web")

md(r'''
## @@N@@. 網頁介面

執行後會印出一個 `https://xxxx.gradio.live` 的公開網址（每次啟動都不同，有效期限以印出的訊息為準；Colab 工作階段關掉就失效），用電腦或手機瀏覽器開都可以。

**這一格會一直顯示「執行中」，是正常的**（網頁伺服器在跑）。要停止網頁就按這格的停止鈕。網頁上的操作順序：

1. **照片庫**：上傳照片 ZIP 後按「載入照片庫」（200 張第一次約需幾分鐘；前面已載入的照片庫會直接沿用）。
2. **錄音**：用麥克風錄或上傳音檔，按「開始整理」。上方的進度條會顯示做到哪一步，兩個故事約 5～10 分鐘。
3. **校對**：每個故事可以直接改標題和文字；點照片就能選取或取消，可以複選，也可以都不選。
4. **匯出**：按「匯出 HTML」，下方會出現預覽，並可下載 `story.html`（可直接列印）和含全部中間結果的 ZIP。
''')
code(r'''
import time, threading, traceback, inspect
from html import escape
import gradio as gr

# ---------- 外觀 ----------
# 配色：Flexoki（紙張暖白底、低飽和油墨色；不用純白底、漸層）。網頁固定亮色模式，所以用亮色色階（強調色 600）。
# 顏色只表達意義：橙＝主要動作與目前步驟、綠＝完成、紅＝錯誤、黃＝提醒、藍＝連結。
ACCENT = "#BC5215"
CSS = """
:root{--bg:#FFFCF0;--bg-2:#F2F0E5;--ui:#E6E4D9;--ui-2:#DAD8CE;--ui-3:#CECDC3;
  --tx:#100F0F;--tx-2:#6F6E69;--tx-3:#B7B5AC;
  --red:#AF3029;--orange:#BC5215;--orange-700:#9D4310;--yellow-700:#8E6B01;--green:#66800B;--blue:#205EA6;
  --red-50:#FFE1D5;--orange-50:#FFE7CE;--yellow-50:#FAEEC6;--green-50:#EDEECF}
.gradio-container{max-width:1120px!important;margin:0 auto!important;background:var(--bg)!important;color:var(--tx)}
.gradio-container a{color:var(--blue)}
#sm-hero{padding:30px 34px 26px;border-radius:18px;color:var(--tx);margin-bottom:4px;
  background:var(--bg-2);border:1px solid var(--ui);border-left:6px solid var(--orange)}
#sm-hero .kicker{font-size:13px;letter-spacing:.12em;color:var(--orange);font-weight:700}
#sm-hero h1{font-size:30px;line-height:1.4;margin:8px 0 10px;color:var(--tx);font-weight:700}
#sm-hero p{font-size:15.5px;line-height:1.85;max-width:780px;margin:0;color:var(--tx-2)}
#sm-hero .chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}
#sm-hero .chips span{background:var(--bg);border:1px solid var(--ui-3);color:var(--tx-2);border-radius:999px;padding:4px 12px;font-size:12.5px}
#sm-hero .chips .ver{background:var(--orange-50);border-color:transparent;color:var(--orange-700)}
.sm-card{background:var(--bg-2)!important;border:1px solid var(--ui)!important;border-radius:18px!important;padding:22px 24px!important;
  box-shadow:none!important;gap:14px!important}
.sm-step{display:flex;gap:14px;align-items:flex-start}
.sm-step .num{flex:none;width:34px;height:34px;border-radius:50%;background:var(--orange);color:var(--bg);display:grid;place-items:center;font-weight:700;font-size:16px}
.sm-step h2{margin:3px 0 3px;font-size:20px;color:var(--tx);font-weight:700}
.sm-step p{margin:0;color:var(--tx-2);font-size:14px;line-height:1.65}
.sm-pill{display:inline-flex;align-items:center;gap:6px;padding:7px 14px;border-radius:999px;font-size:14px}
.sm-pill.todo{background:var(--bg);border:1px solid var(--ui-3);color:var(--tx-2)}
.sm-pill.ok{background:var(--green-50);color:var(--green)}.sm-pill.err{background:var(--red-50);color:var(--red)}
.gradio-container button.secondary{border:1px solid var(--ui-3)!important}
.gradio-container button.secondary:hover{border-color:var(--ui-2)!important}
#sm-run{font-size:19px!important;padding:16px!important;border-radius:14px!important;box-shadow:none!important}
.sm-stepper ol{display:flex;list-style:none;margin:0;padding:0}
.sm-stepper li{flex:1;display:flex;align-items:center;gap:10px}
.sm-stepper li:not(:last-child)::after{content:"";flex:1;height:3px;border-radius:3px;background:var(--ui-2);margin:0 12px}
.sm-stepper li.done:not(:last-child)::after{background:var(--green)}
.sm-stepper .dot{flex:none;width:34px;height:34px;border-radius:50%;display:grid;place-items:center;font-weight:700;font-size:15px;
  background:var(--bg);border:1px solid var(--ui-3);color:var(--tx-2)}
.sm-stepper .done .dot{background:var(--green);border-color:var(--green);color:var(--bg)}
.sm-stepper .active .dot{background:var(--orange);border-color:var(--orange);color:var(--bg);animation:smpulse 1.6s ease-in-out infinite}
.sm-stepper .error .dot{background:var(--red);border-color:var(--red);color:var(--bg)}
.sm-stepper .name{font-size:15px;color:var(--tx);white-space:nowrap}
.sm-stepper .todo .name{color:var(--tx-2)}
.sm-note{margin:16px 0 0;color:var(--tx);font-size:15px;line-height:1.7}.sm-note.err{color:var(--red)}
.sm-note .t{color:var(--tx-2);font-size:13.5px;margin-left:6px}
@keyframes smpulse{0%,100%{box-shadow:0 0 0 4px var(--orange-50)}50%{box-shadow:0 0 0 9px transparent}}
.sm-empty{border:2px dashed var(--ui-3);border-radius:16px;padding:40px 20px;text-align:center;color:var(--tx-2);font-size:15px;background:var(--bg)}
.sm-story{border:1px solid var(--ui)!important;border-radius:16px!important;padding:18px!important;background:var(--bg)!important;gap:12px!important}
.sm-head{display:flex;flex-wrap:wrap;align-items:center;gap:10px}
.sm-head .badge{background:var(--orange);color:var(--bg);border-radius:9px;padding:4px 11px;font-weight:700;font-size:14px}
.sm-head .time{color:var(--tx-2);font-size:13.5px}
.sm-head .query{flex-basis:100%;color:var(--tx-2);font-size:13px;line-height:1.6}
.sm-head .warn{flex-basis:100%;background:var(--yellow-50);color:var(--yellow-700);border-radius:8px;padding:6px 10px;font-size:13.5px}
.sm-story textarea{font-size:16px!important;line-height:1.9!important}
.sm-preview{width:100%;height:680px;border:1px solid var(--ui);border-radius:14px;background:var(--bg)}
footer{opacity:.5}
@media (max-width:760px){.sm-stepper .name{display:none}#sm-hero{padding:22px 18px}#sm-hero h1{font-size:23px}.sm-card{padding:16px!important}}
"""
FORCE_LIGHT = """() => { const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); } }"""

def make_theme():
    base = gr.themes.Soft(primary_hue="orange", neutral_hue="stone",
                          font=[gr.themes.GoogleFont("Noto Sans TC"), "system-ui", "sans-serif"])
    wanted = dict(body_background_fill="#FFFCF0", background_fill_primary="#FFFCF0", background_fill_secondary="#F2F0E5",
                  block_background_fill="#FFFCF0", block_border_color="#E6E4D9", block_radius="14px",
                  block_label_background_fill="#F2F0E5", block_label_text_color="#6F6E69", block_title_text_color="#100F0F",
                  border_color_primary="#E6E4D9", border_color_accent="#BC5215",
                  body_text_color="#100F0F", body_text_color_subdued="#6F6E69",
                  input_background_fill="#FFFCF0", input_border_color="#DAD8CE", input_border_color_focus="#205EA6",
                  link_text_color="#205EA6", link_text_color_hover="#1A4F8C",
                  button_primary_background_fill=ACCENT, button_primary_background_fill_hover="#9D4310",
                  button_primary_text_color="#FFFCF0", button_primary_border_color=ACCENT,
                  button_secondary_background_fill="#FFFCF0", button_secondary_background_fill_hover="#E6E4D9",
                  button_secondary_text_color="#100F0F", button_secondary_border_color="#CECDC3",
                  checkbox_background_color_selected=ACCENT, checkbox_border_color_selected=ACCENT,
                  slider_color=ACCENT, color_accent=ACCENT, color_accent_soft="#FFE7CE",
                  error_background_fill="#FFE1D5", error_text_color="#AF3029", error_border_color="#AF3029",
                  shadow_drop="none", shadow_drop_lg="none")
    ok = inspect.signature(base.set).parameters
    return base.set(**{k: v for k, v in wanted.items() if k in ok})

STYLE = {"theme": make_theme(), "css": CSS, "js": FORCE_LIGHT}
_launch_ok = inspect.signature(gr.Blocks.launch).parameters     # Gradio 6 把 theme/css/js 移到 launch()
LAUNCH_STYLE = {k: v for k, v in STYLE.items() if k in _launch_ok}
BLOCKS_STYLE = {k: v for k, v in STYLE.items() if k not in _launch_ok}

STAGES = ["語音辨識", "切成故事", "撰寫草稿", "配對照片"]

def stepper_html(active=-1, done=0, note="", error=False, elapsed=None):
    items = []
    for k, name in enumerate(STAGES):
        if k == active and error:
            cls, mark = "error", "!"
        elif k < done:
            cls, mark = "done", "✓"
        elif k == active:
            cls, mark = "active", str(k + 1)
        else:
            cls, mark = "todo", str(k + 1)
        items.append(f'<li class="{cls}"><span class="dot">{mark}</span><span class="name">{name}</span></li>')
    t = f'<span class="t">已經過 {elapsed // 60} 分 {elapsed % 60:02d} 秒</span>' if elapsed is not None else ""
    note_html = f'<p class="sm-note{" err" if error else ""}">{escape(note)}{t}</p>' if note else ""
    return f'<div class="sm-stepper"><ol>{"".join(items)}</ol>{note_html}</div>'

def section(num, title, hint=""):
    return gr.HTML(f'<div class="sm-step"><span class="num">{num}</span><div><h2>{title}</h2>'
                   f'{f"<p>{hint}</p>" if hint else ""}</div></div>')

def lib_label():
    if LIBRARY["emb"] is None:
        return '<span class="sm-pill todo">尚未載入照片庫</span>'
    return f'<span class="sm-pill ok">✓ 已載入 {len(LIBRARY["paths"])} 張照片</span>'

HERO = f"""<div id="sm-hero"><div class="kicker">SPOKEN MEMORY · 口述記憶</div>
<h1>把長輩的台語錄音，整理成可以保存的故事</h1>
<p>錄一段話，系統會辨識內容、依話題分成幾個故事、寫成文字，並從照片庫推薦配圖。最後由家人對照原音校對、挑選照片，再匯出可以列印的頁面。</p>
<div class="chips"><span>Breeze ASR 26</span><span>Qwen3 4B</span><span>Qwen3-VL-Embedding 2B</span><span class="ver">{escape(NOTEBOOK_VERSION)}</span></div></div>"""

# ---------- 動作 ----------
def ui_load_library(zip_file):
    if not zip_file:
        return '<span class="sm-pill err">請先選擇照片 ZIP</span>'
    try:
        zp = Path(zip_file)
        dest = WORK_ROOT / "ui_photo_library" / f"{zp.stem}_{zp.stat().st_size}"
        set_library(unzip_photos(zp, dest))
        return lib_label()
    except Exception as e:
        traceback.print_exc()
        return f'<span class="sm-pill err">照片庫載入失敗：{escape(str(e))}</span>'

N_SLOT = 7   # 每個故事區塊的元件數：box, head, title, draft, gallery, picks, detail

def slot_updates(stories):
    ups = []
    for i in range(MAX_STORIES_UI):
        if stories and i < len(stories):
            st = stories[i]
            cands = st.get("photo_candidates", [])
            head = (f'<div class="sm-head"><span class="badge">故事 {i + 1}</span>'
                    f'<span class="time">錄音約 {st["time"][0]}–{st["time"][1]}</span>'
                    f'<span class="query">照片依據：{escape(st.get("photo_event", ""))}｜{escape(st.get("photo_query", ""))}</span>'
                    + "".join(f'<span class="warn">⚠️ {escape(n)}</span>' for n in st.get("checks", []))
                    + '</div>')
            choices = [(f"#{k + 1} {Path(c['path']).stem}", c["path"]) for k, c in enumerate(cands)]
            detail = (f"【事實清單】\n{st.get('facts') or '（直接寫模式不列事實）'}\n\n【逐字稿原文】\n{st['source']}")
            ups += [gr.update(visible=True), head, st["title"], st["draft"],
                    [(c["path"], f"#{k + 1} · {c['score']:.2f}") for k, c in enumerate(cands)],
                    gr.update(choices=choices, value=[cands[0]["path"]] if cands else []),
                    detail]
        else:
            ups += [gr.update(visible=False), "", "", "", [], gr.update(choices=[], value=[]), ""]
    return ups

def no_change():
    return [gr.update() for _ in range(MAX_STORIES_UI * N_SLOT)]

def ui_run(audio, content_mode, draft_method, top_k):
    """在背景執行緒跑整條流程，前景每 1.5 秒回報一次進度。"""
    lines = []
    log = make_logger(lines)
    t0 = time.time()
    prog = {"active": 0, "done": 0, "note": "", "error": False}
    result = {}

    def view(**kw):
        p = {**prog, **kw}
        return stepper_html(p["active"], p["done"], p["note"], p["error"], int(time.time() - t0))

    def pack(progress_html, state=None, transcript=gr.update(), empty=gr.update(), slots=None):
        return (progress_html, "\n".join(lines), state, transcript, empty, *(slots if slots is not None else no_change()))

    if not audio:
        yield pack(stepper_html(0, 0, "請先在上方錄音或上傳音檔。", error=True)); return
    if LIBRARY["emb"] is None:
        yield pack(stepper_html(0, 0, "請先在上方載入照片庫。", error=True)); return

    def on_step(i, note, segments=None):
        if segments is not None:
            result["segments"] = segments   # 辨識一完成就先顯示逐字稿
        prog.update(active=i, done=i, note=note)

    def work():
        try:
            result["segments"], result["stories"] = run_pipeline(audio, content_mode, draft_method, top_k, log, on_step)
            log("✅ 全部完成。")
            prog.update(active=-1, done=4, note="全部完成！請在下方校對文字、挑選照片，再按「匯出」。")
        except Exception as e:
            traceback.print_exc()
            log(f"❌ 發生錯誤：{e}")
            prog.update(error=True, note=f"發生錯誤：{e}（詳細紀錄在下方，或回 Colab 看這一格的輸出）")

    th = threading.Thread(target=work, daemon=True)
    th.start()
    yield pack(view(), transcript="", empty=gr.update(visible=True), slots=slot_updates(None))
    sent_transcript = False
    while th.is_alive():
        time.sleep(1.5)
        tr = gr.update()
        if "segments" in result and not sent_transcript:
            tr, sent_transcript = timestamped(result["segments"]), True
        yield pack(view(), transcript=tr)
    tr = timestamped(result["segments"]) if "segments" in result and not sent_transcript else gr.update()
    if "stories" in result:
        state = {"stories": result["stories"], "segments": result["segments"], "content_mode": content_mode,
                 "draft_method": draft_method, "top_k": int(top_k)}
        yield pack(view(), state=state, transcript=tr, empty=gr.update(visible=False), slots=slot_updates(result["stories"]))
    else:
        yield pack(view(), transcript=tr)

def make_toggle(i):
    """點圖庫裡的照片：選取或取消（同步到下方勾選框）。"""
    def toggle(picks, state, evt: gr.SelectData):
        if not state or i >= len(state["stories"]):
            return gr.update()
        idx = evt.index if isinstance(evt.index, int) else evt.index[0]
        path = state["stories"][i]["photo_candidates"][idx]["path"]
        picks = list(picks or [])
        return [p for p in picks if p != path] if path in picks else picks + [path]
    return toggle

def ui_export(state, *vals):
    """vals 依序是每個故事的 (標題, 文字, 勾選的照片路徑清單)。"""
    if not state:
        return None, '<span class="sm-pill err">還沒有可以匯出的故事，請先按「開始整理」。</span>', ""
    try:
        stories = [dict(st) for st in state["stories"]]
        for i, st in enumerate(stories):
            title, text, picks = vals[i * 3: i * 3 + 3]
            order = [c["path"] for c in st["photo_candidates"]]
            st["final_title"] = (title or st["title"]).strip()
            st["final_text"] = (text or st["draft"]).strip()
            st["final_photos"] = [p for p in order if p in (picks or [])]   # 依推薦順序排列
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out_dir = WORK_ROOT / "ui_output" / stamp
        html_path, zip_path = export_all(
            stories, state["segments"], out_dir,
            WORK_ROOT / "ui_output" / f"Spoken_Memory_{NOTEBOOK_TAG}_{stamp}.zip",
            {"content_mode": state["content_mode"], "draft_method": state["draft_method"],
             "top_k": state["top_k"], "source": "gradio"})
        n_photo = sum(len(st["final_photos"]) for st in stories)
        preview = f'<iframe class="sm-preview" srcdoc="{escape(html_path.read_text(encoding="utf-8"), quote=True)}"></iframe>'
        return ([str(html_path), str(zip_path)],
                f'<span class="sm-pill ok">✓ 已匯出 {len(stories)} 個故事、{n_photo} 張照片。下載 story.html，用瀏覽器打開就能列印。</span>',
                preview)
    except Exception as e:
        traceback.print_exc()
        return None, f'<span class="sm-pill err">匯出失敗：{escape(str(e))}</span>', ""

# ---------- 版面 ----------
try:
    demo.close()   # 重跑這格時先關掉舊的網頁
except Exception:
    pass

with gr.Blocks(title="Spoken Memory 口述記憶", **BLOCKS_STYLE) as demo:
    state = gr.State(None)
    gr.HTML(HERO)

    with gr.Row(equal_height=True):
        with gr.Column(elem_classes="sm-card"):
            section(1, "照片庫", "上傳一個裝著 JPG／PNG 的 ZIP 檔。第一次載入 200 張約需幾分鐘，之後會用快取。")
            lib_zip = gr.File(label="照片庫 ZIP", file_types=[".zip"], type="filepath", height=150)
            with gr.Row():
                lib_btn = gr.Button("載入照片庫", variant="secondary")
            lib_status = gr.HTML(lib_label())
        with gr.Column(elem_classes="sm-card"):
            section(2, "錄音", "按麥克風直接錄，或上傳一段 MP3／WAV／M4A。")
            audio_in = gr.Audio(label="台語錄音", sources=["upload", "microphone"], type="filepath")
            with gr.Accordion("整理方式（通常不用改）", open=False):
                mode_in = gr.Radio(label="內容類型", value=CONTENT_MODE,
                                   choices=[("長者口述回憶", "life_story"), ("文章朗讀測試", "reading")])
                method_in = gr.Radio(label="草稿寫法", value=DRAFT_METHOD,
                                     choices=[("先列事實再寫", "facts_first"), ("直接寫", "direct")])
                topk_in = gr.Slider(label="每個故事推薦幾張照片", minimum=3, maximum=8, step=1, value=TOP_K)

    run_btn = gr.Button("開始整理", variant="primary", size="lg", elem_id="sm-run")

    with gr.Column(elem_classes="sm-card"):
        progress = gr.HTML(stepper_html(note="準備好照片庫和錄音後，按「開始整理」。兩個故事大約需要 5～10 分鐘。"))
        with gr.Accordion("詳細進度紀錄", open=False):
            log_box = gr.Textbox(show_label=False, lines=8, interactive=False)
        with gr.Accordion("語音辨識逐字稿（含時間，校對時對照原音用）", open=False):
            transcript_out = gr.Textbox(show_label=False, lines=12, interactive=False)

    with gr.Column(elem_classes="sm-card"):
        section(3, "校對文字、挑選照片", "對照原音修改文字。點照片可以選取或取消，可以複選，也可以都不選。")
        empty = gr.HTML('<div class="sm-empty">整理完成後，故事會出現在這裡。</div>')
        slots = []
        for i in range(MAX_STORIES_UI):
            with gr.Column(visible=False, elem_classes="sm-story") as box:
                head = gr.HTML()
                with gr.Row():
                    with gr.Column(scale=3):
                        title = gr.Textbox(label="標題")
                        draft = gr.Textbox(label="故事內容（可以直接修改）", lines=14, max_lines=40)
                    with gr.Column(scale=2):
                        gallery = gr.Gallery(label="推薦照片（點一下選取／取消；數字是相似度）", columns=2, height=430,
                                             object_fit="cover", allow_preview=False)
                        picks = gr.CheckboxGroup(label="已選的照片", choices=[])
                with gr.Accordion("參考資料：事實清單與逐字稿原文", open=False):
                    detail = gr.Textbox(show_label=False, lines=10, interactive=False)
            slots.append((box, head, title, draft, gallery, picks, detail))

    with gr.Column(elem_classes="sm-card"):
        section(4, "匯出", "產生可以直接列印的 story.html，以及包含全部中間結果的 ZIP。")
        export_btn = gr.Button("匯出 HTML", variant="primary")
        export_status = gr.HTML()
        export_files = gr.File(label="下載", file_count="multiple", interactive=False)
        with gr.Accordion("預覽匯出的頁面", open=True):
            preview = gr.HTML()

    slot_outputs = [c for s in slots for c in s]
    lib_btn.click(ui_load_library, inputs=lib_zip, outputs=lib_status)
    demo.load(lib_label, outputs=lib_status)   # 每次打開網頁都顯示目前的照片庫（前面步驟載入的也算）
    run_btn.click(ui_run, inputs=[audio_in, mode_in, method_in, topk_in],
                  outputs=[progress, log_box, state, transcript_out, empty, *slot_outputs],
                  concurrency_limit=1)
    for i, s in enumerate(slots):
        s[4].select(make_toggle(i), inputs=[s[5], state], outputs=s[5])
    export_btn.click(ui_export, inputs=[state, *[c for s in slots for c in (s[2], s[3], s[5])]],
                     outputs=[export_files, export_status, preview])

demo.queue()
demo.launch(share=SHARE_LINK, debug=True, allowed_paths=[str(WORK_ROOT)], **LAUNCH_STYLE)
''')

md(r'''
## 常見問題

- **安裝那一格跑完就「當機」或「重新啟動」**：正常，這是故意自動重新啟動；重新連上後再執行一次（網頁版：再按「全部執行」）。
- **`Library libcublas.so.12 is not found`**：Breeze 在設定好 `LD_LIBRARY_PATH` 的子程序執行，通常不會遇到；遇到請刪除 `/content/.spoken_memory_deps_v2` 後重新執行安裝那一格。
- **`metadata_errors` TypeError**：固定 `av==17.1.0`，安裝後要重新啟動工作階段（安裝格會自動做）。
- **辨識結果句子被截掉**：把設定裡的 `USE_VAD` 改成 `False` 再跑。
- **只切出一個故事**：錄音裡話題不明顯時正常；也可能是模型輸出格式不合格（逐步執行版會印出模型原始輸出）。
- **`Qwen3VLEmbedder` 匯入或載入失敗**：確認安裝格的 `git clone` 成功；若是 `dtype` 參數報錯，改成 `torch_dtype=torch.float16`。
- **GPU 記憶體不足**：照片配對前先 `del qwen_model; torch.cuda.empty_cache()`；或把 `max_pixels` 調小。
- **想比較兩種草稿寫法**：在網頁「整理方式」切換「草稿寫法」再按一次「開始整理」。
- **最後一格一直顯示執行中**：正常，網頁伺服器在跑；按停止鈕才會結束。
- **網頁按了沒反應或顯示 Error**：看進度條下方的錯誤說明，或回到 Colab 看最後一格印出的錯誤訊息。
- **網址打不開**：公開連結有有效期限（看最後一格印出的訊息），而且 Colab 工作階段斷線就失效；重跑最後一格會產生新網址。
- **辨識與 AI 整理都可能出錯**：定稿前一定要對照原音，由講述者確認。
''')

def render(kind):
    cells, n = [], 0
    for ctype, src, only in RAW:
        if only not in (None, kind):
            continue
        src = src.replace("@@VER@@", VER).replace("@@DATE@@", DATE).replace("@@REPO_URL@@", REPO_URL)
        if "@@N@@" in src:
            n += 1
            src = src.replace("@@N@@", str(n))
        src = src.replace("@@P@@", str(n))
        cell = {"cell_type": ctype, "metadata": {}, "source": src.splitlines(keepends=True)}
        if ctype == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {"cells": cells, "metadata": {
                "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                "kernelspec": {"display_name": "Python 3", "name": "python3"},
                "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}

for kind, out in zip(("full", "web"), sys.argv[1:3]):
    nb = render(kind)
    json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{kind}: {out} cells: {len(nb['cells'])}")
