# -*- coding: utf-8 -*-
"""彈詞工作台 · 雲端版（Streamlit Cloud）
對照閱讀：人工標點 vs 模型標點 · 校記聯動 · 說書朗讀＋古箏配樂
現場辨識：PP-OCRv4 行級 OCR（onnxruntime CPU，全本機推理，頁圖不上傳）
"""
import os, sys, json, base64
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "yuchuanyuan"
AUDIO = ROOT / "assets" / "audio" / "bg_loop.wav"

st.set_page_config(layout="wide", page_title="彈詞工作台 · 明清刻本智能校訂")

st.markdown("""<style>
.stApp { background:#ded3ba; font-size:24px; color:#14110d; }
.stApp div, .stApp p, .stApp span, .stApp label, .stApp li,
.stApp button, .stApp input { font-size: 24px !important; }
.stApp h1 { font-size: 44px !important; }
.stApp h2 { font-size: 34px !important; }
.stApp * { font-family:'KaiTi','楷体','STKaiti',serif; }
h1, h2, h3 { color:#1c1a17 !important; font-weight:bold; }
.stApp p, .stApp label { color:#14110d; opacity:1; }
[data-testid="stCaptionContainer"], [data-testid="stText"] {
  font-size: 24px !important; color:#4a4238 !important; opacity:1 !important;
}
[data-testid="stSidebar"] { background:#f7f1e1; border-right:3px solid #2f2318; }
[data-testid="stSidebar"] * { color:#14110d; }
[data-testid="stSidebar"] .stRadio label { font-size: 26px !important; }
[data-testid="stFileUploaderDropzone"] {
  min-height: 280px; background:#f7f1e1;
  border: 2.5px dashed rgba(168,52,31,.55); outline:1px dashed rgba(168,52,31,.25);
  outline-offset: 5px; border-radius: 6px;
}
[data-testid="stFileUploaderDropzone"] button {
  background:#a8341f; color:#fdf3e6; border:none; font-size:26px;
  padding:10px 34px; letter-spacing:3px; white-space:nowrap;
  overflow:hidden; min-width:200px; text-align:center;
}
[data-testid="stFileUploaderDropzone"] svg { width:44px; height:44px; }
[data-testid="stFileUploaderDropzoneInstructions"] { display:none; }
[data-testid="stFileUploaderDropzone"] [data-testid="stIconMaterial"] { display:none; }
[data-testid="stFileUploaderDropzone"] button p {
  color:#fdf3e6 !important; font-size:26px !important; white-space:nowrap; margin:0;
}
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChip"]) {
  min-height:0; background:transparent; border:1.5px solid #c49a78;
  outline:none; padding:6px 12px;
}
[data-testid="stFileChip"] { background:#f7f1e1; border:1px solid #c49a78; border-radius:6px; }
[data-testid="stFileChip"] * { font-size:20px !important; color:#4a4238 !important; }
[data-testid="stFileChip"] svg { width:20px; height:20px; color:#8a7f6e; }
[data-testid="stFileChipDeleteBtn"] button {
  background:transparent !important; color:#8a7f6e !important; min-width:0 !important;
  padding:2px 8px !important; border:1px solid #c49a78 !important; border-radius:4px !important;
}
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChip"]) > span > button,
[data-testid="stFileChips"] button:not([data-testid="stFileChipDeleteBtn"] button) { display:none; }
.panel { background:#fbf7ea; border:2.5px solid #2f2318; border-radius:8px;
  padding:24px 28px; font-size:27px !important; line-height:2.15;
  color:#14110d; font-weight:600; letter-spacing:.04em; min-height:200px; }
.panel .pt { font-size:24px !important; color:#a8341f; letter-spacing:5px;
  font-weight:600; margin-bottom:12px; }
.panel .pm { color:#a8341f; font-weight:700; }
.panel .dim { color:#8a7f6e; border-bottom:2px dotted #8a7f6e; }
.stExpander { border:1.5px solid #c49a78; border-radius:6px; background:#f7f1e1; }
.stButton>button { font-size:26px; }
</style>""", unsafe_allow_html=True)


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;")


@st.cache_data
def load_manifest():
    return json.load(open(DATA / "manifest.json", encoding="utf-8"))


@st.cache_data
def load_music_b64():
    with open(AUDIO, "rb") as f:
        return base64.b64encode(f.read()).decode()


@st.cache_data
def load_page(page):
    return json.load(open(DATA / "pages" / ("p%04d.json" % page), encoding="utf-8"))


# ═══════════ 現場辨識（行級 OCR，雲端版） ═══════════
@st.cache_resource
def load_ocr():
    import onnxruntime as ort
    base = ROOT / "assets" / "models"
    det = ort.InferenceSession(str(base / "ch_PP-OCRv4_det_infer.onnx"),
                               providers=["CPUExecutionProvider"])
    rec = ort.InferenceSession(str(base / "ch_PP-OCRv4_rec_infer.onnx"),
                               providers=["CPUExecutionProvider"])
    chars = ["blank"] + open(base / "dict.txt", encoding="utf-8").read().split("\n")
    chars = [c.replace("\r", "") for c in chars if c.replace("\r", "") != ""] + [" "]
    return det, rec, chars


def ocr_lines(img: Image.Image, det, rec, chars):
    """行級 OCR：det(DB) → rec(CTC)。返回 [(text, box)]"""
    import cv2
    a = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    H, W = a.shape[:2]
    sc = min(960 / W, 960 / H, 1)
    w = max(32, int(round(W * sc / 32) * 32)); h = max(32, int(round(H * sc / 32) * 32))
    im = cv2.resize(a, (w, h)).astype(np.float32) / 255
    im = (im - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    x = np.ascontiguousarray(im.transpose(2, 0, 1)[None], np.float32)
    prob = det.run(None, {det.get_inputs()[0].name: x})[0][0, 0]
    mask = (prob > 0.3).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((11, 25), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes = [s for s in stats[1:] if s[2] > 18 and s[3] > 5]
    inv = 1.0 / (w / W)
    out = []
    for s in boxes:
        bx, by, bw, bh = int(s[0]), int(s[1]), int(s[2]), int(s[3])
        crop = a[max(0, int(by * inv)):int((by + bh) * inv),
                 max(0, int(bx * inv)):int((bx + bw) * inv)]
        if crop.size == 0:
            continue
        ch, cw = crop.shape[:2]
        rw = max(8, min(320, int(round(48 * cw / ch))))
        rs = cv2.resize(crop, (rw, 48)).astype(np.float32) / 255
        rs = (rs - 0.5) / 0.5
        rx = np.ascontiguousarray(rs.transpose(2, 0, 1)[None], np.float32)
        o = rec.run(None, {rec.get_inputs()[0].name: rx})[0]
        L, C = o.shape[1], o.shape[2]
        idx = o[0].argmax(axis=1)
        txt, last = [], -1
        for t in range(L):
            if idx[t] != last and idx[t] > 0:
                txt.append(chars[idx[t]] if idx[t] < len(chars) else "?")
            last = idx[t]
        s = "".join(txt).strip()
        if s:
            out.append((s, (int(bx * inv), int(by * inv), int(bw * inv), int(bh * inv))))
    return out


tab = st.sidebar.radio("功能", ["現場辨識（雲端 OCR）", "對照閱讀（標點對比＋校記＋朗讀）", "說明"])

if tab.startswith("現場"):
    st.title("現場辨識 · 瀏覽器外同款 OCR（雲端 CPU 推理）")
    st.caption("拖入任意古刻本/排印本扫描页 → 行級檢測＋識別，全部在雲端伺服器推理，頁圖僅在本次會話內處理。雲端簡版不含字格級切分與 p10 模型標點（模型權重 400MB，僅完整本地版支持）。")
    up = st.file_uploader("　", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    if up is not None:
        import tempfile
        tmp = os.path.join(tempfile.gettempdir(), "cloud_page.png")
        open(tmp, "wb").write(up.getvalue())
        img = Image.open(tmp).convert("RGB")
        st.image(img, width=320, caption="原頁")
        with st.spinner("檢測＋識別中（雲端 CPU，約 10-40 秒）…"):
            det, rec, chars = load_ocr()
            lines = ocr_lines(img, det, rec, chars)
        vis = img.copy(); dr = ImageDraw.Draw(vis)
        for s, (x0, y0, bw, bh) in lines:
            dr.rectangle([x0, y0, x0 + bw, y0 + bh], outline="#a8341f", width=2)
        st.image(vis, width=420, caption=f"檢出 {len(lines)} 行")
        st.markdown("<div class='panel'><div class='pt'>識別結果（按行序）</div>" +
                    "".join(f"<div>{esc(s)}</div>" for s, _ in lines) + "</div>",
                    unsafe_allow_html=True)

elif tab.startswith("對照"):
    mf = load_manifest()
    st.title("對照閱讀 · 人工標點 vs 模型標點 ＋ 校記 ＋ 說書朗讀")
    labels = [f"p{m['page']}（第{i+1}頁）" for i, m in enumerate(mf["pages"])]
    sel = st.sidebar.selectbox("選頁", labels, index=0)
    meta = mf["pages"][labels.index(sel)]
    pg = load_page(meta["page"])
    layout = st.sidebar.radio("展示方式", ["人工標點", "模型標點", "並排對照"], horizontal=True)
    c1, c2 = st.columns([1, 1.15])
    with c1:
        im = Image.open(DATA / meta["img"])
        if st.checkbox("顯示字格框", value=False):
            dr = ImageDraw.Draw(im)
            for ch in pg["chars"]:
                dr.rectangle([ch["x"], ch["y"], ch["x"] + ch["w"], ch["y"] + ch["h"]],
                             outline="#a8341f", width=1)
        st.image(im, width=400)
    note_refs = []
    ci = 0
    for ti, t in enumerate(pg["tokens"]):
        if t["r"] >= 0:
            ch = pg["chars"][ci] if ci < len(pg["chars"]) else None
            ci += 1
            if ch and ch.get("n") is not None:
                note_refs.append({"ti": ti, "cc": ci - 1, "n": ch["n"], "ch": ch})
    notes = mf.get("notes", [])
    sel_note = None
    if note_refs:
        opts = [f"原字「{it['ch']['ch']}」→「{notes[it['n']]['np'] if it['n'] < len(notes) else '?'}」"
                for it in note_refs]
        pick = st.selectbox(f"校記（本頁 {len(note_refs)} 條，點選展開證據並定位）",
                            ["（選擇校記）"] + opts)
        if pick.startswith("原字"):
            sel_note = note_refs[opts.index(pick)]
    with c2:
        def render(token_list, hi_tok=None, hi_c=None):
            html, ci2 = [], 0
            for ti, t in enumerate(token_list):
                c = t["c"].replace("&", "&amp;").replace("<", "&lt;")
                if t["r"] < 0:
                    html.append(f"<span class='pm'>{c}</span>")
                else:
                    my = ci2; ci2 += 1
                    hit = (hi_tok is not None and ti == hi_tok) or (hi_c is not None and my == hi_c)
                    if hit:
                        html.append(f"<span style='background:#a8341f;color:#fdf3e6;font-weight:700'>{c}</span>")
                    elif t.get("v"):
                        html.append(f"<span class='dim'>{c}</span>")
                    else:
                        html.append(c)
            return "".join(html)
        hi_tok = sel_note["ti"] if sel_note else None
        hi_c = sel_note["cc"] if sel_note else None
        if layout == "並排對照":
            st.markdown(f"<div class='panel'><div class='pt'>人工標點 · 1987 整理本（印刷）</div>{render(pg['tokens'], hi_tok, hi_c)}</div>",
                        unsafe_allow_html=True)
            st.markdown(f"<div class='panel' style='margin-top:18px'><div class='pt'>模型標點 · p10 自訓模型（插入 {sum(1 for t in pg.get('tokens_m', []) if t['r'] < 0)} 處）</div>{render(pg.get('tokens_m') or [], None, hi_c)}</div>",
                        unsafe_allow_html=True)
        else:
            toks = pg["tokens"] if layout == "人工標點" else pg.get("tokens_m") or []
            st.markdown(f"<div class='panel'><div class='pt'>{layout}</div>{render(toks, hi_tok, hi_c)}</div>",
                        unsafe_allow_html=True)
    if sel_note:
        nt = notes[sel_note["n"]]
        st.success(f"校記證據：刻本作「{nt['kb']}」 ↔ 整理本作「{nt['np']}」"
                   f"（雙源對校 D-⑥ 口徑：異文只判字義，刻本側以掃描件實際字形為準）")
    st.caption("淡色虛線底 = 未對齊字（s2t 兜底）；朱色 = 標點。人工標點為 1987 整理本印刷標點（經 OCR 讀出）；模型標點由自訓 p10 雙頭模型推理。")

    st.subheader("說書朗讀 · 七言格律停頓（2/2/3）＋ 古箏配樂")
    read_toks = pg["tokens"] if layout != "模型標點" else (pg.get("tokens_m") or pg["tokens"])
    sents, cur = [], []
    for t in read_toks:
        cur.append(t["c"])
        if t["c"] in "。！？；" or t is read_toks[-1]:
            sents.append("".join(cur)); cur = []
    sents = [s for s in sents if s.strip()]
    spans = "".join(f'<span id="ns{i}">{esc(s)}</span>' for i, s in enumerate(sents))
    comp = f"""
<div style="background:#fbf7ea;border:2px solid #2f2318;border-radius:8px;padding:16px 20px">
<button id="nplay" style="background:#a8341f;color:#fdf3e6;border:none;border-radius:20px;
  padding:8px 26px;font-size:20px;cursor:pointer;font-family:'KaiTi','楷体',serif">▶ 開始朗讀</button>
<button id="nstop" style="background:#4a4238;color:#fdf3e6;border:none;border-radius:20px;
  padding:8px 20px;font-size:18px;cursor:pointer;margin-left:10px;font-family:'KaiTi','楷体',serif">■ 停止</button>
<span id="nst" style="margin-left:14px;color:#4a4238;font-size:16px">配樂自動避讓人聲</span>
<div id="ntext" style="margin-top:12px;font-size:22px;line-height:2.1;color:#1c1a17">{spans}</div></div>
<script>
const SENTS = {json.dumps(sents, ensure_ascii=False)};
const MUSIC = "data:audio/wav;base64,{load_music_b64()}";
const bg = new Audio(MUSIC); bg.loop = true; bg.volume = 0.45;
let playing = false;
function addMeter(t) {{
  const H = /[\\u4e00-\\u9fff]/; let out = "", buf = "";
  const flush = () => {{ if (!buf) return;
    const g = Math.floor(buf.length / 7);
    if (g === 0) {{ out += buf; buf = ""; return; }}
    for (let i = 0; i < g; i++) {{ const s7 = buf.slice(i*7, i*7+7);
      out += s7.slice(0,2) + "，" + s7.slice(2,4) + "，" + s7.slice(4); }}
    out += buf.slice(g*7); buf = ""; }};
  for (const ch of t) {{ if (H.test(ch)) buf += ch; else {{ flush(); out += ch; }} }}
  flush(); return out;
}}
function pickVoice() {{
  const vs = speechSynthesis.getVoices().filter(v => /^zh|cmn/i.test(v.lang));
  return vs.find(v => /Yunjian|云健|Yunxi|云希|Kangkang|康康/.test(v.name)) || vs[0] || null;
}}
function speak(text, si) {{ return new Promise(res => {{
  const u = new SpeechSynthesisUtterance(addMeter(text));
  const v = pickVoice(); if (v) u.voice = v;
  u.lang = v ? v.lang : "zh-CN"; u.rate = 0.92 + 0.05*(si%2); u.volume = 1;
  u.pitch = 0.98 + 0.07*(si%3) - (/[。！？]/.test(text.slice(-1)) ? 0.04 : 0);
  bg.volume = 0.10;
  let done=false, started=false;
  const fin = () => {{ if(!done){{done=true;clearTimeout(w1);clearTimeout(w2);bg.volume=0.45;res();}}}};
  const w1 = setTimeout(() => {{ if(!started) fin(); }}, 1500);
  const w2 = setTimeout(fin, 1500 + text.length*220 + 2000);
  u.onstart = () => {{ started = true; const el=document.getElementById("ns"+si);
    if(el) el.style.background="rgba(168,52,31,.16)"; }};
  u.onend = () => {{ fin(); const el=document.getElementById("ns"+si);
    if(el) el.style.background=""; }};
  u.onerror = fin; speechSynthesis.speak(u); }}); }}
document.getElementById("nplay").onclick = async () => {{
  if (playing) return; playing = true;
  document.getElementById("nst").innerText = "朗讀中…";
  bg.play().catch(()=>{{}}); speechSynthesis.cancel();
  await new Promise(r=>setTimeout(r,180));
  for (let i=0;i<SENTS.length && playing;i++) {{
    await speak(SENTS[i], i);
    await new Promise(r=>setTimeout(r, /[。！？]/.test(SENTS[i].slice(-1)) ? 420 : 180));
  }}
  playing=false; bg.volume=0.45; document.getElementById("nst").innerText="朗讀完畢";
}};
document.getElementById("nstop").onclick = () => {{ playing=false; speechSynthesis.cancel(); bg.pause();
  document.getElementById("nst").innerText="已停止";
  document.querySelectorAll("[id^=ns]").forEach(e=>e.style.background=""); }};
</script>"""
    st.components.v1.html(comp, height=460)

else:
    st.title("說明 · 技術路線")
    st.markdown("""
**五階段流水線**：取像 → 製底（字格級 OCR）→ 章目 → 定字（雙源對校）→ 加標（格律標點）

| 障礙 | 解法 | 本工作台對應 |
|---|---|---|
| 載體障礙 | 字格級幾何：版框/分欄/切格，每字帶頁圖坐標 | 現場辨識（完整版） |
| 文本障礙 | 雙頭 BERT 在七言格律候選位上判別標點（F1 0.9581） | 模型標點對照 |
| 數據障礙 | 唯一 4-gram + LIS 對齊 → 雙源對校 + 校記 | 校記層 |

**雲端簡版說明**：受模型權重體積限制（p10 標點模型 409MB、BERT 333MB），
雲端版以預生成的模型標點結果展示對照與校記；**p10 現場推理與字格級管線僅在完整本地版**。
    """)
