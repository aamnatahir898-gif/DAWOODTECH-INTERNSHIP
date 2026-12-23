import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import timm
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision import transforms as tv

st.set_page_config(page_title="LeafDoc", page_icon="🌿",
                   layout="wide", initial_sidebar_state="expanded")

BASE = Path(__file__).parent
ARTIFACTS = BASE / "artifacts"
ADVICE_FILE = BASE / "data" / "advice.json"
BACKGROUND = BASE / "assets" / "background.jpg"    # optional
IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_FILE = ARTIFACTS / "leafdoc_v3_best.pt"

# Results from the v3 notebook. Update these only if the notebook is re-run.
# "answered" and "answered_acc" are for the threshold 0.79 (about 84% accuracy on answered photos
# on both validation and test data).
RESULTS = {
    "original": {"pv": 1.0000, "pd": 0.1875, "f1": 0.1159},
    "v2": {"pv": 0.9920, "pd": 0.4539, "f1": 0.2951},
    "deployed": {"pv": 0.9900, "pd": 0.6800, "f1": 0.5677,
                 "answered": 0.55, "answered_acc": 0.84},
}

THEME = {
    "M": "#6D1A2B", "MD": "#3E0B16", "CREAM": "#FBF5EF",
    "GOLD": "#C9A227", "INK": "#2B1B1F",
}

TEXT = {
    "en": {
        "brand": "ConvNeXt-Tiny, fine-tuned for field photos",
        "nav_diag": "Diagnose", "nav_adv": "Advice library",
        "nav_perf": "Model performance", "nav_how": "How it works",
        "tab_upload": "Upload photo", "tab_camera": "Take photo",
        "upload_label": "Leaf photo", "camera_label": "Take a leaf photo",
        "diag_kicker": "Diagnose", "diag_title": "Check a leaf",
        "start_hint": "Add a close, well-lit photo of one leaf to start.",
        "bad_file": "This file could not be opened as an image. Please upload a JPG, PNG, WEBP, BMP, TIFF or GIF photo.",
        "your_photo": "Your photo", "gradcam": "Where the model looked (Grad-CAM)",
        "not_sure": "Not sure. Please retake a close, well-lit photo of a single leaf.",
        "maybe": "Low-confidence possibilities (please verify with an expert)",
        "unreliable_title": "Field validation not passed",
        "unreliable": "This is a research prototype. Its answers on field photos can be wrong, even when the app is confident. Please confirm with a local agriculture expert before taking any action.",
        "confidence": "Confidence", "crop": "Crop",
        "treatment": "Treatment", "prevention": "Prevention",
        "other": "Other possible results",
        "no_advice": "Detailed advice for this disease is not available yet. Please consult your local agriculture extension officer.",
        "disclaimer": "This is guidance only. For serious or spreading disease, consult your local agriculture extension officer.",
        "ur_missing": "Urdu text is not available for this class yet. English is shown.",
        "adv_kicker": "Advice library", "adv_title": "Treatment and prevention",
        "adv_progress": "Advice written for {c} of {n} classes",
        "choose": "Choose a disease", "adv_missing": "Advice for this class is not written yet.",
        "adv_note": "Always follow the product label for fungicide choice and dose.",
        "perf_kicker": "Model performance", "perf_title": "Model comparison on lab and field test sets",
        "col_model": "Model", "col_pv": "PlantVillage test accuracy*",
        "col_pd": "PlantDoc test accuracy (field-style)", "col_f1": "PlantDoc macro F1",
        "row_base": "Original EfficientNet-B0",
        "row_v2": "Field-adapted EfficientNet-B0",
        "row_adapt": "Deployed: ConvNeXt-Tiny",
        "perf_note": "* Measured on a 1,000-image sample of the PlantVillage test split. PlantDoc test has 303 images.",
        "m_field": "Field accuracy (PlantDoc test)", "m_answered": "Photos answered (field, at threshold)",
        "m_thr": "Confidence threshold", "m_gate": "Field gate passed",
        "yes": "Yes", "no": "No",
        "limits_title": "Known limitations",
        "limits": [
            "Lab results (PlantVillage) are strong: about 99% on a 1,000-image test sample.",
            "Field results (PlantDoc, 303 test images) are much lower: about 68% accuracy.",
            "The 90% reliability target was not reached on field photos. At the current threshold, about 55% of field photos get an answer, and those answers are about 84% accurate.",
            "There is no not-a-leaf check yet, so a non-leaf photo can still get an answer.",
            "Treatment advice was drafted and must be verified by a qualified agronomist and the product label before use.",
            "This tool does not replace an expert. For serious disease, consult a local agriculture extension officer.",
        ],
        "how_kicker": "How it works", "how_title": "From a leaf photo to a diagnosis",
        "steps": [
            ("1. Capture", "Take a close, well-lit photo of one leaf, or upload an image file."),
            ("2. Analyse", "A ConvNeXt-Tiny model estimates the disease and its confidence."),
            ("3. Check confidence", "If confidence is below the threshold, the app says Not sure and lists the most likely possibilities for an expert to verify."),
            ("4. Explain and advise", "A Grad-CAM heatmap shows which part of the leaf the model used. Treatment and prevention advice appears in English or Urdu."),
        ],
    },
    "ur": {
        "brand": "ConvNeXt-Tiny، کھیت کی تصاویر کے لیے فائن ٹیون",
        "nav_diag": "تشخیص", "nav_adv": "مشورے",
        "nav_perf": "ماڈل کی کارکردگی", "nav_how": "یہ کیسے کام کرتا ہے",
        "tab_upload": "تصویر اپ لوڈ کریں", "tab_camera": "تصویر کھینچیں",
        "upload_label": "پتے کی تصویر", "camera_label": "پتے کی تصویر کھینچیں",
        "diag_kicker": "تشخیص", "diag_title": "پتے کی جانچ کریں",
        "start_hint": "شروع کرنے کے لیے ایک پتے کی قریب سے، روشنی میں لی گئی تصویر شامل کریں۔",
        "bad_file": "یہ فائل تصویر کے طور پر نہیں کھل سکی۔ براہ کرم JPG، PNG، WEBP، BMP، TIFF یا GIF تصویر اپ لوڈ کریں۔",
        "your_photo": "آپ کی تصویر", "gradcam": "ماڈل نے کہاں دیکھا (Grad-CAM)",
        "not_sure": "یقین نہیں۔ براہ کرم ایک پتے کی قریب سے، روشنی میں دوبارہ تصویر لیں۔",
        "maybe": "کم یقین والے ممکنہ نتائج (براہ کرم ماہر سے تصدیق کریں)",
        "unreliable_title": "کھیت کی تصدیق مکمل نہیں ہوئی",
        "unreliable": "یہ ایک تحقیقی پروٹوٹائپ ہے۔ کھیت کی تصاویر پر اس کے جواب غلط ہو سکتے ہیں، چاہے ایپ کو یقین ہو۔ کوئی عمل کرنے سے پہلے مقامی زرعی ماہر سے تصدیق کریں۔",
        "confidence": "یقین کی سطح", "crop": "فصل",
        "treatment": "علاج", "prevention": "بچاؤ",
        "other": "دیگر ممکنہ نتائج",
        "no_advice": "اس بیماری کا تفصیلی مشورہ ابھی دستیاب نہیں۔ براہ کرم مقامی زرعی افسر سے رابطہ کریں۔",
        "disclaimer": "یہ صرف رہنمائی ہے۔ سنگین یا پھیلتی ہوئی بیماری کے لیے مقامی زرعی افسر سے مشورہ کریں۔",
        "ur_missing": "اس کلاس کا اردو متن ابھی دستیاب نہیں۔ انگریزی دکھائی جا رہی ہے۔",
        "adv_kicker": "مشورے", "adv_title": "علاج اور بچاؤ",
        "adv_progress": "{n} میں سے {c} کلاسز کے مشورے دستیاب ہیں",
        "choose": "بیماری منتخب کریں", "adv_missing": "اس کلاس کا مشورہ ابھی نہیں لکھا گیا۔",
        "adv_note": "فنگسائیڈ کے انتخاب اور مقدار کے لیے ہمیشہ پروڈکٹ کے لیبل کی ہدایت پر عمل کریں۔",
        "perf_kicker": "ماڈل کی کارکردگی", "perf_title": "لیب اور کھیت کے ٹیسٹ سیٹ پر ماڈلز کا موازنہ",
        "col_model": "ماڈل", "col_pv": "PlantVillage ٹیسٹ درستگی*",
        "col_pd": "PlantDoc ٹیسٹ درستگی (کھیت جیسی تصاویر)", "col_f1": "PlantDoc میکرو F1",
        "row_base": "اصل EfficientNet-B0",
        "row_v2": "کھیت کے لیے ایڈاپٹ کیا گیا EfficientNet-B0",
        "row_adapt": "تعینات ماڈل: ConvNeXt-Tiny",
        "perf_note": "* PlantVillage ٹیسٹ سپلٹ سے 1,000 تصاویر کے نمونے پر ناپا گیا۔ PlantDoc ٹیسٹ میں 303 تصاویر ہیں۔",
        "m_field": "کھیت کی درستگی (PlantDoc ٹیسٹ)", "m_answered": "جواب دی گئی تصاویر (کھیت، موجودہ حد پر)",
        "m_thr": "یقین کی حد", "m_gate": "کھیت کی تصدیق",
        "yes": "ہاں", "no": "نہیں",
        "limits_title": "معلوم حدود",
        "limits": [
            "لیب کے نتائج (PlantVillage) مضبوط ہیں: 1,000 تصاویر کے ٹیسٹ نمونے پر تقریباً 99%۔",
            "کھیت کے نتائج (PlantDoc، 303 ٹیسٹ تصاویر) کم ہیں: تقریباً 68% درستگی۔",
            "کھیت کی تصاویر پر 90% قابلِ اعتماد ہدف پورا نہیں ہوا۔ موجودہ حد پر تقریباً 55% کھیت کی تصاویر کا جواب ملتا ہے، اور وہ جواب تقریباً 84% درست ہیں۔",
            "غیر پتے کی تصویر کی جانچ ابھی شامل نہیں، اس لیے غیر پتے کی تصویر پر بھی جواب آ سکتا ہے۔",
            "علاج کے مشورے مسودہ ہیں اور استعمال سے پہلے کسی مستند زرعی ماہر اور پروڈکٹ کے لیبل سے تصدیق ضروری ہے۔",
            "یہ ٹول ماہر کا متبادل نہیں۔ سنگین بیماری کے لیے مقامی زرعی افسر سے رابطہ کریں۔",
        ],
        "how_kicker": "یہ کیسے کام کرتا ہے", "how_title": "پتے کی تصویر سے تشخیص تک",
        "steps": [
            ("1۔ تصویر لیں", "ایک پتے کی قریب سے، روشنی میں تصویر کھینچیں، یا تصویر فائل اپ لوڈ کریں۔"),
            ("2۔ تجزیہ", "ConvNeXt-Tiny ماڈل بیماری اور اس کے یقین کی سطح کا اندازہ لگاتا ہے۔"),
            ("3۔ یقین جانچیں", "اگر یقین کی سطح حد سے کم ہو تو ایپ یقین نہیں کہتی اور ماہر کی تصدیق کے لیے سب سے ممکنہ نتائج دکھاتی ہے۔"),
            ("4۔ وضاحت اور مشورہ", "Grad-CAM نقشہ دکھاتا ہے کہ ماڈل نے پتے کے کس حصے کو دیکھا، اور علاج و بچاؤ کا مشورہ اردو یا انگریزی میں دکھایا جاتا ہے۔"),
        ],
    },
}

CSS = """
<style>
@keyframes fadeUp { from {opacity:0; transform:translateY(16px);} to {opacity:1; transform:none;} }
@keyframes sway { 0%,100% {transform:rotate(-4deg);} 50% {transform:rotate(4deg);} }
@keyframes pulseRing {
  0% {box-shadow:0 0 0 0 rgba(201,162,39,.5);}
  70% {box-shadow:0 0 0 12px rgba(201,162,39,0);}
  100% {box-shadow:0 0 0 0 rgba(201,162,39,0);}
}
.stApp { background: __BG__; background-attachment: fixed; }
.block-container {
  background: rgba(251,245,239,.97); border-radius: 20px;
  padding: 1.4rem 2rem 2.4rem; margin-top: 1rem; max-width: 1040px;
  box-shadow: 0 18px 50px rgba(0,0,0,.35); animation: fadeUp .6s ease-out both;
}
h1, h2, h3 { color: __M__ !important; font-family: Georgia, "Times New Roman", serif; }
p, li, span, label { color: __INK__; }

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, __MD__ 0%, __M__ 100%);
  border-right: 2px solid __GOLD__;
}
[data-testid="stSidebar"] * { color: __CREAM__ !important; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: .45rem; }
[data-testid="stSidebar"] [role="radiogroup"] > label {
  background: rgba(251,245,239,.07); border: 1px solid rgba(201,162,39,.5);
  border-radius: 14px; padding: .65rem 1rem; cursor: pointer;
  transition: transform .25s ease, background .25s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] > label:hover {
  background: rgba(201,162,39,.2); transform: translateX(6px);
}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
  background: __GOLD__; border-color: __GOLD__; box-shadow: 0 6px 18px rgba(0,0,0,.3);
}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) * {
  color: __MD__ !important; font-weight: 700;
}
[data-testid="stSidebar"] [role="radiogroup"] > label > div:first-child { display: none; }

.banner { border-radius: 18px; overflow: hidden; box-shadow: 0 10px 30px rgba(62,11,22,.35);
  margin-bottom: 1.2rem; animation: fadeUp .8s ease-out both; }
.banner svg { width: 100%; height: auto; display: block; }
.banner .leaf { transform-box: fill-box; transform-origin: 50% 100%; animation: sway 4s ease-in-out infinite; }
.banner .leaf.b { animation-delay: -1.3s; }
.banner .leaf.c { animation-delay: -2.6s; }

.card {
  background: #ffffff; border-left: 6px solid __M__; border-radius: 14px;
  padding: 1.1rem 1.3rem; margin: .8rem 0; box-shadow: 0 8px 22px rgba(62,11,22,.10);
  transition: transform .25s ease, box-shadow .25s ease; animation: fadeUp .5s ease-out both;
}
.card:hover { transform: translateY(-3px); box-shadow: 0 14px 30px rgba(62,11,22,.18); }
.card.warn { border-left-color: __GOLD__; background: #fffdf6; }
.card.alert { border-left-color: #B3261E; background: #fff5f4; }
.card.rtl { direction: rtl; text-align: right; line-height: 1.9;
  font-family: "Noto Naskh Arabic", "Segoe UI", Tahoma, sans-serif; }
.kicker { color: __GOLD__; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
  font-size: .78rem; margin: 0; }
.badge { display: inline-block; background: __M__; color: __CREAM__; padding: 5px 14px;
  border-radius: 999px; font-weight: 600; animation: pulseRing 2.2s infinite; }
.note { font-size: .85rem; color: #6b4b52; }

.stButton > button, .stDownloadButton > button {
  background: __M__; color: __CREAM__; border: 1px solid __GOLD__; border-radius: 12px;
  transition: transform .2s ease, background .2s ease;
}
.stButton > button:hover { transform: translateY(-2px); background: __MD__; }
[data-baseweb="tab"][aria-selected="true"] { color: __M__ !important; }
[data-baseweb="tab-highlight"] { background-color: __M__ !important; }
.stProgress > div > div > div > div { background: linear-gradient(90deg, __M__, __GOLD__) !important; }
</style>
"""


def inject_style():
    if BACKGROUND.exists():
        b64 = base64.b64encode(BACKGROUND.read_bytes()).decode()
        bg = (f"linear-gradient(160deg, rgba(62,11,22,.94), rgba(109,26,43,.90)), "
              f"url('data:image/jpeg;base64,{b64}')")
    else:
        bg = "linear-gradient(160deg, #3E0B16 0%, #6D1A2B 55%, #2B0A12 100%)"
    css = CSS.replace("__BG__", bg)
    for key, value in THEME.items():
        css = css.replace(f"__{key}__", value)
    st.markdown(css, unsafe_allow_html=True)


def banner_html():
    leaf = "M0,0 C40,-70 130,-70 170,0 C130,70 40,70 0,0 Z"
    return (
        '<div class="banner"><svg viewBox="0 0 1000 220" xmlns="http://www.w3.org/2000/svg">'
        '<defs>'
        '<linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#3E0B16"/><stop offset=".55" stop-color="#6D1A2B"/>'
        '<stop offset="1" stop-color="#2B0A12"/></linearGradient>'
        '<linearGradient id="leafGrad" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#C9A227"/><stop offset="1" stop-color="#7A9E5B"/></linearGradient>'
        '</defs>'
        '<rect width="1000" height="220" fill="url(#bgGrad)"/>'
        '<circle cx="860" cy="40" r="120" fill="#C9A227" opacity=".12"/>'
        f'<g transform="translate(120,150) scale(1.1) rotate(-20)"><g class="leaf a">'
        f'<path d="{leaf}" fill="url(#leafGrad)" opacity=".85"/></g></g>'
        f'<g transform="translate(300,190) scale(.8) rotate(15)"><g class="leaf b">'
        f'<path d="{leaf}" fill="#9BB97A" opacity=".55"/></g></g>'
        f'<g transform="translate(850,200) scale(1.3) rotate(-35)"><g class="leaf c">'
        f'<path d="{leaf}" fill="url(#leafGrad)" opacity=".7"/></g></g>'
        '<text x="500" y="105" text-anchor="middle" font-family="Georgia, serif" font-size="58" '
        'font-weight="700" fill="#FBF5EF">LeafDoc</text>'
        '<text x="500" y="150" text-anchor="middle" font-family="Segoe UI, sans-serif" font-size="20" '
        'fill="#C9A227" letter-spacing="3">PLANT DISEASE DETECTION</text>'
        '</svg></div>'
    )


TRANSFORM = tv.Compose([
    tv.ToTensor(),
    tv.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def load_config():
    """Read the config on every run (not cached), so a threshold change needs only a page refresh."""
    return json.loads((ARTIFACTS / "confidence_config.json").read_text(encoding="utf-8"))


def load_stain_reference():
    path = ARTIFACTS / "stain_reference.json"
    if path.exists():
        ref = json.loads(path.read_text(encoding="utf-8"))
        return np.array(ref["mean"], dtype=np.float32), np.array(ref["std"], dtype=np.float32)
    return None, None


def preprocess_image(rgb, mode, ref_mean, ref_std):
    """Must match the notebook exactly. 'none' returns the image unchanged."""
    if mode == "none":
        return rgb
    import cv2
    if mode in ("clahe_reinhard", "clahe_stain") and ref_mean is not None:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        flat = lab.reshape(-1, 3)
        m, s = flat.mean(axis=0), flat.std(axis=0) + 1e-6
        lab = (lab - m) / s * ref_std + ref_mean
        rgb = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    if mode in ("clahe", "clahe_reinhard", "clahe_stain"):
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        rgb = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)
    return rgb


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    class_names = json.loads((ARTIFACTS / "class_names.json").read_text(encoding="utf-8"))
    architecture = load_config().get("architecture", "convnext_tiny")
    model = timm.create_model(architecture, pretrained=False, num_classes=len(class_names))
    model.load_state_dict(torch.load(MODEL_FILE, map_location=DEVICE))
    model.to(DEVICE).eval()
    ref_mean, ref_std = load_stain_reference()
    return model, class_names, ref_mean, ref_std


@st.cache_data
def load_advice():
    if ADVICE_FILE.exists():
        return json.loads(ADVICE_FILE.read_text(encoding="utf-8"))
    return {}


def tr(lang, key):
    return TEXT[lang][key]


def pretty_label(label):
    crop, _, disease = label.partition("___")
    return f"{crop.replace('_', ' ')}: {disease.replace('_', ' ')}"


def card(html, lang="en", warn=False, alert=False):
    classes = "card"
    if alert:
        classes += " alert"
    elif warn:
        classes += " warn"
    if lang == "ur":
        classes += " rtl"
    return f'<div class="{classes}">{html}</div>'


def advice_field(entry, field, lang):
    """Return (text, language_used). Falls back to English when Urdu is missing."""
    block = entry.get(field, {})
    if lang == "ur" and block.get("ur"):
        return block["ur"], "ur"
    return block.get("en", ""), "en"


def load_image(source):
    """Open any image format Pillow supports. Returns None if the file is not an image."""
    try:
        image = Image.open(source)
        image.load()
        return image.convert("RGB")
    except Exception:
        return None


def predict(model, image, conf, ref_mean, ref_std):
    """Resize, preprocess (as in training), then run the model. Returns (input tensor, probabilities, image)."""
    rgb = np.asarray(image.resize((IMG_SIZE, IMG_SIZE)))
    rgb = preprocess_image(rgb, conf.get("preprocess", "none"), ref_mean, ref_std)
    x = TRANSFORM(Image.fromarray(rgb)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(x) / conf["temperature"], dim=1)[0].cpu().numpy()
    return x, probs, rgb


def make_heatmap(model, x, rgb):
    """Grad-CAM on the last ConvNeXt stage (ConvNeXt has no conv_head layer)."""
    rgb_float = rgb.astype(np.float32) / 255.0
    cam = GradCAM(model=model, target_layers=[model.stages[-1]])
    try:
        grayscale = cam(input_tensor=x, targets=None)[0]
    finally:
        cam.activations_and_grads.release()
    return show_cam_on_image(rgb_float, grayscale, use_rgb=True)


def page_diagnose(model, class_names, conf, ref_mean, ref_std, lang):
    st.markdown(banner_html(), unsafe_allow_html=True)
    st.markdown(f'<p class="kicker">{tr(lang, "diag_kicker")}</p>', unsafe_allow_html=True)
    st.markdown(f"### {tr(lang, 'diag_title')}")

    tab_upload, tab_camera = st.tabs([tr(lang, "tab_upload"), tr(lang, "tab_camera")])
    with tab_upload:
        uploaded = st.file_uploader(tr(lang, "upload_label"), label_visibility="collapsed")
    with tab_camera:
        captured = st.camera_input(tr(lang, "camera_label"), label_visibility="collapsed")

    source = captured or uploaded
    if source is None:
        st.markdown(card(tr(lang, "start_hint"), lang), unsafe_allow_html=True)
        if not conf.get("reliable", False):
            st.markdown(card(f"<b>{tr(lang, 'unreliable_title')}</b><br>{tr(lang, 'unreliable')}",
                             lang, alert=True), unsafe_allow_html=True)
        return

    image = load_image(source)
    if image is None:
        st.error(tr(lang, "bad_file"))
        return

    x, probs, rgb = predict(model, image, conf, ref_mean, ref_std)
    order = np.argsort(probs)[::-1]
    best = int(order[0])
    confidence = float(probs[best])

    if not conf.get("reliable", False):
        st.markdown(card(f"<b>{tr(lang, 'unreliable_title')}</b><br>{tr(lang, 'unreliable')}",
                         lang, alert=True), unsafe_allow_html=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.image(rgb, caption=tr(lang, "your_photo"), use_container_width=True)
    with col_right:
        st.image(make_heatmap(model, x, rgb), caption=tr(lang, "gradcam"),
                 use_container_width=True)

    # Not sure: show the most likely possibilities for an expert to check, without a diagnosis.
    if confidence < conf["confidence_threshold"]:
        st.markdown(card(f"<b>{tr(lang, 'not_sure')}</b>", lang, warn=True),
                    unsafe_allow_html=True)
        st.markdown(f"**{tr(lang, 'maybe')}**")
        for idx in order[:3]:
            st.progress(float(probs[idx]),
                        text=f"{pretty_label(class_names[idx])}: {probs[idx]:.0%}")
        return

    label = class_names[best]
    crop_name = label.split("___")[0].replace("_", " ")
    entry = load_advice().get(label)

    if entry:
        disease_txt, used_d = advice_field(entry, "disease", lang)
        treat, used_t = advice_field(entry, "treatment", lang)
        prev, used_p = advice_field(entry, "prevention", lang)
        body = (f'<h3 style="margin-top:0">{disease_txt}</h3>'
                f'<p><span class="badge">{tr(lang, "confidence")}: {confidence:.0%}</span></p>'
                f'<p><b>{tr(lang, "crop")}:</b> {crop_name}</p>'
                f'<p><b>{tr(lang, "treatment")}:</b><br>{treat}</p>'
                f'<p><b>{tr(lang, "prevention")}:</b><br>{prev}</p>')
        if lang == "ur" and "en" in (used_d, used_t, used_p):
            body += f'<p class="note">{tr(lang, "ur_missing")}</p>'
    else:
        disease_en = label.split("___")[-1].replace("_", " ")
        body = (f'<h3 style="margin-top:0">{disease_en}</h3>'
                f'<p><span class="badge">{tr(lang, "confidence")}: {confidence:.0%}</span></p>'
                f'<p><b>{tr(lang, "crop")}:</b> {crop_name}</p>'
                f'<p>{tr(lang, "no_advice")}</p>')

    st.markdown(card(body, lang), unsafe_allow_html=True)
    st.caption(tr(lang, "disclaimer"))

    st.markdown(f"**{tr(lang, 'other')}**")
    for idx in order[1:4]:
        st.progress(float(probs[idx]), text=f"{pretty_label(class_names[idx])}: {probs[idx]:.0%}")


def page_advice(class_names, lang):
    st.markdown(banner_html(), unsafe_allow_html=True)
    st.markdown(f'<p class="kicker">{tr(lang, "adv_kicker")}</p>', unsafe_allow_html=True)
    st.markdown(f"### {tr(lang, 'adv_title')}")

    advice = load_advice()
    covered = sum(1 for c in class_names if c in advice)
    st.progress(covered / len(class_names),
                text=tr(lang, "adv_progress").format(c=covered, n=len(class_names)))

    choice = st.selectbox(tr(lang, "choose"), class_names, format_func=pretty_label)
    entry = advice.get(choice)
    if not entry:
        st.info(tr(lang, "adv_missing"))
        return

    disease_txt, _ = advice_field(entry, "disease", lang)
    treat, _ = advice_field(entry, "treatment", lang)
    prev, _ = advice_field(entry, "prevention", lang)
    st.markdown(
        card(f'<h3 style="margin-top:0">{disease_txt}</h3>'
             f'<p><b>{tr(lang, "treatment")}:</b><br>{treat}</p>'
             f'<p><b>{tr(lang, "prevention")}:</b><br>{prev}</p>', lang),
        unsafe_allow_html=True)
    st.caption(tr(lang, "adv_note"))


def page_performance(conf, lang):
    st.markdown(banner_html(), unsafe_allow_html=True)
    st.markdown(f'<p class="kicker">{tr(lang, "perf_kicker")}</p>', unsafe_allow_html=True)
    st.markdown(f"### {tr(lang, 'perf_title')}")

    results = pd.DataFrame([
        {tr(lang, "col_model"): tr(lang, "row_base"),
         tr(lang, "col_pv"): RESULTS["original"]["pv"],
         tr(lang, "col_pd"): RESULTS["original"]["pd"],
         tr(lang, "col_f1"): RESULTS["original"]["f1"]},
        {tr(lang, "col_model"): tr(lang, "row_v2"),
         tr(lang, "col_pv"): RESULTS["v2"]["pv"],
         tr(lang, "col_pd"): RESULTS["v2"]["pd"],
         tr(lang, "col_f1"): RESULTS["v2"]["f1"]},
        {tr(lang, "col_model"): tr(lang, "row_adapt"),
         tr(lang, "col_pv"): RESULTS["deployed"]["pv"],
         tr(lang, "col_pd"): RESULTS["deployed"]["pd"],
         tr(lang, "col_f1"): RESULTS["deployed"]["f1"]},
    ])
    st.dataframe(results, hide_index=True, use_container_width=True)
    st.caption(tr(lang, "perf_note"))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(tr(lang, "m_field"), f"{RESULTS['deployed']['pd']:.1%}")
    c2.metric(tr(lang, "m_answered"), f"{RESULTS['deployed']['answered']:.0%}")
    c3.metric(tr(lang, "m_thr"), f"{conf['confidence_threshold']:.2f}")
    gate = tr(lang, "yes") if conf.get("reliable", False) else tr(lang, "no")
    c4.metric(tr(lang, "m_gate"), gate)

    st.markdown(f"### {tr(lang, 'limits_title')}")
    items = "".join(f"<li>{item}</li>" for item in tr(lang, "limits"))
    st.markdown(card(f"<ul>{items}</ul>", lang), unsafe_allow_html=True)


def page_how_it_works(lang):
    st.markdown(banner_html(), unsafe_allow_html=True)
    st.markdown(f'<p class="kicker">{tr(lang, "how_kicker")}</p>', unsafe_allow_html=True)
    st.markdown(f"### {tr(lang, 'how_title')}")
    for title, text in tr(lang, "steps"):
        st.markdown(card(f"<b>{title}</b><br>{text}", lang), unsafe_allow_html=True)


def main():
    inject_style()

    st.sidebar.markdown("## 🌿 LeafDoc")
    lang_choice = st.sidebar.radio("Language / زبان", ["English", "اردو"], horizontal=True)
    lang = "ur" if lang_choice == "اردو" else "en"
    st.sidebar.caption(tr(lang, "brand"))
    st.sidebar.markdown("---")

    pages = {
        "diag": ("🔍", tr(lang, "nav_diag")),
        "adv": ("📋", tr(lang, "nav_adv")),
        "perf": ("📊", tr(lang, "nav_perf")),
        "how": ("💡", tr(lang, "nav_how")),
    }
    page = st.sidebar.radio("Menu", list(pages.keys()), label_visibility="collapsed",
                            format_func=lambda k: f"{pages[k][0]}  {pages[k][1]}")

    try:
        model, class_names, ref_mean, ref_std = load_model()
        conf = load_config()
    except FileNotFoundError as err:
        st.error(f"Missing file: {err.filename}. Check the artifacts folder.")
        return

    if page == "diag":
        page_diagnose(model, class_names, conf, ref_mean, ref_std, lang)
    elif page == "adv":
        page_advice(class_names, lang)
    elif page == "perf":
        page_performance(conf, lang)
    else:
        page_how_it_works(lang)


main()