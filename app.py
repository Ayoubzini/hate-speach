import streamlit as st
import joblib
import re
import requests

# ── Load model ───────────────────────────────────────────
try:
    model      = joblib.load('modele_haine.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    try:
        threshold = joblib.load('threshold.pkl')
        if threshold < 0.4:
            threshold = 0.5
    except Exception:
        threshold = 0.5
    MODEL_LOADED = True
except Exception:
    MODEL_LOADED = False

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r'http[s]?://\S+', '', text)
    text = re.sub(r'@\S+', '', text)
    text = re.sub(r'[^a-zA-ZàâäéèêëîïôöùûüçÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip().lower()

def extract_text_from_file(uploaded_file):
    """Extract text content from uploaded file."""
    file_ext = uploaded_file.name.split(".")[-1].lower()

    if file_ext == "txt":
        return uploaded_file.read().decode("utf-8", errors="ignore")

    elif file_ext == "csv":
        import pandas as pd
        import io
        df = pd.read_csv(io.StringIO(uploaded_file.read().decode("utf-8", errors="ignore")))
        text_parts = []
        for col in df.columns:
            if df[col].dtype == object:
                text_parts.extend(df[col].dropna().astype(str).tolist())
        return "\n".join(text_parts) if text_parts else df.to_string(index=False)

    elif file_ext == "pdf":
        try:
            import pdfplumber
            import io
            with pdfplumber.open(io.BytesIO(uploaded_file.read())) as pdf:
                pages_text = [page.extract_text() or "" for page in pdf.pages]
            return "\n".join(pages_text)
        except ImportError:
            return "[pdfplumber not installed — pip install pdfplumber]"
        except Exception as e:
            return f"[PDF read error: {e}]"

    elif file_ext in ["jpg", "jpeg", "png"]:
        try:
            import pytesseract
            from PIL import Image
            import io
            img = Image.open(io.BytesIO(uploaded_file.read()))
            return pytesseract.image_to_string(img, lang="fra+eng")
        except ImportError:
            return "[pytesseract / pillow not installed — pip install pytesseract pillow]"
        except Exception as e:
            return f"[OCR error: {e}]"

    return ""

# ── Page config ──────────────────────────────────────────
st.set_page_config(
    page_title="Hate Speech Detector 2026",
    page_icon="🛡️",
    layout="wide",
)

# ════════════════════════════════════════════════════
# GLOBAL CSS
# ════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;1,9..40,300&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewBlockContainer"] {
    background-color: #f3f4f6 !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
footer { display: none !important; }

.block-container {
    padding: 0 !important;
    max-width: 100% !important;
}

/* ══ KILL ALL VERTICAL GAPS ══ */
[data-testid="stVerticalBlock"],
[data-testid="stVerticalBlockBorderWrapper"] {
    gap: 0 !important;
    row-gap: 0 !important;
}
div[data-testid="element-container"] {
    margin: 0 !important;
    padding: 0 !important;
}

/* ══ TWO MAIN COLUMNS ══ */
[data-testid="stHorizontalBlock"] {
    align-items: stretch !important;
    gap: 24px !important;
    padding: 0 40px 40px !important;
}
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    display: flex !important;
    flex-direction: column !important;
    background: #ffffff;
    border-radius: 12px;
    padding: 28px 24px 24px !important;
    min-height: 600px;
}

/* ══ NAVBAR ══ */
.navbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    height: 64px;
    padding: 0 40px;
    background: #ffffff;
    border-bottom: 1px solid #e5e7eb;
    margin-bottom: 32px;
}
.nav-left  { display: flex; align-items: center; gap: 48px; }
.nav-logo  { font-size: 18px; font-weight: 300; color: #111827; letter-spacing: -0.5px; }
.nav-links { display: flex; gap: 32px; }
.nav-link  {
    font-size: 14px; color: #6b7280;
    font-weight: 300; cursor: pointer;
    padding-bottom: 2px;
    border-bottom: 2px solid transparent;
}
.nav-link.active { color: #2563eb; border-bottom-color: #2563eb; }
.nav-right { display: flex; align-items: center; gap: 16px; }
.nav-badge {
    display: flex; align-items: center; gap: 6px;
    font-size: 13px; font-weight: 300;
    background: #f0fdf4; color: #15803d;
    padding: 4px 12px; border-radius: 999px;
}
.nav-dot   { width: 8px; height: 8px; background: #22c55e; border-radius: 50%; }
.nav-avatar {
    width: 40px; height: 40px; border-radius: 50%;
    background: #2563eb; color: #fff;
    font-size: 13px; font-weight: 300;
    display: flex; align-items: center; justify-content: center;
}

/* ══ SECTION TITLES ══ */
.card-title {
    font-size: 17px; font-weight: 300;
    color: #111827; margin-bottom: 16px;
}
.section-divider { height: 1px; background: #f3f4f6; margin: 20px 0; }

/* ══ FILE UPLOADER ══ */
div[data-testid="stFileUploader"] {
    background: #f9fafb !important;
    border: 2px dashed #d1d5db !important;
    border-radius: 10px !important;
    padding: 32px 24px !important;
    text-align: center !important;
    transition: border-color 0.15s, background 0.15s !important;
}
div[data-testid="stFileUploader"]:hover {
    border-color: #3b82f6 !important;
    background: #eff6ff !important;
}
div[data-testid="stFileUploader"] > section,
div[data-testid="stFileUploader"] > section > div {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    gap: 8px !important;
}
div[data-testid="stFileUploader"] label {
    font-size: 14px !important; font-weight: 300 !important;
    color: #6b7280 !important; text-align: center !important;
}
div[data-testid="stFileUploader"] small,
div[data-testid="stFileUploader"] span {
    font-size: 12px !important; color: #9ca3af !important; font-weight: 300 !important;
}
div[data-testid="stFileUploader"] button {
    background: #111827 !important; color: #fff !important;
    border: none !important; border-radius: 8px !important;
    font-size: 13px !important; font-weight: 300 !important;
    font-family: 'DM Sans', sans-serif !important;
    padding: 9px 22px !important; cursor: pointer !important;
    margin-top: 4px !important;
}
div[data-testid="stFileUploader"] button:hover { background: #1f2937 !important; }

div[data-testid="stFileUploader"] > section > div > div > svg { display: none !important; }

div[data-testid="stFileUploader"] [data-testid="fileDeleteBtn"] {
    display: flex !important;
    visibility: visible !important;
    align-items: center !important;
    justify-content: center !important;
    background: #f3f4f6 !important;
    border: 1px solid #e5e7eb !important;
    border-radius: 6px !important;
    padding: 4px 6px !important;
    cursor: pointer !important;
    color: #6b7280 !important;
}
div[data-testid="stFileUploader"] [data-testid="fileDeleteBtn"]:hover {
    background: #fee2e2 !important;
    border-color: #fca5a5 !important;
    color: #b91c1c !important;
}
div[data-testid="stFileUploader"] [data-testid="fileDeleteBtn"] svg {
    display: block !important;
    visibility: visible !important;
    width: 14px !important;
    height: 14px !important;
    stroke: currentColor !important;
}

div[data-testid="stFileUploader"] button svg {
    display: inline-block !important;
    visibility: visible !important;
}

/* ══ INPUTS & TEXTAREA ══ */
div[data-testid="stTextArea"] textarea,
div[data-testid="stTextInput"] input {
    background: #ffffff !important;
    color: #111827 !important;
    border: 1px solid #d1d5db !important;
    border-radius: 8px !important;
    font-size: 14px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 300 !important;
    box-shadow: none !important;
    padding: 10px 14px !important;
    transition: border-color 0.15s, box-shadow 0.15s !important;
}
div[data-testid="stTextArea"] textarea:focus,
div[data-testid="stTextInput"] input:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.15) !important;
    outline: none !important;
}
div[data-testid="stTextArea"] textarea::placeholder,
div[data-testid="stTextInput"] input::placeholder {
    color: #9ca3af !important; font-weight: 300 !important;
}
label[data-testid="stWidgetLabel"] p {
    font-size: 13px !important; font-weight: 300 !important; color: #374151 !important;
}

/* ══ SELECTBOX ══ */
div[data-testid="stSelectbox"] > div > div {
    background: #ffffff !important;
    border: 1px solid #d1d5db !important;
    border-radius: 8px !important;
    font-size: 14px !important; font-weight: 300 !important;
    color: #111827 !important;
}

/* ══ BUTTONS ══ */
div[data-testid="stButton"] > button {
    border-radius: 8px !important;
    font-size: 14px !important; font-weight: 300 !important;
    font-family: 'DM Sans', sans-serif !important;
    padding: 11px 20px !important;
    width: 100% !important;
    background: #111827 !important;
    color: #ffffff !important;
    border: none !important;
    transition: background 0.15s !important;
    cursor: pointer !important;
}
div[data-testid="stButton"] > button:hover { background: #1f2937 !important; }

/* ══ CHIPS ══ */
.chip-row { display: flex; flex-wrap: wrap; gap: 8px; }
.chip {
    font-size: 13px; font-weight: 300;
    padding: 7px 16px; border-radius: 999px;
    background: #f3f4f6; color: #374151;
    border: 1px solid #e5e7eb;
}
.chip-label { cursor: pointer; }
.chip-label input[type="checkbox"] { display: none; }
.chip-label input[type="checkbox"]:checked + .chip {
    background: #2563eb; color: #fff; border-color: #2563eb;
}

/* ══ RESULT BADGES ══ */
.badge-safe {
    display: flex; align-items: center; gap: 10px;
    background: #f0fdf4; border: 1px solid #86efac;
    color: #15803d; border-radius: 8px;
    padding: 12px 16px; font-size: 14px; font-weight: 400;
    margin-top: 12px;
}
.badge-danger {
    display: flex; align-items: center; gap: 10px;
    background: #fef2f2; border: 1px solid #fca5a5;
    color: #b91c1c; border-radius: 8px;
    padding: 12px 16px; font-size: 14px; font-weight: 400;
    margin-top: 12px;
}
.char-count {
    font-size: 12px; color: #9ca3af;
    text-align: right; margin-top: 4px; font-weight: 300;
}

/* ══ FILE INFO BANNER ══ */
.file-info {
    display: flex; align-items: center; gap: 10px;
    background: #eff6ff; border: 1px solid #bfdbfe;
    color: #1d4ed8; border-radius: 8px;
    padding: 10px 14px; font-size: 13px; font-weight: 300;
    margin-top: 12px; margin-bottom: 4px;
}

/* ══ FORM HEADER ══ */
.form-header {
    display: flex; align-items: center; gap: 8px;
    margin-bottom: 20px;
}
.form-header-title { font-size: 17px; font-weight: 300; color: #111827; }

/* ══ FORM FIELDS ══ */
.form-field { margin-bottom: 12px; }
.f-label {
    display: block; font-size: 13px; font-weight: 300;
    color: #374151; margin-bottom: 6px;
}
.f-input, .f-select, .f-textarea {
    width: 100%;
    padding: 10px 14px;
    border: 1px solid #d1d5db;
    border-radius: 8px;
    font-size: 14px; font-weight: 300;
    font-family: 'DM Sans', sans-serif;
    color: #111827;
    background: #ffffff;
    outline: none;
    transition: border-color 0.15s, box-shadow 0.15s;
    box-sizing: border-box;
}
.f-input:focus, .f-select:focus, .f-textarea:focus {
    border-color: #3b82f6;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.15);
}
.f-input::placeholder, .f-textarea::placeholder { color: #9ca3af; }
.f-textarea { resize: none; height: 110px; }
.f-select { appearance: none; cursor: pointer; }

.f-row { display: flex; gap: 12px; }
.f-row .form-field { flex: 1; }

.f-phone { display: flex; gap: 0; }
.f-phone-prefix {
    padding: 10px 14px;
    border: 1px solid #d1d5db;
    border-right: none;
    border-radius: 8px 0 0 8px;
    background: #f9fafb;
    font-size: 14px; font-weight: 300; color: #374151;
    white-space: nowrap;
}
.f-phone input {
    border-radius: 0 8px 8px 0 !important;
    flex: 1;
}

.f-submit {
    width: 100%;
    padding: 12px 20px;
    background: #111827;
    color: #fff;
    border: none;
    border-radius: 8px;
    font-size: 14px; font-weight: 300;
    font-family: 'DM Sans', sans-serif;
    cursor: pointer;
    transition: background 0.15s;
    margin-top: 8px;
}
.f-submit:hover { background: #1f2937; }

/* ══ PROGRESS ══ */
div[data-testid="stProgress"] > div {
    height: 5px !important; border-radius: 999px !important;
    background: #e5e7eb !important;
}
div[data-testid="stProgress"] > div > div { border-radius: 999px !important; }

/* ══ ALERTS ══ */
div[data-testid="stAlert"] {
    border-radius: 8px !important;
    font-size: 13px !important; font-weight: 300 !important;
}

/* ══ HIDE DUPLICATE STREAMLIT INPUTS IN RIGHT COLUMN ══ */
[data-testid="stColumn"]:last-child div[data-testid="stTextInput"],
[data-testid="stColumn"]:last-child div[data-testid="stTextArea"],
[data-testid="stColumn"]:last-child div[data-testid="stSelectbox"] {
    display: none !important;
}
</style>
""", unsafe_allow_html=True)

# Prefill textarea from ?text=... (useful for deep links / demos)
_prefill = st.query_params.get("text")
if _prefill and "zone_analyse" not in st.session_state:
    st.session_state["zone_analyse"] = _prefill
_auto_run = st.query_params.get("run") == "1"

# ════════════════════════════════════════════════════
# NAVBAR
# ════════════════════════════════════════════════════
st.markdown("""
<div class="navbar">
    <div class="nav-left">
        <div class="nav-logo">HateRadar</div>
        <div class="nav-links">
            <span class="nav-link active">Analysis</span>
        </div>
    </div>
    <div class="nav-right">
        <div class="nav-badge"><span class="nav-dot"></span>Online</div>
        <div class="nav-avatar">MA</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════
# TWO COLUMNS
# ════════════════════════════════════════════════════
col_left, col_right = st.columns(2, gap="large")

# ════════════════════════════════════════════════════
# LEFT COLUMN
# ════════════════════════════════════════════════════
with col_left:

    st.markdown('<div class="card-title">Upload File</div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align:center;margin-bottom:-8px;pointer-events:none;">
        <svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 24 24"
             fill="none" stroke="#9ca3af" stroke-width="1.5"
             stroke-linecap="round" stroke-linejoin="round">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
            <polyline points="17 8 12 3 7 8"/>
            <line x1="12" y1="3" x2="12" y2="15"/>
        </svg>
        <p style="font-size:14px;font-weight:300;color:#6b7280;margin-top:8px;">Drag &amp; drop your file here</p>
        <p style="font-size:13px;font-weight:300;color:#9ca3af;margin:4px 0 12px;">or</p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload a file",
        type=["jpg", "jpeg", "png", "pdf", "txt", "csv"],
        key="doc_upload",
        label_visibility="collapsed",
    )

    if uploaded_file:
        size_kb = round(uploaded_file.size / 1024, 1)
        st.success(f"📄 **{uploaded_file.name}** — {size_kb} KB")

        extracted = extract_text_from_file(uploaded_file)
        if extracted and not extracted.startswith("["):
            st.session_state["zone_analyse"] = extracted
            char_count = len(extracted)
            st.markdown(
                f'<div class="file-info">'
                f'<span>📝</span> Text extracted — {char_count} characters loaded into Text Analysis'
                f'</div>',
                unsafe_allow_html=True,
            )
        elif extracted.startswith("["):
            st.warning(extracted)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    st.markdown('<div class="card-title">Text Analysis</div>', unsafe_allow_html=True)

    user_input = st.text_area(
        "Text to analyze",
        placeholder="Enter text for analysis...",
        height=260,
        key="zone_analyse",
        label_visibility="collapsed",
    )

    if user_input:
        st.markdown(f'<div class="char-count">{len(user_input)} characters</div>', unsafe_allow_html=True)

    analyse_clicked = st.button("Run Analysis", use_container_width=True, key="btn_analyse")

    if analyse_clicked or (_auto_run and user_input and user_input.strip()):
        if not user_input.strip():
            st.warning("Please enter some text before running the analysis.")
        elif not MODEL_LOADED:
            st.error("⚠️ Model files not found (modele_haine.pkl / vectorizer.pkl).")
        else:
            with st.spinner("Analyzing content..."):
                texte_propre = clean_text(user_input)
                vecteur      = vectorizer.transform([texte_propre])
                proba        = model.predict_proba(vecteur)[0][1]

            if proba >= threshold:
                st.markdown(
                    f'<div class="badge-danger"><span>⚠️</span>'
                    f'Hateful content detected — Risk level: {proba:.0%}</div>',
                    unsafe_allow_html=True,
                )
                st.progress(float(proba))
            else:
                st.markdown(
                    f'<div class="badge-safe"><span>✅</span>'
                    f'Content appears safe — Confidence: {(1-proba):.0%}</div>',
                    unsafe_allow_html=True,
                )
                st.progress(float(1 - proba))


# ════════════════════════════════════════════════════
# RIGHT COLUMN
# ════════════════════════════════════════════════════
with col_right:

    st.markdown("""
    <div class="form-header">
        <svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24"
             fill="none" stroke="#6b7280" stroke-width="2"
             stroke-linecap="round" stroke-linejoin="round">
            <circle cx="12" cy="12" r="10"/>
            <line x1="12" y1="8" x2="12" y2="12"/>
            <line x1="12" y1="16" x2="12.01" y2="16"/>
        </svg>
        <span class="form-header-title">Report Form</span>
    </div>

    <!-- LAST NAME + FIRST NAME -->
    <div class="f-row">
        <div class="form-field">
            <label class="f-label">Last Name</label>
            <input class="f-input" type="text" id="nom" placeholder="Your last name">
        </div>
        <div class="form-field">
            <label class="f-label">First Name</label>
            <input class="f-input" type="text" id="prenom" placeholder="Your first name">
        </div>
    </div>

    <!-- EMAIL -->
    <div class="form-field">
        <label class="f-label">Email</label>
        <input class="f-input" type="email" id="email" placeholder="your.email@example.com">
    </div>

    <!-- PHONE -->
    <div class="form-field">
        <label class="f-label">Phone</label>
        <div class="f-phone">
            <div class="f-phone-prefix">+212</div>
            <input class="f-input" type="tel" id="tel" placeholder="6 XX XX XX XX"
                   style="border-radius:0 8px 8px 0 !important;">
        </div>
    </div>

    <!-- COMPLAINT TYPE -->
    <div class="form-field">
        <label class="f-label">Complaint Type</label>
        <select class="f-select" id="type_recl">
            <option value="">Select a type</option>
            <option>Inappropriate content</option>
            <option>Hate speech</option>
            <option>Misinformation</option>
            <option>Other</option>
        </select>
    </div>

    <!-- CATEGORY CHIPS -->
    <div class="form-field">
        <label class="f-label">Category</label>
        <div class="chip-row">
            <label class="chip-label"><input type="checkbox" name="category" value="Religion"><span class="chip">Religion</span></label>
            <label class="chip-label"><input type="checkbox" name="category" value="Ethnicity"><span class="chip">Ethnicity</span></label>
            <label class="chip-label"><input type="checkbox" name="category" value="Gender"><span class="chip">Gender</span></label>
            <label class="chip-label"><input type="checkbox" name="category" value="Political"><span class="chip">Political</span></label>
            <label class="chip-label"><input type="checkbox" name="category" value="Harassment"><span class="chip">Harassment</span></label>
            <label class="chip-label"><input type="checkbox" name="category" value="Violence"><span class="chip">Violence</span></label>
        </div>
    </div>

    <!-- DESCRIPTION -->
    <div class="form-field">
        <label class="f-label">Description</label>
        <textarea class="f-textarea" id="description"
                  placeholder="Describe the reported content in detail..."></textarea>
    </div>

    <!-- URL -->
    <div class="form-field">
        <label class="f-label">URL of reported content</label>
        <input class="f-input" type="url" id="url_content" placeholder="https://example.com/content">
    </div>

    """, unsafe_allow_html=True)

    # ── Hidden Streamlit widgets (used only to capture submit values) ──
    nom         = st.text_input("_nom",    key="f_nom",   label_visibility="collapsed")
    prenom      = st.text_input("_prenom", key="f_prenom",label_visibility="collapsed")
    email       = st.text_input("_email",  key="f_email", label_visibility="collapsed")
    telephone   = st.text_input("_tel",    key="f_tel",   label_visibility="collapsed")
    type_recl   = st.selectbox(
                    "_type",
                    ["Select a type", "Inappropriate content", "Hate speech", "Misinformation", "Other"],
                    key="f_type", label_visibility="collapsed")
    description = st.text_area("_desc",   key="f_desc",  label_visibility="collapsed", height=68)
    url_content = st.text_input("_url",   key="f_url",   label_visibility="collapsed")

    # ── Submit button — sends data to n8n webhook ──────────────────
    if st.button("Submit Report", use_container_width=True, key="btn_envoyer"):
        payload = {
            "nom":              st.session_state.get("f_nom", ""),
            "prenom":           st.session_state.get("f_prenom", ""),
            "email":            st.session_state.get("f_email", ""),
            "telephone":        st.session_state.get("f_tel", ""),
            "type_reclamation": st.session_state.get("f_type", ""),
            "description":      st.session_state.get("f_desc", ""),
            "url_contenu":      st.session_state.get("f_url", ""),
        }
        try:
            r = requests.post(
                "https://supportdig.app.n8n.cloud/webhook/4d021e58-0781-42b4-86df-f2d8331ee69c",
                json=payload,
                timeout=10,
            )
            r.raise_for_status()
            st.markdown("""
            <div style="background:#f0fdf4;border:1px solid #86efac;color:#15803d;
                        border-radius:8px;padding:12px 16px;font-size:14px;font-weight:300;margin-top:8px;">
                ✅ Report submitted successfully! We will contact you within 48 hours.
            </div>
            """, unsafe_allow_html=True)
        except requests.exceptions.ConnectionError:
            st.error("❌ Unable to reach the n8n server. Check your connection.")
        except requests.exceptions.Timeout:
            st.error("❌ The n8n server did not respond in time.")
        except requests.exceptions.HTTPError as e:
            st.error(f"❌ n8n server error: {e}")
        except Exception as e:
            st.error(f"❌ Unexpected error: {e}")