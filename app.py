import os
import io
import time
import base64
import datetime
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from PIL import Image
from gtts import gTTS
from dotenv import load_dotenv
from openai import OpenAI
from google import genai
from google.genai import types

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
HAS_ANY_AI_KEY = bool(GROQ_API_KEY or GEMINI_API_KEY or OPENAI_API_KEY)

st.set_page_config(
    page_title="DHOOP-DADA AI | No Dalal, Only Dhoop",
    page_icon="🌞",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
<style>
    @import url('https://googleapis.com');

    :root {
        --warm-primary: #ea580c;
        --warm-secondary: #f59e0b;
    }

    h1, h2, h3 {
        font-family: 'Fredoka', sans-serif !important;
        color: var(--warm-primary) !important;
    }

    @keyframes sunFloat {
        0%   { transform: translate(0px, 0px) rotate(-4deg); }
        25%  { transform: translate(-20px, -14px) rotate(3deg); }
        50%  { transform: translate(-5px, -24px) rotate(5deg); }
        75%  { transform: translate(15px, -10px) rotate(-2deg); }
        100% { transform: translate(0px, 0px) rotate(-4deg); }
    }
    @keyframes spinRays {
        0%   { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    @keyframes blinkEyes {
        0%, 92%, 100% { transform: scaleY(1); }
        95% { transform: scaleY(0.1); }
    }
    .floating-sun {
        position: fixed;
        top: 66px;
        right: 26px;
        z-index: 9999;
        animation: sunFloat 6.5s ease-in-out infinite;
        pointer-events: none;
        filter: drop-shadow(0 10px 18px rgba(234, 88, 12, 0.38));
    }
    .sun-rays-spin {
        transform-origin: 70px 70px;
        animation: spinRays 22s linear infinite;
    }
    .sun-eye {
        transform-origin: center;
        animation: blinkEyes 4.2s infinite;
    }

    div[data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        border: 2px solid var(--warm-secondary);
        border-left: 6px solid var(--warm-primary);
        border-radius: 18px;
        padding: 16px;
        box-shadow: 0 6px 18px rgba(234, 88, 12, 0.12);
        transition: transform 0.25s ease, border-color 0.25s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-4px);
        border-color: var(--warm-primary);
    }
    div[data-testid="stMetricLabel"] {
        color: var(--text-color) !important;
        opacity: 0.85;
        font-weight: 700 !important;
    }
    div[data-testid="stMetricValue"] {
        color: var(--text-color) !important;
        font-family: 'Fredoka', sans-serif !important;
    }

    .sun-hero {
        background: linear-gradient(120deg, rgba(234, 88, 12, 0.14) 0%, rgba(245, 158, 11, 0.16) 100%);
        border: 2px solid var(--warm-primary);
        border-radius: 22px;
        padding: 22px 26px;
        margin-bottom: 22px;
    }
    .pill-tag {
        display: inline-block;
        background: rgba(245, 158, 11, 0.20);
        border: 1.5px solid var(--warm-secondary);
        color: var(--text-color);
        font-weight: 700;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        margin-right: 6px;
        margin-bottom: 4px;
    }
    .sun-bubble {
        background-color: var(--secondary-background-color);
        border: 2px solid var(--warm-secondary);
        border-left: 6px solid var(--warm-primary);
        border-radius: 18px;
        padding: 15px 20px;
        color: var(--text-color);
    }
</style>

<div class="floating-sun" title="Dhoop-Dada: No Dalal, Only Dhoop!">
    <svg width="115" height="115" viewBox="0 0 140 140" xmlns="http://w3.org">
        <defs>
            <radialGradient id="sun3d" cx="38%" cy="35%" r="62%">
                <stop offset="0%" stop-color="#fef08a"/>
                <stop offset="55%" stop-color="#f59e0b"/>
                <stop offset="100%" stop-color="#ea580c"/>
            </radialGradient>
            <radialGradient id="auraGlow" cx="50%" cy="50%" r="50%">
                <stop offset="0%" stop-color="#f59e0b" stop-opacity="0.45"/>
                <stop offset="100%" stop-color="#f59e0b" stop-opacity="0"/>
            </radialGradient>
        </defs>
        <circle cx="70" cy="70" r="68" fill="url(#auraGlow)"/>
        <g class="sun-rays-spin">
            <path d="M70 6 L77 24 L63 24 Z M70 134 L77 116 L63 116 Z M6 70 L24 63 L24 77 Z M134 70 L116 63 L116 77 Z M24 24 L40 31 L31 40 Z M116 116 L100 109 L109 100 Z M116 24 L109 40 L100 31 Z M24 116 L31 100 L40 109 Z" fill="#f59e0b"/>
        </g>
        <circle cx="70" cy="70" r="40" fill="url(#sun3d)" stroke="#ea580c" stroke-width="2.5"/>
        <ellipse cx="55" cy="52" rx="12" ry="7" transform="rotate(-25 55 52)" fill="#ffffff" opacity="0.45"/>
        <path d="M70 45 Q72 50 70 54 Q68 50 70 45 Z" fill="#dc2626"/>
        <g class="sun-eye">
            <rect x="48" y="61" width="18" height="10" rx="3" fill="#0f172a"/>
            <rect x="74" y="61" width="18" height="10" rx="3" fill="#0f172a"/>
            <line x1="66" y1="65" x2="74" y2="65" stroke="#0f172a" stroke-width="2.5"/>
            <line x1="51" y1="63" x2="56" y2="68" stroke="#38bdf8" stroke-width="1.5"/>
            <line x1="77" y1="63" x2="82" y2="68" stroke="#38bdf8" stroke-width="1.5"/>
        </g>
        <ellipse cx="47" cy="76" rx="5.5" ry="3.2" fill="#fda4af" opacity="0.85"/>
        <ellipse cx="93" cy="76" rx="5.5" ry="3.2" fill="#fda4af" opacity="0.85"/>
        <path d="M62 78 Q70 86 78 78" stroke="#7c2d12" stroke-width="3" fill="none" stroke-linecap="round"/>
    </svg>
</div>
""",
    unsafe_allow_html=True,
)


def transcribe_voice_audio(audio_bytes: bytes, lang_choice: str) -> str:
    lang_hint = "hi" if ("Hindi" in lang_choice or "Hinglish" in lang_choice) else "en"
    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = "voice_query.wav"

    if GROQ_API_KEY:
        try:
            groq_client = OpenAI(api_key=GROQ_API_KEY, base_url="https://api.https://groq.com")
            audio_file.seek(0)
            transcript = groq_client.audio.transcriptions.create(
                model="whisper-large-v3-turbo", file=audio_file, language=lang_hint
            )
            if transcript.text and transcript.text.strip():
                return transcript.text.strip()
        except Exception:
            pass

    if OPENAI_API_KEY:
        try:
            oai_client = OpenAI(api_key=OPENAI_API_KEY)
            audio_file.seek(0)
            transcript = oai_client.audio.transcriptions.create(
                model="whisper-1", file=audio_file, language=lang_hint
            )
            if transcript.text and transcript.text.strip():
                return transcript.text.strip()
        except Exception:
            pass

    if GEMINI_API_KEY:
        gem_client = genai.Client(api_key=GEMINI_API_KEY)
        resp = gem_client.models.generate_content(
            model="gemini-4-hydrogen",
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
                "Transcribe this spoken audio accurately into text only.",
            ],
        )
        return resp.text.strip()

    return "Could not transcribe voice audio."


def text_to_speech_bytes(text: str, lang_choice: str) -> bytes:
    clean_text = text.replace("*", "").replace("#", "").replace("₹", " Rupees ")
    tts_lang = "hi" if ("Hindi" in lang_choice or "Hinglish" in lang_choice) else "en"
    tts = gTTS(text=clean_text, lang=tts_lang, slow=False)
    mp3_fp = io.BytesIO()
    tts.write_to_fp(mp3_fp)
    mp3_fp.seek(0)
    return mp3_fp.read()


def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def ask_solar_ai(
    contents_payload, system_instruction=None, temperature=0.5, image_obj=None
):
    sys_msg = (
        system_instruction or "You are Dhoop-Dada, a helpful Indian solar advisor."
    )
    errors = []

    if GROQ_API_KEY:
        groq_client = OpenAI(api_key=GROQ_API_KEY, base_url="https://api.https://groq.com")
        groq_models = (
            ["qwen/qwen3.8-27b"]
            if image_obj
            else ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]
        )
        for m in groq_models:
            try:
                if image_obj:
                    b64 = pil_to_base64(image_obj)
                    user_content = [
                        {"type": "text", "text": str(contents_payload)},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ]
                else:
                    user_content = str(contents_payload)
                resp = groq_client.chat.completions.create(
                    model=m,
                    messages=[
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=temperature,
                )
                return resp.choices[0].message.content
            except Exception as e:
                errors.append(f"Groq ({m}): {e}")

    if GEMINI_API_KEY:
        gem_client = genai.Client(api_key=GEMINI_API_KEY)
        cfg = types.GenerateContentConfig(
            system_instruction=system_instruction, temperature=temperature
        )
        gem_payload = (
            [image_obj, str(contents_payload)] if image_obj else contents_payload
        )
        for m in ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]:
            try:
                resp = gem_client.models.generate_content(
                    model=m, contents=gem_payload, config=cfg
                )
                return resp.text
            except Exception as e:
                errors.append(f"Gemini ({m}): {e}")
                time.sleep(0.5)

    if OPENAI_API_KEY:
        oai_client = OpenAI(api_key=OPENAI_API_KEY)
        oai_models = (
            ["gpt-6.1-terra", "gpt-6.2-sol"]
            if image_obj
            else ["gpt-6.2-sol", "gpt-6-luna"]
        )
        for m in oai_models:
            try:
                if image_obj:
                    b64 = pil_to_base64(image_obj)
                    user_content = [
                        {"type": "text", "text": str(contents_payload)},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ]
                else:
                    user_content = str(contents_payload)
                resp = oai_client.chat.completions.create(
                    model=m,
                    messages=[
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=temperature,
                )
                return resp.choices[0].message.content
            except Exception as e:
                errors.append(f"OpenAI ({m}): {e}")

    raise RuntimeError("All configured AI providers failed:\n" + "\n".join(errors))


st.markdown(
    """
<div class="sun-hero">
    <span class="pill-tag">🚫 NO DALAL, ONLY DHOOP</span>
    <span class="pill-tag">🏛️ DIRECT PM SCHEMES</span>
    <span class="pill-tag">🎙️ WHISPER + HINDI/ENGLISH VOICE</span>
    <span class="pill-tag">🌓 LIGHT & DARK THEME READY</span>
    <h1 style="margin:8px 0 4px 0; font-size:2.1rem;">🌞 DHOOP-DADA AI (धूप-दादा) — Bijli Bill Zero, Dada-Ji Hero!</h1>
    <p style="margin:0; opacity:0.9; font-weight:600;">
        Direct Citizen-to-Government Solar Bridge • PM Surya Ghar & PM-KUSUM Live Intelligence • AI Bill Scanner & Scam Shield
    </p>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("🎙️ Voice & Language")
    advisor_lang = st.selectbox(
        "Dhoop-Dada Language", ["Hinglish (Mix)", "Hindi (हिंदी)", "English"]
    )
    enable_tts = st.toggle("🔊 Auto-Speak Replies (Voice Output)", value=True)

    active_engines = [
        name
        for name, key in [
            ("Groq", GROQ_API_KEY),
            ("Gemini", GEMINI_API_KEY),
            ("OpenAI", OPENAI_API_KEY),
        ]
        if key
    ]
    if active_engines:
        st.caption(f"🔒 Active AI Engines (`.env`): **{', '.join(active_engines)}**")
    else:
        st.warning(
            "⚠️ Add `GROQ_API_KEY`, `GEMINI_API_KEY`, or `OPENAI_API_KEY` in `.env`."
        )

    st.divider()
    st.header("⚡ Beneficiary Mode")
    user_mode = st.radio(
        "Select Your Category:",
        ["🏠 Ghar / RWA (PM Surya Ghar)", "🚜 Kisan / Farm (PM-KUSUM)"],
    )

    city = st.selectbox(
        "City / Region",
        [
            "Noida / NCR",
            "Lucknow / UP",
            "Jaipur",
            "Delhi",
            "Mumbai",
            "Bengaluru",
            "Pune",
        ],
    )
    tariff = st.number_input(
        "Electricity Tariff (₹ / Unit)",
        min_value=3.0,
        max_value=15.0,
        value=7.5,
        step=0.5,
    )
    shading_loss = st.slider("Shading / Dust Loss (%)", 0, 35, 10)

    default_bill = st.session_state.get("scanned_bill", 3500)

    if "Ghar" in user_mode:
        monthly_bill = st.slider(
            "Monthly Electricity Bill (₹)", 500, 25000, int(default_bill), step=250
        )
        roof_area = st.slider(
            "Shadow-Free Roof Area (sq. ft.)", 100, 2500, 450, step=50
        )
        state_topup = st.selectbox(
            "State Top-Up Subsidy (3 kW+)",
            ["None (₹0)", "Uttar Pradesh (+₹30,000)", "Delhi (+₹78,000)"],
        )
        pump_hp = 5.0
    else:
        pump_hp = st.selectbox(
            "Solar Pump Capacity (PM-KUSUM B/C)", [3.0, 5.0, 7.5], index=1
        )
        diesel_spend = st.slider(
            "Monthly Diesel / Irrigation Bill (₹)", 1000, 30000, 6000, step=500
        )
        roof_area = int(pump_hp * 110)
        monthly_bill = diesel_spend
        state_topup = "PM-KUSUM 60% Combined Subsidy"

sun_hours_map = {
    "Noida / NCR": 4.8,
    "Lucknow / UP": 4.9,
    "Jaipur": 5.5,
    "Delhi": 4.8,
    "Mumbai": 4.6,
    "Bengaluru": 5.0,
    "Pune": 5.2,
}
peak_sun_hours = sun_hours_map[city]

if "Ghar" in user_mode:
    monthly_units = monthly_bill / tariff
    needed_kw = round(
        monthly_units / (peak_sun_hours * 30 * (1 - shading_loss / 100)), 1
    )
    max_roof_kw = round(roof_area / 100.0, 1)
    recommended_kw = max(1.0, min(needed_kw, max_roof_kw, 10.0))

    if recommended_kw <= 1:
        central_subsidy = 30000
    elif recommended_kw <= 2:
        central_subsidy = 60000
    elif recommended_kw < 3:
        central_subsidy = 60000 + (recommended_kw - 2) * 18000
    else:
        central_subsidy = 78000

    if "Uttar Pradesh" in state_topup and recommended_kw >= 3:
        topup_val = 30000
    elif "Delhi" in state_topup and recommended_kw >= 3:
        topup_val = 78000
    else:
        topup_val = 0

    total_subsidy = central_subsidy + topup_val
    gross_cost = recommended_kw * 65000
else:
    recommended_kw = pump_hp
    gross_cost = pump_hp * 62000
    central_subsidy = round(gross_cost * 0.30)
    topup_val = round(gross_cost * 0.30)
    total_subsidy = central_subsidy + topup_val
    monthly_units = monthly_bill / tariff

net_cost = max(0, gross_cost - total_subsidy)
annual_units = recommended_kw * peak_sun_hours * 365 * (1 - shading_loss / 100)
annual_savings = (
    annual_units * tariff if "Ghar" in user_mode else (monthly_bill * 12 * 0.85)
)
monthly_savings = annual_savings / 12
payback_years = round(net_cost / annual_savings, 1) if annual_savings > 0 else 0
co2_tons_25yr = round((annual_units * 25 * 0.82) / 1000, 1)

r_monthly = 0.07 / 12
est_emi = (
    round(
        (net_cost * r_monthly * ((1 + r_monthly) ** 60)) / (((1 + r_monthly) ** 60) - 1)
    )
    if net_cost > 0
    else 0
)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(
    "⚡ System Size",
    f"{recommended_kw} kW",
    "Ghar Rooftop" if "Ghar" in user_mode else f"{pump_hp} HP Pump",
)
c2.metric(
    "🏛️ Direct Govt Subsidy",
    f"₹{total_subsidy:,.0f}",
    f"Central: ₹{central_subsidy:,.0f}",
)
c3.metric("💰 Out-of-Pocket Cost", f"₹{net_cost:,.0f}", f"Total: ₹{gross_cost:,.0f}")
c4.metric(
    "📉 Monthly Savings vs EMI",
    f"₹{monthly_savings:,.0f}/mo",
    f"JanSamarth EMI: ₹{est_emi:,.0f}",
)
c5.metric(
    "⏳ Payback & CO₂ Saved", f"{payback_years} Yrs", f"🌱 {co2_tons_25yr} Tons CO₂"
)
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🎙️ Dhoop-Dada Voice AI",
        "🧾 AI Bill Photo Scanner",
        "🛡️ Vendor Scam Shield",
        "📢 Live PM Schemes & Deadlines",
        "📊 ROI & Dust Analytics",
    ]
)

with tab1:
    st.markdown(
        f"""
    <div class="sun-bubble">
        <b>🌞 Dhoop-Dada says:</b> "Khush raho beta! No dalal, only dhoop!
        Aapke <b>{city}</b> data ke hisaab se <b>{recommended_kw} kW</b> system par <b>₹{total_subsidy:,.0f}</b> ki seedhi sarkari subsidy banti hai. Mic dabakar poochhein ya neeche type karein!"
    </div><br>
    """,
        unsafe_allow_html=True,
    )

    col_mic, col_tips = st.columns([1.1, 1.9])
    with col_mic:
        recorded_audio = st.audio_input("🎤 Speak in Hindi, Hinglish, or English")
    with col_tips:
        q_cols = st.columns(2)
        quick_prompt = None
        if q_cols[0].button("🏛️ Bina Middleman Subsidy Kaise Lein?"):
            quick_prompt = "Bina kisi middleman ya agent ke seedha official portal se subsidy lene ka step-by-step process aur zaroori documents batao."
        if q_cols[1].button("🚜 PM-KUSUM vs PM Surya Ghar Fark?"):
            quick_prompt = "PM Surya Ghar aur PM-KUSUM scheme mein kya fark hai aur mere case mein kaunsi best hai?"

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_audio_bytes" not in st.session_state:
        st.session_state.last_audio_bytes = None

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("audio"):
                st.audio(msg["audio"], format="audio/mp3")

    typed_query = st.chat_input("Dhoop-Dada se koi bhi sawaal poochhein...")
    voice_bytes = None
    if recorded_audio is not None:
        raw_bytes = recorded_audio.getvalue()
        if raw_bytes != st.session_state.last_audio_bytes:
            st.session_state.last_audio_bytes = raw_bytes
            voice_bytes = raw_bytes

    active_prompt = quick_prompt if quick_prompt else typed_query

    if voice_bytes or active_prompt:
        if not HAS_ANY_AI_KEY:
            st.error(
                "🔒 API key missing! Add `GROQ_API_KEY`, `GEMINI_API_KEY`, or `OPENAI_API_KEY` inside `.env`."
            )
        else:
            system_context = f"""
            You are Dhoop-Dada, a witty, affectionate Indian elder + cool Gen-Z solar guide inside DHOOP-DADA AI.
            Mission: Eliminate middlemen ("No Dalal, Only Dhoop") and empower Indian homeowners and farmers with exact government facts.
            Reply in {advisor_lang} (under 120 words so Voice TTS sounds crisp and lively).
            User Live Data: Mode={user_mode}, City={city}, Monthly Spend=₹{monthly_bill}, Recommended={recommended_kw} kW,
            Gross Cost=₹{gross_cost:,.0f}, Direct Subsidy=₹{total_subsidy:,.0f}, Net Cost=₹{net_cost:,.0f},
            Monthly Savings=₹{monthly_savings:,.0f}, JanSamarth 5-Yr EMI=₹{est_emi:,.0f}, Payback={payback_years} yrs.
            Emphasize official portals (pmsuryaghar.gov.in, pmkusum.mnre.gov.in, jansamarth.in) and DCR/ALMM compliance.
            """

            if voice_bytes:
                with st.spinner("🎧 Transcribing your voice via Whisper..."):
                    spoken_text = transcribe_voice_audio(voice_bytes, advisor_lang)
                user_display = f"🎙️ {spoken_text}"
                contents_payload = spoken_text
            else:
                user_display = active_prompt
                contents_payload = active_prompt

            st.session_state.messages.append(
                {"role": "user", "content": user_display, "audio": None}
            )
            with st.chat_message("user"):
                st.markdown(user_display)

            with st.chat_message("assistant"):
                try:
                    reply_text = ask_solar_ai(
                        contents_payload=contents_payload,
                        system_instruction=system_context,
                        temperature=0.5,
                    )
                    st.markdown(reply_text)
                    reply_audio = (
                        text_to_speech_bytes(reply_text, advisor_lang)
                        if enable_tts
                        else None
                    )
                    if reply_audio:
                        st.audio(reply_audio, format="audio/mp3", autoplay=True)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": reply_text,
                            "audio": reply_audio,
                        }
                    )
                except Exception as e:
                    st.error(f"Error: {e}")
with tab2:
    st.subheader(
        "🧾 AI Electricity Bill Scanner (Auto-Detect Units, Tariff & Sanctioned Load)"
    )
    st.write(
        "Apne bijli ke bill ki photo upload karein—AI automatically units, bill amount, aur DISCOM details nikal kar check karega!"
    )
    bill_img = st.file_uploader(
        "Upload Electricity Bill Image (JPG / PNG)", type=["jpg", "jpeg", "png"]
    )

    if bill_img:
        img = Image.open(bill_img)
        st.image(img, caption="Uploaded Electricity Bill", width=340)
        if st.button("🔍 Scan Bill with Vision AI"):
            if not HAS_ANY_AI_KEY:
                st.error("🔒 API key missing in `.env` file.")
            else:
                with st.spinner("Scanning bill details..."):
                    try:
                        prompt = """
                        Extract from this Indian electricity bill:
                        1. Total Payable Amount in INR
                        2. Billed Units (kWh)
                        3. Sanctioned Load (kW)
                        4. DISCOM / Electricity Board Name
                        Explain the findings clearly in simple Hindi/English bullet points and check if sanctioned load is sufficient for solar.
                        """
                        scan_text = ask_solar_ai(
                            contents_payload=prompt, image_obj=img, temperature=0.3
                        )
                        st.success("✅ Bill Scanned Successfully!")
                        st.markdown(scan_text)
                    except Exception as e:
                        st.error(f"Scan Error: {e}")

with tab3:
    st.subheader("🛡️ Vendor Quote & DCR / ALMM Subsidy Scam Shield")
    st.write(
        "Kisi bhi local vendor ko advance dene se pehle unka quote yahan check karein taaki aapki subsidy reject na ho!"
    )

    sc1, sc2, sc3 = st.columns(3)
    vendor_quote = sc1.number_input(
        "Vendor Total Quote (₹)",
        min_value=20000,
        max_value=2000000,
        value=int(gross_cost),
        step=5000,
    )
    panel_origin = sc2.selectbox(
        "Panel Type Offered by Vendor",
        [
            "DCR (Made in India Cells + Modules)",
            "Non-DCR / Imported Cells",
            "Vendor Didn't Mention",
        ],
    )
    portal_reg = sc3.selectbox(
        "Is Vendor Registered on pmsuryaghar.gov.in?",
        ["Yes - Verified on National Portal", "No / Unsure"],
    )

    quote_per_kw = vendor_quote / recommended_kw
    if st.button("🚨 Run Scam & Subsidy Safety Audit"):
        red_flags = []
        if "DCR" not in panel_origin:
            red_flags.append(
                "❌ **SUBSIDY REJECTION RISK:** Central subsidy is ONLY paid for **DCR (Domestic Content Requirement)** panels listed under MNRE ALMM. Non-DCR panels will disqualify your ₹78,000 subsidy!"
            )
        if "No" in portal_reg:
            red_flags.append(
                "❌ **UNREGISTERED VENDOR:** Never pay cash or advance outside the official National Portal workflow."
            )
        if quote_per_kw > 72000:
            red_flags.append(
                f"⚠️ **OVERPRICING ALERT:** Vendor is charging **₹{quote_per_kw:,.0f}/kW**, which is higher than the standard benchmark (~₹55,000–₹68,000/kW). Negotiate or compare quotes!"
            )

        if red_flags:
            for flag in red_flags:
                st.error(flag)
        else:
            st.success(
                f"✅ **SAFE QUOTE!** ₹{quote_per_kw:,.0f}/kW with DCR panels & registered vendor qualifies cleanly for your **₹{total_subsidy:,.0f}** direct DBT subsidy."
            )

with tab4:
    st.subheader("📢 Direct Government Schemes & Live MNRE Timeline Alerts")

    today = datetime.date.today()
    d_loan = datetime.date(2027, 2, 28)
    d_final = datetime.date(2027, 3, 31)

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "⏳ Loan Sanction Window",
        f"{(d_loan - today).days} Days Left",
        "Target: 28 Feb 2027",
    )
    m2.metric(
        "📅 Final CFA Subsidy Cutoff",
        f"{(d_final - today).days} Days Left",
        "Target: 31 March 2027",
    )
    m3.metric(
        "⚠️ Portal Auto-Archive Rule",
        "7 Days / 30 Days",
        "7d Vendor Agreement • 30d Install",
    )

    st.markdown("""
    ### 🏛️ Verified Official Portals (Zero Middleman Links)
    * **PM Surya Ghar: Muft Bijli Yojana (Homes & RWAs):** Apply directly at [pmsuryaghar.gov.in](https://pmsuryaghar.gov.in) — ₹30,000 (1 kW), ₹60,000 (2 kW), **₹78,000** (3 kW+), and ₹18,000/kW for Group Housing/RWAs.
    * **PM-KUSUM Portal (Farmers & Solar Pumps):** Official updates at [pmkusum.mnre.gov.in](https://mnre.gov.in) — Component A (500 kW–2 MW barren land solar plants) & Component B/C (30% Central + 30% State subsidy on agricultural pumps, extended to **31 March 2027** alongside PM-KUSUM 2.0 agrivoltaics).
    * **JanSamarth National Portal (Collateral-Free Solar Loans):** Apply for ~7% low-interest solar loans directly at [jansamarth.in](https://jansamarth.in) without bank middlemen.
    """)

with tab5:
    col_a, col_b = st.columns(2)
    with col_a:
        years = list(range(1, 26))
        cum_savings = [
            round(annual_savings * ((1.03) ** (y - 1)) - net_cost) for y in years
        ]
        df_roi = pd.DataFrame(
            {"Year": years, "Net Cumulative Savings (₹)": cum_savings}
        )
        fig_roi = px.area(
            df_roi,
            x="Year",
            y="Net Cumulative Savings (₹)",
            title="25-Year Cumulative Net Wealth (3% Annual Tariff Hike)",
            color_discrete_sequence=["#ea580c"],
        )
        fig_roi.add_hline(
            y=0,
            line_dash="dash",
            line_color="#f59e0b",
            annotation_text="Break-Even Point",
        )
        fig_roi.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_roi, use_container_width=True)

    with col_b:
        dust_levels = np.linspace(0, 35, 15)
        sim_savings = [
            recommended_kw * peak_sun_hours * 365 * (1 - d / 100) * tariff
            for d in dust_levels
        ]
        df_shade = pd.DataFrame(
            {"Dust & Shading Loss (%)": dust_levels, "Annual Savings (₹)": sim_savings}
        )
        fig_shade = px.scatter(
            df_shade,
            x="Dust & Shading Loss (%)",
            y="Annual Savings (₹)",
            trendline="ols",
            title="Impact of Dust / Shading Loss (%) on Annual Savings",
            color_discrete_sequence=["#f59e0b"],
        )
        fig_shade.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_shade, use_container_width=True)

    st.divider()
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    season_labels = ["Winter", "Winter", "Spring", "Summer", "Summer", "Summer", "Monsoon", "Monsoon", "Monsoon", "Spring/Autumn", "Winter", "Winter"]
    seasonal_factors = [0.85, 0.95, 1.12, 1.22, 1.25, 1.10, 0.72, 0.70, 0.82, 1.08, 0.92, 0.82]
    base_monthly_gen = annual_units / 12
    monthly_kwh = [round(base_monthly_gen * val) for val in seasonal_factors]
    df_season = pd.DataFrame({
        "Month": months,
        "Estimated Solar Units (kWh)": monthly_kwh,
        "Indian Season": season_labels
    })
    fig_season = px.bar(
        df_season,
        x="Month",
        y="Estimated Solar Units (kWh)",
        color="Indian Season",
        title=f"365-Day All-Season Generation ({recommended_kw} kW in {city})"
    )
    fig_season.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_season, use_container_width=True)
