import os
import altair as alt
from google import genai
from google.genai import errors as genai_errors
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Prediksi Resign Karyawan + Gemini LLM",
    page_icon="📊",
    layout="wide",
)

THEMES = {
    "Ocean Blue": {
        "hero_grad": "linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #2563eb 100%)",
        "btn_grad": "linear-gradient(90deg, #2563eb 0%, #1d4ed8 100%)",
        "sub_text": "#dbeafe",
        "primary_hex": "#2563eb",
        "secondary_hex": "#f59e0b",
        "yes_hex": "#ef4444",
        "no_hex": "#10b981",
    },
    "Emerald Teal": {
        "hero_grad": "linear-gradient(135deg, #042f2e 0%, #0f766e 55%, #0d9488 100%)",
        "btn_grad": "linear-gradient(90deg, #0d9488 0%, #0f766e 100%)",
        "sub_text": "#ccfbf1",
        "primary_hex": "#0d9488",
        "secondary_hex": "#6366f1",
        "yes_hex": "#f43f5e",
        "no_hex": "#14b8a6",
    },
    "Sunset Amber": {
        "hero_grad": "linear-gradient(135deg, #431407 0%, #9a3412 55%, #ea580c 100%)",
        "btn_grad": "linear-gradient(90deg, #ea580c 0%, #c2410c 100%)",
        "sub_text": "#ffedd5",
        "primary_hex": "#ea580c",
        "secondary_hex": "#0284c7",
        "yes_hex": "#dc2626",
        "no_hex": "#16a34a",
    },
}

JOB_ROLES = [
    "Sales Representative",
    "Laboratory Technician",
    "Human Resources",
    "Sales Executive",
    "Research Scientist",
    "Manufacturing Director",
    "Healthcare Representative",
    "Manager",
    "Research Director",
]

# --- Inisialisasi Session State ---
if "geminisukses" not in st.session_state:
    st.session_state["geminisukses"] = False
if "apikey_valid" not in st.session_state:
    st.session_state["apikey_valid"] = False
if "color_theme" not in st.session_state:
    st.session_state["color_theme"] = "Ocean Blue"
if "locked_api_key" not in st.session_state:
    st.session_state["locked_api_key"] = "dev-secret-key-123"
if "locked_gemini_key" not in st.session_state:
    st.session_state["locked_gemini_key"] = os.getenv("GEMINI_API_KEY", "")
if "active_user_info" not in st.session_state:
    st.session_state["active_user_info"] = {}


def is_non_empty(value: str | None) -> bool:
    return bool(value and value.strip())


def mask_key_local(val: str) -> str:
    cleaned = (val or "").strip()
    if not cleaned:
        return "-"
    if len(cleaned) <= 4:
        return "*" * len(cleaned)
    return f"{cleaned[:2]}{'*' * (len(cleaned) - 4)}{cleaned[-2:]}"


def extract_matrix_rows(payload: object) -> list[dict]:
    """Mengekstrak daftar baris matrix dari berbagai kemungkinan struktur respons JSON."""
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        for key in ("matrix", "data", "items", "jobrole_matrix", "results"):
            val = payload.get(key)
            if isinstance(val, list):
                return [r for r in val if isinstance(r, dict)]
    return []


def normalize_matrix_df(raw_rows: list[dict]) -> pd.DataFrame:
    """Menormalisasi nama kolom matrix agar konsisten untuk grafik dan tabel."""
    df = pd.DataFrame(raw_rows)
    if df.empty:
        return df

    alias_map = {
        "job_role": "JobRole",
        "JobRole": "JobRole",
        "role": "JobRole",
        "actual_yes": "actual_yes",
        "resign_yes": "actual_yes",
        "actual_no": "actual_no",
        "resign_no": "actual_no",
        "actual_total": "actual_total",
        "total": "actual_total",
        "actual_resign_rate_pct": "actual_resign_rate_pct",
        "resign_rate_pct": "actual_resign_rate_pct",
        "actual_resign_rate": "actual_resign_rate_pct",
        "pred_yes": "pred_yes",
        "pred_no": "pred_no",
        "avg_pred_prob_pct": "avg_pred_prob_pct",
        "avg_prob_pct": "avg_pred_prob_pct",
    }
    rename_dict = {
        col: alias_map[col]
        for col in df.columns
        if col in alias_map and alias_map[col] not in df.columns
    }
    if rename_dict:
        df = df.rename(columns=rename_dict)

    if "JobRole" not in df.columns:
        df["JobRole"] = [f"Role {i + 1}" for i in range(len(df))]
    df["JobRole"] = df["JobRole"].astype(str)

    for num_col in (
        "actual_yes",
        "actual_no",
        "actual_total",
        "actual_resign_rate_pct",
        "pred_yes",
        "pred_no",
        "avg_pred_prob_pct",
    ):
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce").fillna(0.0)
        else:
            df[num_col] = 0.0

    if df["actual_total"].sum() == 0 and (df["actual_yes"].sum() > 0 or df["actual_no"].sum() > 0):
        df["actual_total"] = df["actual_yes"] + df["actual_no"]

    return df

def build_prob_donut_chart(
    prob_val: float, yes_color: str, no_color: str
) -> alt.Chart:
    """Membuat grafik lingkar (donut chart) probabilitas resign vs bertahan beserta label persentase."""
    clamped_prob = max(0.0, min(1.0, float(prob_val)))
    resign_pct = round(clamped_prob * 100.0, 2)
    stay_pct = round(100.0 - resign_pct, 2)

    donut_df = pd.DataFrame([
        {
            "Kategori": "Probabilitas Resign",
            "Persentase": resign_pct,
            "LabelPct": f"{resign_pct:.1f}%",
        },
        {
            "Kategori": "Probabilitas Bertahan",
            "Persentase": stay_pct,
            "LabelPct": f"{stay_pct:.1f}%",
        },
    ])

    base = alt.Chart(donut_df).encode(
        theta=alt.Theta("Persentase:Q", stack=True),
        color=alt.Color(
            "Kategori:N",
            scale=alt.Scale(
                domain=["Probabilitas Resign", "Probabilitas Bertahan"],
                range=[yes_color, no_color],
            ),
            legend=alt.Legend(title="Keterangan", orient="bottom"),
        ),
        tooltip=[
            alt.Tooltip("Kategori:N", title="Status"),
            alt.Tooltip("Persentase:Q", title="Persentase (%)", format=".2f"),
        ],
    )

    arc = base.mark_arc(innerRadius=56, outerRadius=96, stroke="#ffffff", strokeWidth=2)

    slice_labels = (
        base.mark_text(
            radius=76,
            fontSize=12,
            fontWeight="bold",
            fill="#ffffff",
        )
        .encode(
            text=alt.condition(
                alt.datum.Persentase >= 8.0,
                "LabelPct:N",
                alt.value(""),
            )
        )
    )

    center_label = (
        alt.Chart(
            pd.DataFrame([
                {
                    "main_pct": f"{resign_pct:.1f}%",
                    "sub_lbl": "Resign",
                }
            ])
        )
        .mark_text(
            fontSize=19,
            fontWeight="bold",
            fill="#0f172a",
            dy=-6,
        )
        .encode(text="main_pct:N")
    )

    center_sub = (
        alt.Chart(pd.DataFrame([{"sub_lbl": "Resign"}]))
        .mark_text(
            fontSize=11,
            fill="#475569",
            dy=14,
        )
        .encode(text="sub_lbl:N")
    )

    return (arc + slice_labels + center_label + center_sub).properties(height=265)

def validate_fastapi_key(base_url: str, api_key_val: str) -> tuple[bool, str, dict]:
    """Memastikan X-API-Key valid di backend FastAPI dan mengambil info user/role jika tersedia."""
    if not is_non_empty(api_key_val):
        return (
            False,
            "X-API-Key tidak boleh kosong! Silakan isi **X-API-Key** pada sidebar kiri.",
            {},
        )

    clean_key = api_key_val.strip()
    headers = {"X-API-Key": clean_key}
    user_info = {
        "username": "API Key User",
        "role": "HR Analytics Operator",
        "masked_key": mask_key_local(clean_key),
    }

    try:
        resp = requests.get(
            f"{base_url}/api/jobrole-matrix",
            headers=headers,
            timeout=10,
        )
        if resp.status_code == 200:
            for endpoint in ("/api/auth/me", "/api/me", "/users/me"):
                try:
                    me_resp = requests.get(f"{base_url}{endpoint}", headers=headers, timeout=5)
                    if me_resp.status_code == 200 and isinstance(me_resp.json(), dict):
                        data_me = me_resp.json()
                        user_info["username"] = (
                            data_me.get("username")
                            or data_me.get("name")
                            or data_me.get("email")
                            or user_info["username"]
                        )
                        user_info["role"] = (
                            data_me.get("role")
                            or data_me.get("user_role")
                            or user_info["role"]
                        )
                        break
                except requests.RequestException:
                    continue

            return True, "X-API-Key valid dan terhubung ke backend FastAPI.", user_info

        if resp.status_code in (401, 403):
            return (
                False,
                f"X-API-Key tidak valid ({resp.status_code}): Periksa kembali nilai **X-API-Key** Anda.",
                {},
            )
        return (
            False,
            f"Validasi X-API-Key gagal (HTTP {resp.status_code}): {resp.text}",
            {},
        )
    except requests.RequestException as exc:
        return (
            False,
            f"Tidak dapat memvalidasi X-API-Key karena server FastAPI di '{base_url}' tidak terjangkau: {exc}",
            {},
        )


def fetch_all_prediction_logs(
    base_url: str, api_key_val: str, limit: int = 1000
) -> tuple[bool, list[dict] | str]:
    """Mengambil seluruh baris riwayat log prediksi dari endpoint FastAPI."""
    clean_key = (api_key_val or "").strip()
    headers = {"X-API-Key": clean_key} if clean_key else {}
    try:
        resp = requests.get(
            f"{base_url}/predictions",
            params={"limit": limit},
            headers=headers,
            timeout=15,
        )
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, list):
                return True, data
            if isinstance(data, dict):
                for k in ("data", "predictions", "logs", "items"):
                    if isinstance(data.get(k), list):
                        return True, data[k]
            return True, []
        return False, f"HTTP {resp.status_code}: {resp.text}"
    except requests.RequestException as exc:
        return False, f"Gagal terhubung ke FastAPI: {exc}"


def format_gemini_error(exc: Exception) -> str:
    if isinstance(exc, genai_errors.APIError):
        status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        msg = getattr(exc, "message", None) or str(exc)

        if status in (400, "INVALID_ARGUMENT"):
            return f"Permintaan ke Gemini tidak valid ({status}): {msg}"
        if status in (401, 403, "UNAUTHENTICATED", "PERMISSION_DENIED"):
            return (
                f"Autentikasi Gemini gagal ({status}): Periksa kembali **Gemini API Key** Anda "
                f"atau izin akses model. Detail: {msg}"
            )
        if status in (404, "NOT_FOUND"):
            return f"Model Gemini tidak ditemukan ({status}): {msg}"
        if status in (429, "RESOURCE_EXHAUSTED"):
            return (
                f"Kuota / rate limit Gemini API terlampaui ({status}): Tunggu beberapa saat "
                f"lalu coba lagi. Detail: {msg}"
            )
        if status in (500, 502, 503, 504, "INTERNAL", "UNAVAILABLE"):
            return f"Layanan Gemini sedang bermasalah ({status}): Silakan coba lagi. Detail: {msg}"

        return f"Gemini APIError ({status or 'unknown'}): {msg}"

    if isinstance(exc, TimeoutError):
        return "Permintaan ke Gemini API kehabisan waktu (timeout). Silakan coba lagi."
    if isinstance(exc, ConnectionError):
        return f"Gagal terhubung ke jaringan / Gemini API: {exc}"

    return f"Terjadi error saat memanggil Gemini: {exc}"


def call_gemini(prompt: str, api_key_val: str, model_name: str) -> tuple[bool, str]:
    if not is_non_empty(api_key_val):
        return (
            False,
            "Gemini API Key tidak boleh kosong! Silakan isi **Gemini API Key** pada sidebar terlebih dahulu.",
        )

    try:
        client = genai.Client(api_key=api_key_val.strip())
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )
    except Exception as exc:
        return False, format_gemini_error(exc)

    text = (getattr(response, "text", None) or "").strip()
    if not text:
        return False, "Gemini tidak mengembalikan teks rekomendasi (respons kosong atau terfilter)."

    return True, text


# ----------------------------------------------
# --- Sidebar Konfigurasi
with st.sidebar:
    st.markdown("### ⚙️ Konfigurasi Sistem")
    st.caption("Atur koneksi FastAPI, ambang batas prediksi, tema, dan model Gemini LLM.")

    selected_theme = st.selectbox(
        "🎨 Color Theme",
        options=list(THEMES.keys()),
        index=list(THEMES.keys()).index(st.session_state["color_theme"]),
    )
    st.session_state["color_theme"] = selected_theme
    active_theme = THEMES[selected_theme]

    is_connected = bool(
        st.session_state["geminisukses"] and st.session_state["apikey_valid"]
    )

    api_key = st.session_state["locked_api_key"]
    gemini_api_key = st.session_state["locked_gemini_key"]

    with st.expander("🔌 Backend FastAPI", expanded=True):
        api_url = st.text_input("Base URL FastAPI", value="http://127.0.0.1:8000").rstrip("/")
        if not is_connected:
            api_key = st.text_input(
                "X-API-Key",
                value=st.session_state["locked_api_key"],
                type="password",
            )
        threshold = st.slider(
            "Threshold Prediksi Resign",
            min_value=0.05,
            max_value=0.95,
            value=0.40,
            step=0.05,
        )

    with st.expander("✨ Gemini LLM", expanded=True):
        if not is_connected:
            gemini_api_key = st.text_input(
                "Gemini API Key (Wajib)",
                value=st.session_state["locked_gemini_key"],
                type="password",
                help="Wajib diisi untuk menjalankan analisa & rekomendasi Gemini.",
            )
        gemini_model = st.selectbox(
            "Model Gemini",
            options=["gemini-3.5-flash-lite", "gemini-3.5-flash"],
            index=0,
        )

    if not is_connected:
        if st.button("🚀 Connect & Verifikasi", type="primary", use_container_width=True):
            with st.spinner("Memverifikasi koneksi FastAPI & Gemini LLM..."):
                ok, test_msg = call_gemini(
                    "Balas singkat dengan kata: OK",
                    gemini_api_key,
                    gemini_model,
                )
                ok_key, msg_key, u_info = validate_fastapi_key(api_url, api_key)

            st.session_state["fastapi_key_status"] = (ok_key, msg_key)
            st.session_state["geminisukses"] = bool(ok)
            st.session_state["apikey_valid"] = bool(ok_key)

            if not is_non_empty(gemini_api_key):
                st.warning("Gemini API Key masih kosong.")
            elif not ok:
                st.error(test_msg)

            if not is_non_empty(api_key):
                st.warning("X-API-Key masih kosong.")
            elif not ok_key:
                st.error(msg_key)

            if st.session_state["geminisukses"] and st.session_state["apikey_valid"]:
                st.session_state["locked_api_key"] = api_key.strip()
                st.session_state["locked_gemini_key"] = gemini_api_key.strip()
                st.session_state["active_user_info"] = u_info
                st.rerun()

    st.divider()
    api_badge = (
        '<span class="status-badge-ok">● FastAPI Locked & Ready</span>'
        if st.session_state["apikey_valid"]
        else '<span class="status-badge-off">○ FastAPI Off</span>'
    )
    gem_badge = (
        '<span class="status-badge-ok">● Gemini Locked & Ready</span>'
        if st.session_state["geminisukses"]
        else '<span class="status-badge-off">○ Gemini Off</span>'
    )
    st.markdown(f"{api_badge}{gem_badge}", unsafe_allow_html=True)

    if st.session_state["geminisukses"] and st.session_state["apikey_valid"]:
        u_info = st.session_state.get("active_user_info") or {}
        st.markdown(
            f"""
            <div class="user-card">
                <div class="user-card-title">👤 Sesi Terverifikasi</div>
                <div class="user-card-row"><strong>User:</strong> {u_info.get("username", "API Key User")}</div>
                <div class="user-card-row"><strong>Role:</strong> {u_info.get("role", "HR Analytics Operator")}</div>
                <div class="user-card-row"><strong>Key:</strong> <code>{u_info.get("masked_key", "-")}</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🔓 Ubah API Key / Reconnect", use_container_width=True):
            st.session_state["geminisukses"] = False
            st.session_state["apikey_valid"] = False
            st.session_state["active_user_info"] = {}
            st.rerun()

effective_api_key = (
    st.session_state["locked_api_key"]
    if st.session_state["apikey_valid"]
    else api_key
)
effective_gemini_key = (
    st.session_state["locked_gemini_key"]
    if st.session_state["geminisukses"]
    else gemini_api_key
)

# --- Custom Styling (Mengikuti Tema Aktif) ---
st.markdown(
    f"""
    <style>
        .hero-box {{
            background: {active_theme["hero_grad"]};
            padding: 1.5rem 1.8rem;
            border-radius: 16px;
            color: #ffffff;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.16);
        }}
        .hero-title {{
            font-size: 1.75rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.02em;
        }}
        .hero-sub {{
            font-size: 0.95rem;
            color: {active_theme["sub_text"]};
            margin: 0;
        }}
        .status-badge-ok {{
            display: inline-block;
            background: #dcfce7;
            color: #166534;
            border: 1px solid #86efac;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-right: 0.4rem;
            margin-bottom: 0.4rem;
        }}
        .status-badge-off {{
            display: inline-block;
            background: #fee2e2;
            color: #991b1b;
            border: 1px solid #fca5a5;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-right: 0.4rem;
            margin-bottom: 0.4rem;
        }}
        .user-card {{
            background: #f8fafc;
            border: 1px solid #cbd5e1;
            border-left: 4px solid {active_theme["primary_hex"]};
            border-radius: 10px;
            padding: 0.7rem 0.85rem;
            margin: 0.6rem 0 0.8rem 0;
            font-size: 0.84rem;
        }}
        .user-card-title {{
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.3rem;
        }}
        .user-card-row {{
            color: #334155;
            margin: 0.15rem 0;
        }}
        div[data-testid="stMetric"] {{
            background: #121214;
            border: 1px solid #e2e8f0;
            border-left: 4px solid {active_theme["primary_hex"]};
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }}
        .stButton > button[kind="primary"] {{
            background: {active_theme["btn_grad"]};
            border: none;
            font-weight: 600;
            border-radius: 10px;
            padding: 0.55rem 1rem;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">📊 Prediksi Resign Karyawan & Rekomendasi Gemini LLM</div>
        <p class="hero-sub">
            HR Analytics Dashboard · Prediksi 7 Fitur Karyawan · Matrix & Grafik JobRole · Log History Database
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

geminisukses = st.session_state["geminisukses"]
apikey = st.session_state["apikey_valid"]

# ------------------------------------------------------------
#   Menu Utama
if geminisukses and apikey:
    tab_pred, tab_matrix, tab_logs = st.tabs([
        "🎯 1. Prediksi Karyawan",
        "📈 2. Matrix & Grafik JobRole",
        "🗂️ 3. Log History (Database)",
    ])
# -----------------------------------------------------------------
#   Tab Menu Prediksi Resign Karyawan
# -----------------------------------------------------------------
    with tab_pred:
        st.markdown("### 📝 Form Prediksi Potensi Resign")
        st.caption(
            "Lengkapi 7 parameter profil karyawan lalu klik tombol prediksi untuk mendapatkan skor risiko & saran retensi."
        )

        with st.form("predict_form"):
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                over_time = st.selectbox("OverTime", options=["Yes", "No"])
                monthly_income = st.number_input("MonthlyIncome", min_value=1, value=3200, step=100)
            with c2:
                age = st.number_input("Age", min_value=18, max_value=70, value=29, step=1)
                marital_status = st.selectbox("MaritalStatus", options=["Single", "Married", "Divorced"])
            with c3:
                years_at_company = st.number_input("YearsAtCompany", min_value=0, value=1, step=1)
                env_satisfaction = st.slider(
                    "EnvironmentSatisfaction (1-4)", min_value=1, max_value=4, value=2
                )
            with c4:
                job_role = st.selectbox("JobRole", options=JOB_ROLES)
                employee_id_ref = st.text_input(
                    "Ref Karyawan (Opsional)", value="", placeholder="Misal: EMP-1024"
                )

            submitted = st.form_submit_button("🔮 Prediksi & Analisa Gemini", type="primary")

        if submitted:
            if not is_non_empty(effective_api_key):
                st.error("X-API-Key FastAPI tidak boleh kosong. Isi pada sidebar kiri.")
                st.stop()

            payload = {
                "employee_id_ref": employee_id_ref.strip() or None,
                "OverTime": over_time,
                "MonthlyIncome": int(monthly_income),
                "Age": int(age),
                "MaritalStatus": marital_status,
                "YearsAtCompany": int(years_at_company),
                "EnvironmentSatisfaction": int(env_satisfaction),
                "JobRole": job_role,
            }

            try:
                resp = requests.post(
                    f"{api_url}/predict",
                    params={"threshold": threshold},
                    json=payload,
                    headers={"X-API-Key": effective_api_key.strip(), "Content-Type": "application/json"},
                    timeout=15,
                )
                if resp.status_code == 200:
                    result = resp.json()
                    pred_label = result.get("attrition_prediction", "-")
                    prob_val = float(result.get("resign_probability", 0.0))
                    rec_id = result.get("record_id", "-")
                    masked_key = result.get("api_key_masked", "-")

                    st.session_state["last_prediction"] = {
                        "pred_label": pred_label,
                        "prob_val": prob_val,
                        "rec_id": rec_id,
                        "masked_key": masked_key,
                    }

                    emp_prompt = (
                        "Anda adalah konsultan HR Analytics. Analisis profil karyawan dan hasil prediksi "
                        "resign berikut dalam bahasa Indonesia yang ringkas, terstruktur, dan actionable:\n"
                        f"- Ref Karyawan: {employee_id_ref.strip() or '-'}\n"
                        f"- JobRole: {job_role}\n"
                        f"- Age: {age}\n"
                        f"- MaritalStatus: {marital_status}\n"
                        f"- MonthlyIncome: {monthly_income}\n"
                        f"- YearsAtCompany: {years_at_company}\n"
                        f"- EnvironmentSatisfaction (1-4): {env_satisfaction}\n"
                        f"- OverTime: {over_time}\n"
                        f"- Prediksi Resign: {pred_label} (Probabilitas: {prob_val * 100:.2f}%, Threshold: {threshold})\n\n"
                        "Sajikan:\n"
                        "1. Ringkasan faktor risiko utama.\n"
                        "2. 3-4 langkah rekomendasi retensi konkret untuk manajer/HR."
                    )

                    with st.spinner("Menyusun analisa & rekomendasi retensi dengan Gemini..."):
                        ok, advice_or_err = call_gemini(emp_prompt, effective_gemini_key, gemini_model)

                    if ok:
                        st.session_state["emp_gemini_advice"] = advice_or_err
                        st.session_state.pop("emp_gemini_error", None)
                    else:
                        st.session_state.pop("emp_gemini_advice", None)
                        st.session_state["emp_gemini_error"] = advice_or_err
                else:
                    st.error(f"Gagal memprediksi ({resp.status_code}): {resp.text}")
            except requests.RequestException as exc:
                st.error(f"Tidak dapat terhubung ke server FastAPI di '{api_url}': {exc}")

        if "last_prediction" in st.session_state:
            lp = st.session_state["last_prediction"]
            st.divider()
            st.markdown("### 📌 Hasil Prediksi Terbaru ###")

            res_left, res_right = st.columns([2, 1])
            with res_left:
                m1, m2 = st.columns(2)
                status_icon = "⚠️ Resign (Yes)" if lp["pred_label"] == "Yes" else "✅ Bertahan (No)"
                m1.metric("Hasil Prediksi", status_icon)
                m2.metric("Probabilitas Resign", f"{lp['prob_val'] * 100:.2f}%")

                #m3= st.columns(1) #2)
                #m3.metric("Record ID (SQLite)", str(lp["rec_id"]))
                #m4.metric("API Key", lp["masked_key"])

                pct_clamped = max(0.0, min(1.0, float(lp["prob_val"])))
                st.progress(
                    pct_clamped,
                    text=f"Tingkat Probabilitas Resign: {pct_clamped * 100:.2f}% (Threshold: {threshold * 100:.0f}%)",
                )

            with res_right:
                st.markdown("**🍩 Grafik Lingkar Probabilitas Resign**")
                donut_chart = build_prob_donut_chart(
                    prob_val=lp["prob_val"],
                    yes_color=active_theme["yes_hex"],
                    no_color=active_theme["no_hex"],
                )
                st.altair_chart(donut_chart, width='content')

        if "emp_gemini_error" in st.session_state:
            st.markdown("### 🤖 Analisa & Rekomendasi Gemini untuk Karyawan Ini")
            st.error(st.session_state["emp_gemini_error"])
        elif "emp_gemini_advice" in st.session_state:
            st.markdown("### 🤖 Analisa & Rekomendasi Gemini untuk Karyawan Ini")
            st.info(st.session_state["emp_gemini_advice"])
# -----------------------------------------------------------------
#   Tab Menu Matrix & Grafik Hasil per JobRole
# -----------------------------------------------------------------
    with tab_matrix:
        col_m1, col_m2 = st.columns([5, 1])
        with col_m1:
            st.markdown("### 📈 Matrix & Grafik Hasil per JobRole")
            st.caption(
                "Grafik interaktif tingkat resign aktual, rata-rata probabilitas prediksi, dan komposisi data per peran."
            )
        with col_m2:
            if st.button("🔄 Refresh ", use_container_width=True, key="matrix_reload_btn"):
                st.rerun()

        matrix_df = None

        if not is_non_empty(effective_api_key):
            st.warning("Isi **X-API-Key** di sidebar kiri untuk memuat matrix dan grafik per JobRole.")
        else:
            try:
                matrix_resp = requests.get(
                    f"{api_url}/api/jobrole-matrix",
                    headers={"X-API-Key": effective_api_key.strip()},
                    timeout=15,
                )
                if matrix_resp.status_code == 200:
                    raw_payload = matrix_resp.json()
                    matrix_data = extract_matrix_rows(raw_payload)
                    if matrix_data:
                        matrix_df = normalize_matrix_df(matrix_data)

                        k1, k2, k3 = st.columns(3)
                        k1.metric("Jumlah JobRole", f"{len(matrix_df)} Peran")
                        k2.metric(
                            "Total Data Aktual",
                            f"{int(matrix_df['actual_total'].sum()):,}",
                        )
                        k3.metric(
                            "Rata-rata % Resign Aktual",
                            f"{matrix_df['actual_resign_rate_pct'].mean():.2f}%",
                        )

                        g1, g2 = st.columns(2)
                        with g1:
                            st.markdown("**% Resign Aktual vs Rata-rata Prob. Prediksi (%)**")
                            melted_rate = matrix_df.melt(
                                id_vars=["JobRole"],
                                value_vars=["actual_resign_rate_pct", "avg_pred_prob_pct"],
                                var_name="Metrik",
                                value_name="Persentase",
                            )
                            melted_rate["Persentase"] = pd.to_numeric(
                                melted_rate["Persentase"], errors="coerce"
                            ).fillna(0.0)
                            melted_rate["Metrik"] = melted_rate["Metrik"].replace({
                                "actual_resign_rate_pct": "% Resign Aktual",
                                "avg_pred_prob_pct": "Rata-rata Prob. Prediksi (%)",
                            })
                            chart_rate = (
                                alt.Chart(melted_rate)
                                .mark_bar()
                                .encode(
                                    x=alt.X("JobRole:N", title="JobRole", axis=alt.Axis(labelAngle=-35)),
                                    y=alt.Y("Persentase:Q", title="Persentase (%)"),
                                    color=alt.Color(
                                        "Metrik:N",
                                        scale=alt.Scale(
                                            domain=["% Resign Aktual", "Rata-rata Prob. Prediksi (%)"],
                                            range=[active_theme["primary_hex"], active_theme["secondary_hex"]],
                                        ),
                                        legend=alt.Legend(title="Metrik", orient="bottom"),
                                    ),
                                    xOffset="Metrik:N",
                                    tooltip=[
                                        alt.Tooltip("JobRole:N", title="JobRole"),
                                        alt.Tooltip("Metrik:N", title="Metrik"),
                                        alt.Tooltip("Persentase:Q", title="Persentase (%)", format=".2f"),
                                    ],
                                )
                                .properties(height=340)
                            )
                            st.altair_chart(chart_rate, use_container_width=True)

                        with g2:
                            st.markdown("**Komposisi Data Aktual: Resign (Yes) vs Bertahan (No)**")
                            melted_count = matrix_df.melt(
                                id_vars=["JobRole"],
                                value_vars=["actual_yes", "actual_no"],
                                var_name="Status",
                                value_name="Jumlah",
                            )
                            melted_count["Jumlah"] = pd.to_numeric(
                                melted_count["Jumlah"], errors="coerce"
                            ).fillna(0.0)
                            melted_count["Status"] = melted_count["Status"].replace({
                                "actual_yes": "Resign (Yes)",
                                "actual_no": "Bertahan (No)",
                            })
                            chart_count = (
                                alt.Chart(melted_count)
                                .mark_bar()
                                .encode(
                                    x=alt.X("JobRole:N", title="JobRole", axis=alt.Axis(labelAngle=-35)),
                                    y=alt.Y("Jumlah:Q", title="Jumlah Karyawan"),
                                    color=alt.Color(
                                        "Status:N",
                                        scale=alt.Scale(
                                            domain=["Resign (Yes)", "Bertahan (No)"],
                                            range=[active_theme["yes_hex"], active_theme["no_hex"]],
                                        ),
                                        legend=alt.Legend(title="Status", orient="bottom"),
                                    ),
                                    tooltip=[
                                        alt.Tooltip("JobRole:N", title="JobRole"),
                                        alt.Tooltip("Status:N", title="Status"),
                                        alt.Tooltip("Jumlah:Q", title="Jumlah Karyawan", format=".0f"),
                                    ],
                                )
                                .properties(height=340)
                            )
                            st.altair_chart(chart_count, use_container_width=True)

                        st.markdown("**📋 Tabel Matrix Laporan per JobRole**")
                        display_df = matrix_df.rename(
                            columns={
                                "JobRole": "JobRole",
                                "actual_yes": "Data Resign (Yes)",
                                "actual_no": "Data Bertahan (No)",
                                "actual_total": "Total Data",
                                "actual_resign_rate_pct": "% Resign Aktual",
                                "pred_yes": "Prediksi Yes (DB)",
                                "pred_no": "Prediksi No (DB)",
                                "avg_pred_prob_pct": "Rata-rata Prob. Prediksi (%)",
                            }
                        )
                        st.dataframe(display_df, use_container_width=True, hide_index=True)

                        st.divider()
                        st.markdown("### 🤖 Analisa Rekomendasi Lintas JobRole (Gemini LLM)")
                        if st.button("✨ Buat Rekomendasi Strategis per JobRole dengan Gemini", type="primary"):
                            matrix_csv = matrix_df.to_csv(index=False)
                            role_prompt = (
                                "Anda adalah pakar People Analytics & HR Strategy. Analisis tabel matrix "
                                "resign dan prediksi per JobRole berikut dalam bahasa Indonesia:\n\n"
                                f"{matrix_csv}\n\n"
                                "Sajikan:\n"
                                "1. Posisi (JobRole) dengan prioritas risiko resign tertinggi dan polanya.\n"
                                "2. Rekomendasi kebijakan retensi terarah per kelompok peran prioritas."
                            )
                            with st.spinner("Menganalisis matrix per JobRole dengan Gemini..."):
                                ok, role_res = call_gemini(role_prompt, effective_gemini_key, gemini_model)

                            if ok:
                                st.session_state["role_gemini_advice"] = role_res
                                st.session_state.pop("role_gemini_error", None)
                            else:
                                st.session_state.pop("role_gemini_advice", None)
                                st.session_state["role_gemini_error"] = role_res

                        if "role_gemini_error" in st.session_state:
                            st.error(st.session_state["role_gemini_error"])
                        elif "role_gemini_advice" in st.session_state:
                            st.success(st.session_state["role_gemini_advice"])
                    else:
                        st.info("Data matrix per JobRole kosong atau belum tersedia di endpoint `/api/jobrole-matrix`.")
                        with st.expander("🔍 Detail Respons Endpoint `/api/jobrole-matrix`"):
                            st.json(raw_payload)
                else:
                    st.warning(f"Gagal memuat matrix ({matrix_resp.status_code}): {matrix_resp.text}")
            except requests.RequestException as exc:
                st.info(f"Menunggu koneksi ke FastAPI di '{api_url}' ({exc}).")
# -----------------------------------------------------------------
#   Tab Menu Logs
# -----------------------------------------------------------------
    with tab_logs:
        st.markdown("### 🗂️ Log History Prediksi (Database)")
        st.caption(
            "Telusuri, filter, dan ekspor seluruh riwayat hasil prediksi dari tabel `prediction_logs` pada SQLite."
        )

        col_h1, col_h2, col_h3, col_h4 = st.columns([2, 2, 1.5, 1])
        with col_h1:
            filter_pred = st.selectbox(
                "Filter Hasil Prediksi", options=["Semua", "Yes", "No"], key="log_filter_pred"
            )
        with col_h2:
            search_log = st.text_input(
                "Cari Kata Kunci Log",
                placeholder="ID, Ref, JobRole, OverTime, API Key...",
                key="log_search_input",
            )
        with col_h3:
            max_rows = st.number_input(
                "Batas Ambil Data", min_value=10, max_value=5000, value=1000, step=50, key="log_max_rows"
            )
        with col_h4:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🔄 Refresh ", use_container_width=True, key="log_reload_btn"):
                st.rerun()

        ok_logs, logs_result = fetch_all_prediction_logs(
            base_url=api_url,
            api_key_val=effective_api_key,
            limit=int(max_rows),
        )

        if ok_logs and isinstance(logs_result, list):
            flat_logs: list[dict] = []
            for item in logs_result:
                if isinstance(item, dict):
                    row_dict: dict = {}
                    for k, v in item.items():
                        if isinstance(v, dict):
                            for sub_k, sub_v in v.items():
                                row_dict[f"{k}.{sub_k}"] = sub_v
                        else:
                            row_dict[k] = v
                    flat_logs.append(row_dict)

            if flat_logs:
                df_logs = pd.DataFrame(flat_logs)

                if filter_pred != "Semua" and "attrition_prediction" in df_logs.columns:
                    df_logs = df_logs[
                        df_logs["attrition_prediction"].astype(str).str.strip() == filter_pred
                    ]

                if search_log.strip():
                    q = search_log.strip().lower()
                    mask = pd.Series(False, index=df_logs.index)
                    for col in df_logs.columns:
                        mask = mask | df_logs[col].astype(str).str.lower().str.contains(q, na=False)
                    df_logs = df_logs[mask]

                s1, s2, s3 = st.columns(3)
                s1.metric("Total Log Ditampilkan", len(df_logs))
                yes_total = (
                    int((df_logs["attrition_prediction"] == "Yes").sum())
                    if "attrition_prediction" in df_logs.columns
                    else 0
                )
                no_total = (
                    int((df_logs["attrition_prediction"] == "No").sum())
                    if "attrition_prediction" in df_logs.columns
                    else 0
                )
                s2.metric("Prediksi Resign (Yes)", yes_total)
                s3.metric("Prediksi Bertahan (No)", no_total)

                st.dataframe(df_logs, use_container_width=True, hide_index=True)

                csv_log = df_logs.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Unduh Semua Log History (CSV)",
                    data=csv_log,
                    file_name="prediction_logs_history.csv",
                    mime="text/csv",
                )
            else:
                st.info("Belum ada data log history tersimpan di database.")
        else:
            st.error(f"Gagal memuat log history: {logs_result}")
else:
    st.info(
        "🔑 Silakan isi **X-API-Key** dan **Gemini API Key** pada sidebar kiri, "
        "lalu klik **Connect & Verifikasi** untuk mengaktifkan form prediksi, matrix, dan log history."
    )