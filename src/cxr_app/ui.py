"""Antarmuka Streamlit ramah orang awam."""
import base64
import io
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from .config import ACCENT, CLASS_NAMES, EVAL_DIR, MODELS, SAMPLE_DIR
from .gradcam import make_gradcam_heatmap, overlay_heatmap
from .model_loader import load_model_bundle
from .preprocessing import get_preprocess_fn, prepare_image

REPO_URL = ""  # isi dengan link repo GitHub
PAGES = ["Beranda", "Coba Deteksi", "Bandingkan Model", "Hasil Evaluasi"]

# kunci kelas -> (nama tampilan, ikon, arti sederhana)
INFO = {
    "COVID": ("COVID-19", "🦠", "Infeksi virus corona yang bisa meninggalkan bercak keputihan di paru."),
    "Lung_Opacity": ("Lung Opacity", "🌫️", "Ada area paru yang tampak keruh atau putih. Penyebabnya bisa bermacam-macam."),
    "Normal": ("Normal", "✅", "Dataset tidak menandai kelainan dari tiga kategori lain."),
    "Viral Pneumonia": ("Viral Pneumonia", "🤒", "Radang paru akibat virus selain kategori COVID-19."),
}
DISCLAIMER = "Ini proyek edukasi, bukan pengganti dokter. Kalau ada keluhan, periksakan ke tenaga medis."

CSS = f"""<style>
.block-container{{max-width:1080px;padding-top:2rem !important}}
header[data-testid="stHeader"]{{display:none}}
.st-key-nav{{background:#fff;border:1px solid #DDE1E6;border-radius:16px;padding:10px;box-shadow:0 4px 14px rgba(15,98,254,.10);margin-bottom:1.2rem}}
.st-key-nav button{{min-height:3.4rem;border-radius:12px;border:0;background:#F0F5FF;color:#1F3A66}}
.st-key-nav button p{{font-size:1.12rem;font-weight:600}}
.st-key-nav button:hover{{background:#DCE8FF;color:{ACCENT}}}
.st-key-nav button[kind="primary"],.st-key-nav button[data-testid="stBaseButton-primary"]{{background:linear-gradient(135deg,{ACCENT},#4589FF);color:#fff;box-shadow:0 4px 10px rgba(15,98,254,.35)}}
.hero{{background:#fff;border:1px solid #DDE1E6;border-radius:12px;padding:2.2rem;margin:.5rem 0 1rem}}
.hero h1{{margin:0;padding:0;font-size:2rem}} .hero p{{color:#525F6F;font-size:1.1rem;margin:.7rem 0 0}}
.card{{background:#fff;border:1px solid #DDE1E6;border-radius:12px;padding:1.1rem;height:100%;margin-bottom:.6rem}}
.card b{{display:block;margin:.3rem 0}} .card span{{color:#525F6F}} .card .ic{{font-size:1.7rem}}
.result{{background:#fff;border:2px solid {ACCENT};border-radius:12px;padding:1.2rem;margin:.6rem 0}}
.result h3{{margin:0;padding:0;color:{ACCENT}}} .result p{{margin:.5rem 0 0}}
.film{{background:#0E1116;border-radius:12px;padding:10px;color:#C5CDD8}}
.film img{{width:100%;border-radius:6px;margin-bottom:6px;display:block}}
.center{{text-align:center}} .center h1{{font-size:2.3rem;margin:0}} .center p{{color:#525F6F;font-size:1.1rem}}
.flow{{display:flex;flex-wrap:wrap;gap:.5rem;align-items:stretch;justify-content:center;margin:.5rem 0}}
.step{{background:#fff;border:1.5px solid #9DB8F5;border-radius:10px;padding:.7rem .9rem;text-align:center;max-width:150px}}
.step b{{display:block}} .step span{{color:#525F6F;font-size:.82rem}} .arrow{{align-self:center;color:{ACCENT};font-size:1.3rem}}
.key{{background:#EDF4FF;border-left:6px solid {ACCENT};border-radius:8px;padding:1.2rem 1.4rem;font-size:1.25rem;margin:1rem 0}}
.fig{{color:{ACCENT};font-weight:600;font-size:.85rem;margin-top:2rem}}
</style>"""


def pct(x):
    return f"{x:.1%}".replace(".", ",")


def card(icon, title, text):
    return f'<div class="card"><div class="ic">{icon}</div><b>{title}</b><span>{text}</span></div>'


def cards(items, n=None):
    for col, item in zip(st.columns(n or len(items)), items):
        col.markdown(card(*item), unsafe_allow_html=True)


def film(arr, caption):
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    data = base64.b64encode(buf.getvalue()).decode()
    return f'<div class="film"><img src="data:image/png;base64,{data}" alt="{caption}">{caption}</div>'


def load_metrics():
    path = EVAL_DIR / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def go(page):
    st.session_state["page"] = page


def fig(number, title):
    st.markdown(f'<div class="fig">Gambar {number}</div>', unsafe_allow_html=True)
    st.subheader(title)


def page_home():
    st.markdown('<div class="center"><h1>Klasifikasi Penyakit Paru dari Rontgen Dada</h1>'
                "<p>Dua model AI menebak 4 kondisi paru, dan Grad-CAM menunjukkan bagian gambar "
                "yang mereka perhatikan.</p></div>", unsafe_allow_html=True)
    st.subheader("Ringkasan bergambar")
    steps = [("Foto rontgen", "unggahan atau contoh"), ("Persiapan", "ukuran 224 x 224"),
             ("Model AI", "MobileNetV2 atau DenseNet121"), ("Keyakinan", "untuk 4 kategori"),
             ("Grad-CAM", "area yang diperhatikan")]
    flow = '<div class="arrow">→</div>'.join(f'<div class="step"><b>{a}</b><span>{b}</span></div>' for a, b in steps)
    st.markdown(f'<div class="flow">{flow}</div>', unsafe_allow_html=True)

    m = load_metrics()
    if m:
        best = m["best_model"]
        v = m["models"][best]
        hard = min(CLASS_NAMES, key=lambda c: v["per_class"][c]["f1"])
        easy = max(CLASS_NAMES, key=lambda c: v["per_class"][c]["f1"])
        st.markdown(f'<div class="key"><b>Pesan utama.</b> {best} menjawab benar <b>{pct(v["accuracy"])}</b> '
                    f'gambar uji. Kategori termudah: {INFO[easy][0]}. Tersulit: {INFO[hard][0]}.</div>',
                    unsafe_allow_html=True)
    left, right = st.columns(2)
    left.button("Coba deteksi →", type="primary", on_click=go, args=("Coba Deteksi",), width="stretch")
    right.button("Lihat semua hasil →", on_click=go, args=("Hasil Evaluasi",), width="stretch")

    st.subheader("4 kategori yang dikenali")
    cards([(INFO[c][1], INFO[c][0], INFO[c][2]) for c in CLASS_NAMES], 4)

    if m:
        fig(1, f"{best} unggul tipis dengan model yang lebih ringan" if best == "MobileNetV2"
            else f"{best} mendapat skor tertinggi")
        data = pd.DataFrame([{"Model": k, "Ukuran": lab, "Skor": x[key]} for k, x in m["models"].items()
                             for lab, key in (("Accuracy", "accuracy"), ("F1", "macro_f1"))])
        base = alt.Chart(data).encode(y=alt.Y("Model:N", title=None), color=alt.Color("Ukuran:N", title=None),
                                      x=alt.X("Skor:Q", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
                                      tooltip=["Model", "Ukuran", alt.Tooltip("Skor:Q", format=".2%")])
        st.altair_chart(base.mark_circle(size=180).properties(height=150), width="stretch")
        st.caption("Sumbu tidak dimulai dari 0 agar selisihnya terlihat. Cek halaman Hasil Evaluasi "
                   "untuk tahu apakah selisih itu bermakna.")
        stem = MODELS[best]["file"].replace(".keras", "")
        fig(2, "Contoh tebakan benar dan salah")
        for col, kind, cap in zip(st.columns(2), ("correct", "wrong"), ("Benar", "Salah")):
            path = EVAL_DIR / f"gradcam_{stem}_{kind}.png"
            if path.exists():
                col.image(str(path), caption=cap, width="stretch")
        fig(3, f"{INFO[hard][0]} paling sering keliru")
        for c in CLASS_NAMES:
            r = v["per_class"][c]["recall"]
            st.progress(r, text=f"{INFO[c][0]}: {pct(r)} berhasil dikenali")

    st.subheader("Abstrak")
    st.write("Proyek ini membandingkan MobileNetV2 dan DenseNet121 untuk mengelompokkan foto rontgen dada "
             "menjadi 4 kategori. Kedua model memakai pengetahuan awal dari ImageNet, lalu hanya bagian "
             "akhirnya yang dilatih. Grad-CAM dipakai untuk memeriksa bagian gambar yang memengaruhi jawaban.")
    st.subheader("Batasan")
    st.markdown("- Model kadang memperhatikan huruf penanda, tepi, atau bingkai gambar.\n"
                "- Saringan gambar hanya menolak gambar berwarna atau polos; foto hitam putih lain masih bisa lolos.\n"
                "- Tidak ada ID pasien, sehingga skor uji bisa terlalu optimistis.\n"
                "- Belum diuji pada data dari luar dataset ini.")
    st.subheader("Data, kode, dan rujukan")
    st.markdown("- [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)\n"
                "- Chowdhury dkk. (2020), IEEE Access\n- Sandler dkk. (2018), MobileNetV2\n"
                "- Huang dkk. (2017), DenseNet\n- Selvaraju dkk. (2017), Grad-CAM")
    if REPO_URL:
        st.link_button("Kode di GitHub", REPO_URL)
    st.caption(f"Widya Kusuma, Informatika UMM. {DISCLAIMER}")


def looks_like_xray(source):
    """Saringan sederhana: rontgen hampir abu-abu dan punya variasi gelap-terang."""
    try:
        img = Image.open(source).convert("RGB").resize((128, 128))
    except OSError:
        return False
    a = np.asarray(img, dtype=np.float32)
    colorfulness = (a.max(axis=2) - a.min(axis=2)).mean()
    return bool(colorfulness < 15 and a.mean(axis=2).std() > 25)


NOT_XRAY = ("Gambar tidak sesuai. Ini tidak terlihat seperti foto rontgen dada. "
            "Unggah foto rontgen dada (hitam putih).")


def pick_sample(path):
    st.session_state["sample"] = path
    st.session_state["up_n"] = st.session_state.get("up_n", 0) + 1  # kosongkan uploader


def page_detect():
    st.header("Coba Deteksi")
    st.warning(DISCLAIMER)
    name = st.radio("Pilih model AI", list(MODELS), horizontal=True, key="model_name",
                    captions=["Ringan dan cepat", "Lebih besar dan lebih lambat"])
    upload = st.file_uploader("Unggah foto rontgen dada (PNG atau JPG)", type=["png", "jpg", "jpeg"],
                              key=f"up{st.session_state.get('up_n', 0)}")
    samples = [c for c in CLASS_NAMES if (SAMPLE_DIR / f"{c}.png").exists()]
    if samples:
        st.write("Belum punya gambar? Klik salah satu contoh:")
        for col, c in zip(st.columns(len(samples)), samples):
            path = str(SAMPLE_DIR / f"{c}.png")
            col.image(path, width="stretch")
            col.button(INFO[c][0], key=f"s_{c}", on_click=pick_sample, args=(path,), width="stretch")
    source = upload or st.session_state.get("sample")
    if not source:
        return
    if not looks_like_xray(source):
        st.error(NOT_XRAY)
        return
    cfg = MODELS[name]
    try:
        with st.spinner("Sedang membaca gambar..."):
            _, parts = load_model_bundle(name)
            raw, batch = prepare_image(Image.open(source), get_preprocess_fn(cfg["preprocess"]))
            heat, probs = make_gradcam_heatmap(parts, batch)
    except FileNotFoundError:
        st.error("File model belum ada di folder model/.")
        return
    except OSError:
        st.error("Gambar tidak bisa dibuka. Coba file PNG atau JPG lain.")
        return

    top = int(probs.argmax())
    label = INFO[CLASS_NAMES[top]][0]
    st.markdown(f'<div class="result"><h3>Model menilai gambar ini paling mirip kategori {label}</h3>'
                f"<p>Tingkat keyakinan model: <b>{pct(float(probs[top]))}</b>. Angka ini menunjukkan seberapa "
                "condong model ke jawaban tersebut, <u>bukan</u> peluang seseorang sakit. Model bisa sangat "
                "yakin tetapi tetap salah.</p></div>", unsafe_allow_html=True)
    left, right = st.columns(2)
    left.markdown(film(raw, "Gambar asli"), unsafe_allow_html=True)
    right.markdown(film(overlay_heatmap(raw, heat), "Area yang diperhatikan model (Grad-CAM)"),
                   unsafe_allow_html=True)
    st.caption("Cara membaca warna: merah dan kuning paling memengaruhi jawaban, biru paling sedikit. "
               "Ini bukan penanda lokasi penyakit.")
    st.subheader("Perbandingan 4 kategori")
    for i in np.argsort(-probs):
        st.progress(float(probs[i]), text=f"{INFO[CLASS_NAMES[i]][0]}: {pct(float(probs[i]))}")


def wilson(acc, n, z=1.96):
    denom = 1 + z * z / n
    mid = (acc + z * z / (2 * n)) / denom
    half = z * np.sqrt(acc * (1 - acc) / n + z * z / (4 * n * n)) / denom
    return mid - half, mid + half


def figure(file, title, how, finding):
    path = EVAL_DIR / file
    if path.exists():
        st.markdown(f"**{title}**")
        st.image(str(path), width="stretch")
        st.markdown(f"*Cara membacanya:* {how}\n\n*Temuan:* {finding}")


def page_results():
    st.header("Hasil Evaluasi")
    m = load_metrics()
    if not m:
        st.warning("assets/evaluation/metrics.json belum ada.")
        return
    models, data = m["models"], m["dataset"]
    best = m["best_model"]
    other = next(k for k in models if k != best)
    a, b = models[best], models[other]
    n = data["split_counts"]["test"]
    (lo1, hi1), (lo2, hi2) = wilson(a["accuracy"], n), wilson(b["accuracy"], n)
    diff = abs(round(a["accuracy"] * n) - round(b["accuracy"] * n))
    meaning = ("Selisihnya kecil dan belum bisa dianggap bermakna secara statistik."
               if max(lo1, lo2) <= min(hi1, hi2) else "Selisihnya kemungkinan bermakna.")
    st.success(f"**{best}** mendapat skor F1 rata-rata tertinggi. Jumlah jawaban benarnya berbeda "
               f"{diff} dari {n} gambar uji dibanding {other}. {meaning}")

    st.subheader("Data yang dipakai")
    split = data["split_counts"]
    total = split["train_original"] + split["val"] + split["test"]
    st.metric("Total gambar asli", f"{total:,}".replace(",", "."))
    cards([("📚", f"{split['train_original']} gambar latih", "Dipakai model untuk belajar."),
           ("📝", f"{split['val']} gambar validasi", "Untuk memantau proses belajar."),
           ("🎯", f"{split['test']} gambar uji", "Ujian akhir, tidak dipakai saat belajar.")])
    st.caption(f"Tambahan gambar hasil modifikasi ringan untuk latihan: {sum(data['augmented_train'].values())}.")

    st.subheader("Skor kedua model")
    rows = {k: {"Accuracy": pct(v["accuracy"]), "Precision": pct(v["macro_precision"]),
                "Recall": pct(v["macro_recall"]), "F1": pct(v["macro_f1"])} for k, v in models.items()}
    st.table(pd.DataFrame(rows).T)
    st.markdown("- **Accuracy**: dari semua gambar, berapa yang dijawab benar.\n"
                "- **Precision**: saat model menyebut suatu kategori, seberapa sering itu benar.\n"
                "- **Recall**: dari semua gambar suatu kategori, berapa yang berhasil ditemukan.\n"
                "- **F1**: nilai gabungan precision dan recall.")

    st.subheader("Recall per kategori")
    rec = pd.DataFrame([{"Model": k, "Kategori": INFO[c][0], "Recall": v["per_class"][c]["recall"]}
                        for k, v in models.items() for c in CLASS_NAMES])
    st.altair_chart(alt.Chart(rec).mark_bar().encode(
        x=alt.X("Kategori:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="Model:N",
        y=alt.Y("Recall:Q", axis=alt.Axis(format="%")),
        color=alt.Color("Model:N", scale=alt.Scale(range=[ACCENT, "#9DB8F5"]))), width="stretch")
    hard = min(CLASS_NAMES, key=lambda c: a["per_class"][c]["f1"])
    st.markdown(f"*Cara membacanya:* makin tinggi batang, makin sedikit kasus terlewat.\n\n"
                f"*Temuan:* kategori tersulit untuk {best} adalah {INFO[hard][0]}.")
    if "COVID" in a["per_class"]:
        st.warning(f"{best} masih melewatkan {pct(1 - a['per_class']['COVID']['recall'])} gambar COVID-19 "
                   "pada data uji. Karena itu hasil web ini tidak boleh dipakai untuk memutuskan apa pun.")

    for key, tab in zip(models, st.tabs([f"Detail {k}" for k in models])):
        v, stem = models[key], MODELS[key]["file"].replace(".keras", "")
        cm = np.array(v["confusion_matrix"])
        off = cm.copy()
        np.fill_diagonal(off, 0)
        i, j = np.unravel_index(off.argmax(), off.shape)
        classes = data["classes"]
        with tab:
            figure(f"{stem}_confusion_matrix.png", "Confusion matrix (tabel benar dan salah)",
                   "baris adalah jawaban seharusnya, kolom adalah tebakan model. Kotak diagonal berarti benar.",
                   f"kesalahan terbanyak: {INFO[classes[i]][0]} ditebak {INFO[classes[j]][0]} "
                   f"({off[i, j]} gambar).")
            figure(f"{stem}_curves.png", "Kurva latihan",
                   "garis train adalah data latihan, garis val adalah data pemantauan. "
                   "Accuracy sebaiknya naik dan loss (besar kesalahan) turun.",
                   f"model berlatih {v['epochs_run']} putaran; putaran terbaik ke-{v['best_epoch']}.")
            figure(f"gradcam_{stem}_correct.png", "Contoh tebakan benar",
                   "warna merah menunjukkan area yang paling diperhatikan.",
                   "sebagian perhatian ada di paru, tetapi pada beberapa contoh bisa jatuh di luar paru.")
            figure(f"gradcam_{stem}_wrong.png", "Contoh tebakan salah",
                   "judul merah adalah tebakan yang keliru beserta keyakinannya.",
                   "model bisa salah walau sangat yakin. Ini contoh yang dipilih dari keyakinan tertinggi.")


def page_compare():
    st.header("Bandingkan Model")
    st.write("Satu gambar, dua model. Lihat apakah jawaban dan area perhatiannya sama.")
    samples = [c for c in CLASS_NAMES if (SAMPLE_DIR / f"{c}.png").exists()]
    upload = st.file_uploader("Unggah foto rontgen dada", type=["png", "jpg", "jpeg"], key="cmp_up")
    pick = st.radio("Atau pilih contoh", samples, format_func=lambda c: INFO[c][0], horizontal=True,
                    index=None) if samples else None
    source = upload or (SAMPLE_DIR / f"{pick}.png" if pick else None)
    if not source:
        return
    if not looks_like_xray(source):
        st.error(NOT_XRAY)
        return
    answers = []
    for col, (name, cfg) in zip(st.columns(len(MODELS)), MODELS.items()):
        try:
            with st.spinner(f"Menjalankan {name}..."):
                _, parts = load_model_bundle(name)
                raw, batch = prepare_image(Image.open(source), get_preprocess_fn(cfg["preprocess"]))
                heat, probs = make_gradcam_heatmap(parts, batch)
        except OSError:
            st.error("Model atau gambar tidak bisa dibuka.")
            return
        top = int(probs.argmax())
        answers.append(top)
        with col:
            st.markdown(f"#### {name}")
            st.markdown(film(overlay_heatmap(raw, heat),
                             f"{INFO[CLASS_NAMES[top]][0]}, keyakinan {pct(float(probs[top]))}"),
                        unsafe_allow_html=True)
    if len(set(answers)) == 1:
        st.success("Kedua model sepakat. Sepakat belum tentu benar.")
    else:
        st.warning("Kedua model berbeda pendapat, jadi gambar ini sulit bagi AI.")
    st.caption(DISCLAIMER)


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    current = st.session_state.setdefault("page", PAGES[0])
    with st.container(key="nav"):
        for col, name, icon in zip(st.columns(len(PAGES)), PAGES, ["🏠", "🔍", "⚖️", "📊"]):
            col.button(f"{icon} {name}", key=f"nav_{name}", on_click=go, args=(name,), width="stretch",
                       type="primary" if name == current else "secondary")
    dict(zip(PAGES, [page_home, page_detect, page_compare, page_results]))[current]()
