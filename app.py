import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from scipy import stats
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score, silhouette_samples)
from statsmodels.multivariate.manova import MANOVA

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Klaster Kemiskinan Jatim 2025", page_icon="📊", layout="wide")

SEED = 42
FITUR = ["miskin_pct", "rls_tahun", "tpt_pct", "pdrb_kapita_juta", "sanitasi_pct", "kepadatan"]
NAMA = {"miskin_pct": "Penduduk miskin (%)", "rls_tahun": "Rata-rata lama sekolah (th)",
        "tpt_pct": "TPT (%)", "pdrb_kapita_juta": "PDRB per kapita (juta Rp)",
        "sanitasi_pct": "Sanitasi layak (%)", "kepadatan": "Kepadatan (jiwa/km²)"}
METODE = {"K-Means": "klaster_kmeans", "Hirarki": "klaster_hirarki",
          "GMM": "klaster_gmm", "DBSCAN": "klaster_dbscan"}


# ---------------------------------------------------------------- komputasi
@st.cache_data
def muat():
    full = pd.read_csv("dataset_jatim_2025.csv", index_col="kabkota", encoding="utf-8-sig")
    return full


@st.cache_data
def prapros():
    full = muat()
    df = full[FITUR].copy()
    dlog = df.copy()
    dlog["pdrb_kapita_juta"] = np.log(dlog["pdrb_kapita_juta"])
    dlog["kepadatan"] = np.log(dlog["kepadatan"])
    std = pd.DataFrame(StandardScaler().fit_transform(dlog), index=df.index, columns=FITUR)

    # outlier IQR
    iqr = {}
    for k in FITUR:
        q1, q3 = df[k].quantile([.25, .75])
        r = q3 - q1
        iqr[k] = df.index[(df[k] < q1 - 1.5 * r) | (df[k] > q3 + 1.5 * r)].tolist()
    # Mahalanobis
    sel = df.values - df.mean().values
    d2 = np.einsum("ij,jk,ik->i", sel, np.linalg.inv(np.cov(df.values, rowvar=False)), sel)
    mahal = pd.Series(d2, index=df.index).sort_values(ascending=False)
    batas = stats.chi2.ppf(0.975, df=len(FITUR))

    pca_full = PCA().fit(std.values)
    tabel_pca = pd.DataFrame({"Eigenvalue": pca_full.explained_variance_,
                              "Varians (%)": pca_full.explained_variance_ratio_ * 100,
                              "Kumulatif (%)": np.cumsum(pca_full.explained_variance_ratio_) * 100},
                             index=[f"PC{i+1}" for i in range(6)])
    pca = PCA(n_components=2).fit(std.values)
    skor = pd.DataFrame(pca.transform(std.values), index=df.index, columns=["PC1", "PC2"])
    loading = pd.DataFrame(pca.components_.T, index=FITUR, columns=["PC1", "PC2"])
    return dict(df=df, std=std, iqr=iqr, mahal=mahal, batas=batas, tabel_pca=tabel_pca,
                skor=skor, loading=loading, var2=pca.explained_variance_ratio_ * 100,
                jenis=full["jenis_wilayah"])


@st.cache_data
def seleksi_k():
    X = prapros()["std"].values
    km = []
    for k in range(2, 7):
        m = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
        km.append({"k": k, "WCSS": m.inertia_, "Silhouette": silhouette_score(X, m.labels_)})
    gm = []
    for k in range(2, 7):
        for t in ["diag", "full"]:
            g = GaussianMixture(n_components=k, covariance_type=t, n_init=10, random_state=SEED).fit(X)
            gm.append({"k": k, "tipe": t, "BIC": g.bic(X), "AIC": g.aic(X)})
    return pd.DataFrame(km), pd.DataFrame(gm)


@st.cache_data
def klaster(k):
    X = prapros()["std"].values
    idx = prapros()["std"].index
    out = pd.DataFrame(index=idx)
    out["klaster_kmeans"] = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X).labels_ + 1

    sil = {m: silhouette_score(X, fcluster(linkage(X, m), t=k, criterion="maxclust"))
           for m in ["single", "complete", "average"]}
    best = max(sil, key=sil.get)
    Z = linkage(X, method="complete")  # sesuai laporan: complete linkage
    out["klaster_hirarki"] = fcluster(Z, t=k, criterion="maxclust")
    potong = (Z[-(k - 1), 2] + Z[-k, 2]) / 2

    g = GaussianMixture(n_components=k, covariance_type="diag", n_init=10, random_state=SEED).fit(X)
    out["klaster_gmm"] = g.predict(X) + 1
    prob = pd.DataFrame(g.predict_proba(X), index=idx, columns=[f"Klaster {i+1}" for i in range(k)])

    db = DBSCAN(eps=1.8, min_samples=3).fit(X)
    out["klaster_dbscan"] = np.where(db.labels_ == -1, -1, db.labels_ + 1)
    return dict(lab=out, Z=Z, potong=potong, sil_link=pd.Series(sil), prob=prob)


def metrik(X, lab):
    return {"Silhouette": silhouette_score(X, lab), "Davies-Bouldin": davies_bouldin_score(X, lab),
            "Calinski-Harabasz": calinski_harabasz_score(X, lab)}


def box_m(data, label):
    kel = [data[label == l] for l in np.unique(label)]
    n_k = np.array([len(g) for g in kel]); p = data.shape[1]; g = len(kel); n = n_k.sum()
    cov = [np.cov(x, rowvar=False) for x in kel]
    pool = sum((m - 1) * c for m, c in zip(n_k, cov)) / (n - g)
    M = (n - g) * np.log(np.linalg.det(pool)) - sum((m - 1) * np.log(np.linalg.det(c)) for m, c in zip(n_k, cov))
    c = (sum(1 / (m - 1) for m in n_k) - 1 / (n - g)) * (2 * p**2 + 3 * p - 1) / (6 * (p + 1) * (g - 1))
    chi = M * (1 - c); dof = p * (p + 1) * (g - 1) / 2
    return chi, dof, 1 - stats.chi2.cdf(chi, dof)


def heat(m, title=None, scale="RdYlGn_r", zmid=0, fmt=".2f"):
    f = px.imshow(m, text_auto=fmt, color_continuous_scale=scale, color_continuous_midpoint=zmid, aspect="auto")
    f.update_layout(title=title, margin=dict(t=40, b=10, l=10, r=10), coloraxis_showscale=False)
    return f


# ---------------------------------------------------------------- data & sidebar
P = prapros()
df, std, X = P["df"], P["std"], P["std"].values

with st.sidebar:
    st.header("Pengaturan")
    K = st.radio("Jumlah klaster (k)", [2, 3, 4], index=0,
                 help="k = 2 adalah hasil utama laporan. k = 3 adalah analisis tambahan.")
    st.caption("Semua angka dihitung ulang langsung dari dataset BPS 2025 (38 kabupaten/kota), "
               "dengan seed 42 seperti di notebook.")
    st.divider()
    st.caption("Kelas 2025B · Kelompok 1 · S1 Kecerdasan Artifisial · UNESA\n\n"
               "Analisis Data Multivariat")

C = klaster(K)
lab = C["lab"]
dfl = df.join(lab)

st.title("Pengelompokan Kabupaten/Kota Jawa Timur 2025")
st.markdown("**Indikator kemiskinan dan sosial ekonomi** · perbandingan K-Means, Klaster Hirarki, dan GMM")

m = metrik(X, lab["klaster_kmeans"])
c1, c2, c3, c4 = st.columns(4)
c1.metric("Daerah dianalisis", "38", "29 kabupaten + 9 kota", delta_color="off")
c2.metric("Indikator", "6", "BPS 2025", delta_color="off")
c3.metric(f"Silhouette (k = {K})", f"{m['Silhouette']:.3f}")
c4.metric("ARI K-Means vs Hirarki vs GMM",
          f"{min(adjusted_rand_score(lab['klaster_kmeans'], lab[c]) for c in ['klaster_hirarki','klaster_gmm']):.2f}")

tab0, tab1, tab2, tab3 = st.tabs(["Ringkasan", "1 · Data & PCA", "2 · Clustering", "3 · Evaluasi & Uji"])

# ================================================================ RINGKASAN
with tab0:
    a, b = st.columns([3, 2])
    with a:
        st.subheader("Latar belakang")
        st.write("Persentase penduduk miskin di Jawa Timur sangat timpang: **2,86%** di Kota Batu "
                 "sampai **20,61%** di Kabupaten Sampang, selisih sekitar tujuh kali lipat. "
                 "Program yang diseragamkan kurang tepat sasaran, jadi daerah perlu dikelompokkan "
                 "dulu berdasarkan kemiripan kondisinya.")
        st.subheader("Temuan utama")
        st.markdown(
            "- Tidak ada missing value. Nilai ekstrem ada di **PDRB per kapita** dan **kepadatan**, "
            "diatasi dengan log + z-score.\n"
            "- **PC1 menyerap 67,6% varians** dan dibaca sebagai tingkat kemajuan sosial-ekonomi.\n"
            "- Silhouette tertinggi di **k = 2 (0,429)**. K-Means, Hirarki, dan GMM menghasilkan "
            "partisi **identik (ARI = 1,00)**, jadi metrik tidak bisa menunjuk metode terbaik.\n"
            "- Klaster 1 (11 daerah): sembilan kota + Sidoarjo + Gresik, kemiskinan rata-rata **5,28%**. "
            "Klaster 2 (27 kabupaten): **11,19%**.\n"
            "- MANOVA signifikan (Wilks' Λ = 0,168; p < 0,001), tetapi dibaca sebagai penegasan "
            "profil karena ujinya sirkular.\n"
            "- Analisis tambahan **k = 3** memisahkan sepuluh kabupaten berkemiskinan tinggi, "
            "termasuk keempat kabupaten Madura dan empat kabupaten Tapal Kuda.")
    with b:
        st.subheader("Alur penelitian")
        st.markdown(
            "1. Pengumpulan data BPS 2025\n"
            "2. Pre-processing (missing, outlier, log, z-score)\n"
            "3. Eksplorasi data dan PCA\n"
            "4. Clustering: K-Means, Hirarki, GMM (+ DBSCAN)\n"
            "5. Evaluasi: Silhouette, Davies-Bouldin, Calinski-Harabasz, ARI\n"
            "6. Uji beda dan profil klaster\n"
            "7. Interpretasi dan kesimpulan")
        st.info("Gunakan tab di atas sesuai bagian masing-masing. Slider **k** di sidebar mengubah "
                "seluruh hasil secara langsung.")

# ================================================================ ORANG 1
with tab1:
    st.header("Data, Pre-processing, dan PCA")

    st.subheader("1. Gambaran data")
    l, r = st.columns([3, 2])
    with l:
        st.dataframe(muat().rename(columns=NAMA), width="stretch", height=300)
    with r:
        st.dataframe(df.rename(columns=NAMA).describe().T[["mean", "std", "min", "50%", "max"]].round(2)
                     .assign(skew=df.skew().values.round(2)).rename(columns=NAMA), width="stretch")
        st.caption("Missing value: " + str(int(df.isna().sum().sum())) +
                   " (seluruh 38 daerah dipakai tanpa imputasi).")
    st.caption("PDRB per kapita rerata 79,42 juta tetapi median 42,36 juta, ditarik ke atas oleh "
               "Kota Kediri (581,56 juta). Skewness 4,17.")

    st.subheader("2. Deteksi outlier")
    l, r = st.columns(2)
    with l:
        st.markdown("**Univariat (aturan 1,5 × IQR)**")
        st.dataframe(pd.DataFrame({"Variabel": [NAMA[k] for k in FITUR],
                                   "Jumlah": [len(P["iqr"][k]) for k in FITUR],
                                   "Daerah": [", ".join(P["iqr"][k]) or "-" for k in FITUR]}),
                     hide_index=True, width="stretch")
    with r:
        st.markdown(f"**Multivariat (Mahalanobis, batas χ² = {P['batas']:.2f})**")
        top = P["mahal"].head(8).reset_index()
        top.columns = ["Daerah", "d²"]
        fig = px.bar(top[::-1], x="d²", y="Daerah", orientation="h",
                     color=top[::-1]["d²"] > P["batas"],
                     color_discrete_map={True: "#d62728", False: "#9aa5b1"})
        fig.add_vline(x=P["batas"], line_dash="dash")
        fig.update_layout(showlegend=False, height=330, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    st.caption("Kota Kediri, Bangkalan, dan Sampang tetap dipertahankan karena mencerminkan kondisi nyata.")

    st.subheader("3. Hasil pre-processing (log + z-score)")
    var = st.selectbox("Variabel", FITUR, format_func=NAMA.get, index=3)
    z_awal = (df - df.mean()) / df.std()
    l, r = st.columns(2)
    for col, data, jdl in [(l, z_awal[var], "Sebelum (z-score saja)"), (r, std[var], "Sesudah (log + z-score)")]:
        f = px.box(y=data, points="all", hover_name=df.index, title=jdl)
        f.update_layout(height=320, margin=dict(t=40, b=10), yaxis_title="z-score")
        col.plotly_chart(f, width="stretch")
    sk = pd.DataFrame({"Sebelum": df.skew(), "Sesudah": std.skew()}).round(2)
    sk.index = [NAMA[i] for i in sk.index]
    st.dataframe(sk.T, width="stretch")
    st.caption("Log menurunkan skewness PDRB 4,17 → 1,47 dan kepadatan 1,74 → 1,05.")

    st.subheader("4. Korelasi")
    pil = st.radio("Tampilkan", ["Sesudah pre-processing", "Data asli"], horizontal=True)
    cm = (std if pil.startswith("Sesudah") else df).corr()
    cm.index = cm.columns = ["Miskin", "RLS", "TPT", "PDRB", "Sanitasi", "Kepadatan"]
    st.plotly_chart(heat(cm, scale="RdBu_r").update_layout(height=420), width="stretch")
    st.caption("Kemiskinan berkorelasi negatif dengan semua indikator, paling kuat dengan lama sekolah (−0,82).")

    st.subheader("5. PCA")
    l, r = st.columns([2, 3])
    with l:
        st.dataframe(P["tabel_pca"].round(3), width="stretch")
        ld = P["loading"].copy(); ld.index = [NAMA[i] for i in ld.index]
        st.dataframe(ld.round(3), width="stretch")
        st.caption("PC1 = tingkat kemajuan sosial-ekonomi (semua loading seragam, kemiskinan negatif). "
                   "PC2 hampir seluruhnya TPT.")
    with r:
        sk2 = P["skor"].copy()
        sk2["Klaster"] = lab["klaster_kmeans"].astype(str)
        fig = px.scatter(sk2, x="PC1", y="PC2", color="Klaster", text=sk2.index,
                         color_discrete_sequence=px.colors.qualitative.Safe)
        fig.update_traces(textposition="top center", textfont_size=9, marker_size=9)
        for v, row in P["loading"].iterrows():
            fig.add_annotation(x=row["PC1"] * 3, y=row["PC2"] * 3, ax=0, ay=0, xref="x", yref="y",
                               axref="x", ayref="y", showarrow=True, arrowhead=2, arrowcolor="#d62728")
            fig.add_annotation(x=row["PC1"] * 3.3, y=row["PC2"] * 3.3, text=v.split("_")[0],
                               showarrow=False, font=dict(color="#d62728", size=11))
        fig.update_layout(height=520, margin=dict(t=10),
                          xaxis_title=f"PC1 ({P['var2'][0]:.1f}%)", yaxis_title=f"PC2 ({P['var2'][1]:.1f}%)")
        st.plotly_chart(fig, width="stretch")

# ================================================================ ORANG 2
with tab2:
    st.header("Algoritma dan Hasil Clustering")
    km_t, gm_t = seleksi_k()

    st.subheader("1. K-Means: memilih jumlah klaster")
    l, r = st.columns(2)
    f = px.line(km_t, x="k", y="WCSS", markers=True, title="Elbow (WCSS)")
    f.update_layout(height=300, margin=dict(t=40, b=10)); l.plotly_chart(f, width="stretch")
    f = px.line(km_t, x="k", y="Silhouette", markers=True, title="Silhouette")
    f.update_traces(line_color="#e8890c"); f.update_layout(height=300, margin=dict(t=40, b=10))
    r.plotly_chart(f, width="stretch")
    st.caption("Elbow tidak menunjukkan siku yang tegas, jadi k dipilih dari Silhouette tertinggi: **k = 2 (0,429)**.")
    st.dataframe(km_t.set_index("k").round(3).T, width="stretch")

    st.subheader("2. Klaster hirarki (complete linkage)")
    l, r = st.columns([2, 3])
    with l:
        st.dataframe(C["sil_link"].rename("Silhouette").round(3).to_frame(), width="stretch")
        st.caption("Single linkage jelek, complete dan average sama (0,429 pada k = 2). Dipilih complete linkage.")
        st.caption(f"Garis potong dendrogram di jarak {C['potong']:.2f}.")
    with r:
        fig, ax = plt.subplots(figsize=(7, 8))
        dendrogram(C["Z"], labels=df.index.tolist(), orientation="right", leaf_font_size=8,
                   color_threshold=C["potong"], ax=ax)
        ax.axvline(C["potong"], color="red", ls="--")
        ax.set_xlabel("Jarak Euclidean")
        st.pyplot(fig)

    st.subheader("3. GMM")
    l, r = st.columns(2)
    for col, ukuran in [(l, "BIC"), (r, "AIC")]:
        f = px.line(gm_t, x="k", y=ukuran, color="tipe", markers=True, title=ukuran)
        f.update_layout(height=300, margin=dict(t=40, b=10)); col.plotly_chart(f, width="stretch")
    st.caption("Kovarians diagonal dipakai karena data hanya 38 baris (kovarians penuh kelebihan parameter). "
               "Jumlah komponen disamakan dengan K-Means agar perbandingan adil.")
    pr = C["prob"].copy(); pr["Maks"] = pr.max(axis=1)
    st.markdown("**Daerah dengan probabilitas keanggotaan terendah**")
    st.dataframe(pr.sort_values("Maks").head(5).round(3), width="stretch")

    st.subheader("4. DBSCAN (pembanding)")
    n_noise = int((lab["klaster_dbscan"] == -1).sum())
    st.write(f"eps = 1,8 dan min_samples = 3 → **{lab['klaster_dbscan'].max()} klaster** dan "
             f"**{n_noise} noise**: " + ", ".join(lab.index[lab["klaster_dbscan"] == -1]) + ".")
    st.caption("Kota Batu kepadatannya rendah, Gresik PDRB tinggi tapi kepadatan seperti kabupaten, "
               "Bangkalan punya kombinasi kemiskinan dan TPT tinggi yang tidak ada duanya.")

    st.subheader("5. Hasil per metode")
    pilih = st.radio("Metode", list(METODE), horizontal=True)
    kol = METODE[pilih]
    sk2 = P["skor"].join(lab[kol].astype(str).rename("Klaster")).join(P["jenis"])
    sk2["Klaster"] = sk2["Klaster"].replace("-1", "Noise")
    l, r = st.columns([3, 2])
    fig = px.scatter(sk2, x="PC1", y="PC2", color="Klaster", symbol="jenis_wilayah", text=sk2.index,
                     color_discrete_sequence=px.colors.qualitative.Safe)
    fig.update_traces(textposition="top center", textfont_size=9, marker_size=10)
    fig.update_layout(height=520, margin=dict(t=10))
    l.plotly_chart(fig, width="stretch")
    with r:
        for no, g in lab.groupby(kol):
            st.markdown(f"**{'Noise' if no == -1 else f'Klaster {no}'}** ({len(g)} daerah)")
            st.write(", ".join(g.index))

# ================================================================ ORANG 3
with tab3:
    st.header("Evaluasi Klaster dan Uji Statistik")

    st.subheader("1. Metrik validitas internal")
    tm = pd.DataFrame({n: metrik(X, lab[c]) for n, c in METODE.items() if n != "DBSCAN"}).T
    rk = pd.DataFrame({"Silhouette": tm["Silhouette"].rank(ascending=False),
                       "Davies-Bouldin": tm["Davies-Bouldin"].rank(),
                       "Calinski-Harabasz": tm["Calinski-Harabasz"].rank(ascending=False)})
    tm["Rata-rata peringkat"] = rk.mean(axis=1)
    nn = lab["klaster_dbscan"] != -1
    if lab.loc[nn, "klaster_dbscan"].nunique() > 1:
        tm.loc["DBSCAN*"] = {**metrik(X[nn.values], lab.loc[nn, "klaster_dbscan"]), "Rata-rata peringkat": np.nan}
    l, r = st.columns([3, 2])
    l.dataframe(tm.round(3), width="stretch")
    l.caption("*DBSCAN dihitung tanpa titik noise, jadi hanya pembanding dan tidak ikut diperingkat.")
    long = tm.drop(columns="Rata-rata peringkat").reset_index().melt("index")
    fig = px.bar(long, x="index", y="value", color="index", facet_col="variable",
                 color_discrete_sequence=px.colors.qualitative.Safe)
    fig.update_yaxes(matches=None, showticklabels=True)
    fig.update_xaxes(title=None, showticklabels=False)
    fig.update_layout(height=300, showlegend=True, legend_title=None, margin=dict(t=30, b=10))
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    st.plotly_chart(fig, width="stretch")

    st.markdown("**Kemiripan antarmetode (Adjusted Rand Index)**")
    names = list(METODE)
    ari = pd.DataFrame([[adjusted_rand_score(lab[METODE[a]], lab[METODE[b]]) for b in names] for a in names],
                       index=names, columns=names)
    l, r = st.columns([2, 3])
    l.plotly_chart(heat(ari, scale="Blues", zmid=None).update_layout(height=320), width="stretch")
    with r:
        if K == 2:
            st.success("Pada k = 2 ketiga metode utama menghasilkan partisi **identik** (ARI = 1,00), "
                       "sehingga rata-rata peringkat sama (2,0) dan **metrik tidak bisa menunjuk "
                       "pemenang**. K-Means dipakai hanya sebagai wakil ketiganya.")
            st.write("Kesepakatan ini wajar: PC1 menyerap hampir 68% varians, data tersusun di satu "
                     "garis dari daerah tertinggal ke maju, dan ketiga algoritma membelahnya di tempat yang sama.")
        else:
            st.info("Pada k > 2 ketiga metode mulai berbeda. Ubah k kembali ke 2 untuk hasil utama laporan.")
        s_i = pd.Series(silhouette_samples(X, lab["klaster_kmeans"]), index=df.index).sort_values()
        st.markdown("**Daerah di perbatasan klaster (silhouette individual terendah)**")
        st.dataframe(s_i.head(3).round(3).rename("Silhouette").to_frame().T, width="stretch")

    # ---- uji statistik pada K-Means (wakil)
    st.subheader("2. Uji asumsi")
    lb = lab["klaster_kmeans"]
    du = std.copy(); du["klaster"] = lb.astype(str)
    sw = [{"Variabel": NAMA[v], "Klaster": n, "n": len(g), "p": stats.shapiro(g[v])[1]}
          for v in FITUR for n, g in du.groupby("klaster") if len(g) >= 3]
    sw = pd.DataFrame(sw); sw["Normal (p > 0,05)"] = sw["p"] > 0.05
    lv = pd.DataFrame({"p Levene": {NAMA[v]: stats.levene(*[g[v].values for _, g in du.groupby("klaster")])[1]
                                    for v in FITUR}})
    lv["Homogen (p > 0,05)"] = lv["p Levene"] > 0.05
    l, r = st.columns(2)
    with l:
        st.markdown(f"**Shapiro-Wilk**: {sw['Normal (p > 0,05)'].sum()} dari {len(sw)} kombinasi normal")
        st.dataframe(sw.round(3), hide_index=True, width="stretch", height=260)
    with r:
        st.markdown("**Levene**")
        st.dataframe(lv.round(3), width="stretch")
        if (lb.value_counts() > len(FITUR)).all():
            chi, dof, pb = box_m(X, lb.values)
            st.markdown(f"**Box's M**: χ² = {chi:.2f}, db = {dof:.0f}, p = {pb:.3f} "
                        + ("(ditolak)" if pb < .05 else "(terpenuhi)"))
        else:
            st.markdown("**Box's M** tidak bisa dihitung (ada klaster dengan anggota ≤ jumlah variabel).")
    st.caption("Asumsi MANOVA tidak terpenuhi sepenuhnya dan ukuran klaster tidak seimbang, "
               "jadi Pillai's trace ditekankan karena lebih tahan terhadap pelanggaran asumsi.")

    st.subheader("3. MANOVA dan uji per indikator")
    st_m = MANOVA.from_formula(" + ".join(FITUR) + " ~ klaster", data=du).mv_test().results["klaster"]["stat"]
    cols = st.columns(4)
    pill, wil = st_m.loc["Pillai's trace"], st_m.loc["Wilks' lambda"]
    cols[0].metric("Pillai's trace", f"{pill['Value']:.3f}")
    cols[1].metric("Wilks' Λ", f"{wil['Value']:.3f}")
    cols[2].metric("F", f"{wil['F Value']:.2f}", f"db {wil['Num DF']:.0f}, {wil['Den DF']:.0f}", delta_color="off")
    cols[3].metric("p-value", "< 0,001" if wil["Pr > F"] < .001 else f"{wil['Pr > F']:.3f}")
    rows = []
    for v in FITUR:
        kel = [g[v].values for _, g in du.groupby("klaster")]
        resid = du[v] - du.groupby("klaster")[v].transform("mean")
        pn, pl = stats.shapiro(resid)[1], stats.levene(*kel)[1]
        if pn > .05 and pl > .05:
            uji, (s, p) = "ANOVA", stats.f_oneway(*kel)
        else:
            uji, (s, p) = "Kruskal-Wallis", stats.kruskal(*kel)
        rows.append({"Variabel": NAMA[v], "Uji": uji, "Statistik": round(s, 2),
                     "p-value": "< 0,001" if p < .001 else round(p, 3), "Signifikan": p < .05})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.warning("Klaster dibentuk dari variabel yang sama dengan yang diuji, sehingga hasil signifikan nyaris "
               "pasti terjadi. Uji ini dibaca sebagai **penegasan profil klaster**, bukan bukti independen.")

    st.subheader("4. Profil klaster")
    prof = dfl.groupby("klaster_kmeans")[FITUR].mean()
    prof.insert(0, "Jumlah daerah", dfl["klaster_kmeans"].value_counts().sort_index())
    prof.columns = ["Jumlah daerah"] + [NAMA[c] for c in FITUR]
    prof.index = [f"Klaster {i}" for i in prof.index]
    l, r = st.columns([3, 2])
    l.markdown("**Rata-rata indikator (skala asli)**")
    l.dataframe(prof.round(2).T, width="stretch")
    pz = std.groupby(lb).mean(); pz.index = [f"Klaster {i}" for i in pz.index]
    pz.columns = ["Miskin", "RLS", "TPT", "PDRB", "Sanitasi", "Kepadatan"]
    r.markdown("**Rata-rata z-score** (merah = tinggi)")
    r.plotly_chart(heat(pz).update_layout(height=250 + 40 * K), width="stretch")

    l, r = st.columns(2)
    with l:
        st.markdown("**Komposisi kabupaten vs kota**")
        ct = pd.crosstab(lb.rename("Klaster"), P["jenis"].rename("Jenis"))
        ct["% Kota"] = (ct.get("Kota", 0) / ct.sum(axis=1) * 100).round(1)
        st.dataframe(ct, width="stretch")
    with r:
        st.markdown("**Anggota klaster**")
        for no, g in lb.groupby(lb):
            st.write(f"**Klaster {no}** ({len(g)}): " + ", ".join(g.index))

    if K == 2:
        st.info("**Temuan menarik:** TPT justru lebih tinggi di klaster 1 (4,71%) daripada klaster 2 (3,40%). "
                "Pengangguran terbuka tidak berjalan seiring kemiskinan. Dugaan yang belum diuji: di kabupaten "
                "banyak penduduk bekerja di sektor informal/pertanian sehingga tidak tercatat menganggur. "
                "Pembagian klaster hampir identik dengan pembagian administratif; pengecualiannya Sidoarjo dan Gresik.")
    elif K == 3:
        st.info("**Analisis tambahan:** klaster 1 (kota/industri) tidak berubah, klaster kabupaten terbelah menjadi "
                "sepuluh kabupaten berkemiskinan tinggi (termasuk empat kabupaten Madura dan empat Tapal Kuda) "
                "dan 17 kabupaten yang lebih mapan. Secara metrik sedikit lebih lemah, tetapi lebih berguna "
                "untuk menentukan prioritas daerah.")

    st.subheader("5. Implikasi dan keterbatasan")
    l, r = st.columns(2)
    l.markdown("**Implikasi kebijakan**\n\n"
               "- Klaster kota/industri: perluasan lapangan kerja dan pelatihan kerja (TPT tertinggi), "
               "serta perhatian pada kantong miskin seperti Gresik (9,95%).\n"
               "- Klaster kabupaten: pendidikan dan sanitasi (lama sekolah 7,64 th, di bawah wajib belajar 9 th), "
               "terutama sepuluh kabupaten berkemiskinan tinggi.")
    r.markdown("**Keterbatasan**\n\n"
               "- Data satu tahun (cross-section), 38 pengamatan.\n"
               "- k = 2 menghasilkan pembagian kasar; metrik tidak membedakan tiga metode utama.\n"
               "- GMM memakai kovarians diagonal; uji MANOVA bersifat sirkular.\n"
               "- Akses air minum layak tidak tersedia; hasil sensitif terhadap transformasi dan penskalaan.")
