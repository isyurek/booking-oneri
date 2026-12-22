from pathlib import Path
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Booking Şehir Öneri Sistemi", layout="wide")
st.title("Booking.com Şehir Öneri Uygulaması")

DATA_PATH = Path(__file__).parent / "veri" / "train_set.csv"


@st.cache_data
def veriyi_yukle(yol: Path):
    df = pd.read_csv(yol, engine="python", on_bad_lines="skip")
    if len(df.columns) == 1:
        df = pd.read_csv(yol, sep=None, engine="python", on_bad_lines="skip")
    df.columns = df.columns.astype(str).str.strip()

    df["checkin"] = pd.to_datetime(df["checkin"], errors="coerce")
    df["checkout"] = pd.to_datetime(df["checkout"], errors="coerce")
    df = df.dropna(subset=["checkin", "checkout"])

    sehir_sayilari = df["city_id"].value_counts()
    kullanici_sayilari = df["user_id"].value_counts()
    sepetler = df.groupby("utrip_id")["city_id"].nunique()
    ulke_sayilari = df["booker_country"].value_counts()

    seyahat_tarihleri = df.groupby("utrip_id")["checkin"].min().sort_values()
    ayrim = int(len(seyahat_tarihleri) * 0.8)
    egitim = df[df["utrip_id"].isin(seyahat_tarihleri.index[:ayrim])]
    test = df[df["utrip_id"].isin(seyahat_tarihleri.index[ayrim:])]

    return df, sehir_sayilari, kullanici_sayilari, sepetler, ulke_sayilari, egitim, test


@st.cache_data
def kurallari_uret(df: pd.DataFrame, destek: float, guven: float):
    ilk_100_sehir = df["city_id"].value_counts().head(100).index
    alt_veri = df[df["city_id"].isin(ilk_100_sehir)]
    sepet_tablosu = pd.crosstab(alt_veri["utrip_id"], alt_veri["city_id"]) > 0

    sik_ogeler = apriori(sepet_tablosu, min_support=destek, use_colnames=True)
    ikili_kumeler = sik_ogeler[sik_ogeler["itemsets"].apply(len) >= 2]
    if len(ikili_kumeler) == 0:
        return pd.DataFrame(), ilk_100_sehir

    kurallar = association_rules(sik_ogeler, metric="confidence", min_threshold=guven)
    return kurallar, ilk_100_sehir


if not DATA_PATH.exists():
    st.error("veri/train_set.csv bulunamadı. Dosyayı booking/veri içine koy.")
    st.stop()

df, sehir_sayilari, kullanici_sayilari, sepetler, ulke_sayilari, egitim, test = veriyi_yukle(DATA_PATH)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Toplam Kayıt", f"{len(df):,}")
k2.metric("Kullanıcı", f"{df['user_id'].nunique():,}")
k3.metric("Şehir", f"{df['city_id'].nunique():,}")
k4.metric("Seyahat (Sepet)", f"{df['utrip_id'].nunique():,}")

sekme1, sekme2, sekme3 = st.tabs([
    "1. Popülerlik & Test",
    "2. Birliktelik (Apriori) Öneri",
    "3. Ülke Bazlı Öneri",
])

with sekme1:
    top_k = st.slider("Top-K şehir sayısı", 5, 20, 10)
    rez_top = set(egitim["city_id"].value_counts().head(top_k).index)
    usr_top = set(
        egitim.groupby("city_id")["user_id"].nunique().sort_values(ascending=False).head(top_k).index
    )
    test_sepetleri = test.groupby("utrip_id")["city_id"].apply(set)

    rez_hit = sum(len(s & rez_top) > 0 for s in test_sepetleri) / max(len(test_sepetleri), 1)
    usr_hit = sum(len(s & usr_top) > 0 for s in test_sepetleri) / max(len(test_sepetleri), 1)
    coverage = len(rez_top) / max(df["city_id"].nunique(), 1)

    m1, m2, m3 = st.columns(3)
    m1.metric(f"Rezervasyon Hit@{top_k}", f"%{rez_hit * 100:.2f}")
    m2.metric(f"Kullanıcı Hit@{top_k}", f"%{usr_hit * 100:.2f}")
    m3.metric(f"Coverage@{top_k}", f"%{coverage * 100:.4f}")

    fig, ax = plt.subplots(figsize=(9, 4))
    sehir_sayilari.head(top_k).plot(kind="bar", ax=ax)
    ax.set_xlabel("city_id")
    ax.set_ylabel("Rezervasyon Sayısı")
    ax.set_title(f"En Popüler {top_k} Şehir")
    st.pyplot(fig)
    plt.close(fig)

with sekme2:
    c_sol, c_sag = st.columns(2)
    destek = c_sol.select_slider("Destek eşiği (support)", options=[0.02, 0.01, 0.005], value=0.01)
    guven = c_sag.slider("Güven eşiği (confidence)", 0.1, 0.9, 0.3, 0.05)

    kurallar, ilk_100_sehir = kurallari_uret(df, destek, guven)
    if kurallar.empty:
        st.warning("Bu eşiklerde kural bulunamadı. Destek eşiğini 0.005 yapmayı dene.")
    else:
        secili_sehir = st.selectbox("Referans şehir (city_id)", sorted(ilk_100_sehir))
        eslesen = kurallar[kurallar["antecedents"].apply(lambda s: secili_sehir in s)].sort_values(
            "lift", ascending=False
        )
        if eslesen.empty:
            st.warning("Bu şehir için kural çıkmadı. Başka bir şehir seç veya eşiği düşür.")
        else:
            tablo = eslesen[["antecedents", "consequents", "support", "confidence", "lift"]].head(10).copy()
            tablo["antecedents"] = tablo["antecedents"].apply(lambda s: ", ".join(map(str, sorted(s))))
            tablo["consequents"] = tablo["consequents"].apply(lambda s: ", ".join(map(str, sorted(s))))
            st.dataframe(tablo, use_container_width=True)

with sekme3:
    with st.form("ulke_formu"):
        ulke = st.selectbox("Ülke (booker_country)", ulke_sayilari.head(30).index)
        min_kayit = st.number_input("Şehir için en az rezervasyon", min_value=1, value=5)
        gonder = st.form_submit_button("Öneri Getir")

    if gonder:
        liste = df[df["booker_country"] == ulke]["city_id"].value_counts()
        liste = liste[liste >= min_kayit].head(10)
        st.metric("Aday Şehir Sayısı", len(liste))
        if liste.empty:
            st.warning("Bu eşikle aday şehir çıkmadı; alt sınırı düşür.")
        else:
            st.dataframe(liste.rename("rezervasyon_sayisi"), use_container_width=True)
        with st.expander("Genel Top-10 ile Ortak Şehirler"):
            ortak = sorted(set(sehir_sayilari.head(10).index) & set(liste.index))
            st.write(ortak if ortak else "Ortak şehir yok.")