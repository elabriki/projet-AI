import streamlit as st
import pandas as pd
import altair as alt

st.set_page_config(page_title="Surveillance Hôpital", layout="wide")
st.title("Tableau de bord — Surveillance du masque et de la distanciation")

# Charger les événements bruts et les agréger proprement
df_raw = pd.read_json("data/events.jsonl", lines=True)

try:
    df_agg = pd.read_parquet("data/agregats.parquet")
except Exception:
    df_agg = pd.DataFrame()

# Si le fichier parquet est ancien ou incomplet, recalculer à partir des événements
if "taux_conformite" not in df_agg.columns:
    df_raw["minute"] = pd.to_datetime(df_raw["timestamp"]).dt.floor("min")
    df_agg = df_raw.groupby(["zone", "minute"], as_index=False).agg(
        total_personnes=("persons", "sum"),
        total_sans_masque=("no_mask", "sum"),
        total_mal_porte=("bad_mask", "sum"),
        total_violations=("violations", "sum")
    )
    df_agg["taux_conformite"] = (
        1 - (df_agg["total_sans_masque"] + df_agg["total_mal_porte"]) / df_agg["total_personnes"].replace(0, 1)
    ).round(2)
    df_agg["alerte"] = df_agg.apply(
        lambda r: "OUI" if (r["taux_conformite"] < 0.70 or r["total_violations"] > 3) else "NON", axis=1
    )

# 1. Indicateurs clés (KPI)
col1, col2, col3 = st.columns(3)
col1.metric("Taux de conformité moyen", f"{df_agg['taux_conformite'].mean() * 100:.1f} %")
col2.metric("Total violations de distance", int(df_agg["total_violations"].sum()))
col3.metric("Alertes déclenchées", int((df_agg["alerte"] == "OUI").sum()))

st.divider()

# 2. Graphiques principaux
c1, c2 = st.columns(2)

with c1:
    st.subheader("Évolution du taux de conformité du masque")
    chart_line = alt.Chart(df_agg).mark_line(point=True).encode(
        x=alt.X("minute:T", title="Temps (minute)"),
        y=alt.Y("taux_conformite:Q", title="Taux de conformité", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("zone:N", title="Zone")
    )
    st.altair_chart(chart_line, use_container_width=True)

with c2:
    st.subheader("Violations de distance par zone")
    chart_bar = alt.Chart(df_agg).mark_bar().encode(
        x=alt.X("zone:N", title="Zone hospitalière"),
        y=alt.Y("total_violations:Q", title="Nombre de violations"),
        color=alt.Color("zone:N", legend=None)
    )
    st.altair_chart(chart_bar, use_container_width=True)

# 3. Carte de chaleur heure x zone
st.subheader("Carte de chaleur des périodes à risque (Heure × Zone)")
df_agg["heure"] = pd.to_datetime(df_agg["minute"]).dt.hour
heatmap = alt.Chart(df_agg).mark_rect().encode(
    x=alt.X("heure:O", title="Heure de la journée"),
    y=alt.Y("zone:N", title="Zone"),
    color=alt.Color("total_violations:Q", title="Violations", scale=alt.Scale(scheme="reds"))
)
st.altair_chart(heatmap, use_container_width=True)

# 4. Tableaux
st.subheader("Synthèse des agrégats (par zone et par minute)")
st.dataframe(df_agg, use_container_width=True)

st.subheader("Derniers événements bruts enregistrés")
st.dataframe(df_raw.tail(15), use_container_width=True)
