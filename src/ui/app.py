"""Interface de démonstration : streamlit run src/ui/app.py (API_URL, défaut http://localhost:8000).

Onglets : prédire (film du catalogue) · top recommandations · nouveau film (démarrage à froid, robustesse aux
modalités manquantes, « qui aimera ce film ? ») · le modèle. N'utilise que les points d'accès publics de l'API.
"""
from __future__ import annotations

import html
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import altair as alt
import pandas as pd
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")
LINKS = {"MLflow": "http://localhost:5000", "Grafana": "http://localhost:3000", "Prometheus": "http://localhost:9090",
         "API (Swagger)": "http://localhost:8000/docs"}
GENRES = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama", "Family", "Fantasy", "Film-Noir",
          "History", "Horror", "Music", "Mystery", "Romance", "Science Fiction", "TV Movie", "Thriller", "War", "Western"]
GENRE_ICON = {"Action": "💥", "Adventure": "🧭", "Animation": "🎨", "Comedy": "😂", "Crime": "🕵️", "Documentary": "🎥",
              "Drama": "🎭", "Family": "👨‍👩‍👧", "Fantasy": "🐉", "Film-Noir": "🚬", "History": "🏛️", "Horror": "👻",
              "Music": "🎵", "Mystery": "🔍", "Romance": "❤️", "Science Fiction": "🚀", "TV Movie": "📺", "Thriller": "🔪",
              "War": "🎖️", "Western": "🤠"}
MOD_FR = {"text": "Synopsis", "image": "Affiche", "meta": "Métadonnées", "id": "Collaboratif (identifiant)"}
MOD_ICON = {"text": "📝", "image": "🖼️", "meta": "🏷️", "id": "👥"}
MOD_COLOR = {"text": "#2563eb", "image": "#db2777", "meta": "#d97706", "id": "#059669"}
PANEL = [1, 5, 15, 68, 105, 232, 414, 474, 599]           # utilisateurs MovieLens pour « qui aimera ce film ? »
SEED_WORDS = ["the", "of", "a", "man", "love", "night", "star", "war", "life", "day", "girl", "king", "world", "dead",
              "house", "story", "last", "time", "black", "blue", "city", "american", "little", "big", "lost", "dark"]
EXAMPLE = {"title": "Orbite perdue", "overview": "A retired astronaut is called back to space to rescue her former crew from a "
           "failing station orbiting a distant moon, while a mysterious signal threatens to tear the mission apart.",
           "genres": ["Science Fiction", "Adventure", "Thriller"], "year": 2025, "runtime": 128, "language": "en"}

st.set_page_config(page_title="Projet 10 — Recommandation multimodale", page_icon="🎬", layout="wide")

CSS = """
<style>
.block-container { padding-top: 1.2rem; }
.hero { background: linear-gradient(120deg, #1e3a8a 0%, #4f46e5 55%, #db2777 100%); color: white; border-radius: 18px;
        padding: 26px 32px; margin-bottom: 18px; box-shadow: 0 8px 24px rgba(30,58,138,.25); }
.hero h1 { margin: 0; font-size: 2.1rem; color: white; } .hero p { margin: 6px 0 0; color: #e0e7ff; font-size: 1.02rem; }
.kpis { display: flex; gap: 12px; margin-top: 16px; flex-wrap: wrap; }
.kpi { background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25); border-radius: 12px; padding: 8px 14px; }
.kpi b { display: block; font-size: 1.25rem; } .kpi span { font-size: .78rem; color: #e0e7ff; }
.card { background: white; color: #0f172a; border: 1px solid #e5e7eb; border-radius: 14px; padding: 16px 18px; margin-bottom: 12px;
        box-shadow: 0 2px 8px rgba(15,23,42,.05); }
.score { font-size: 3rem; font-weight: 800; color: #1e3a8a; line-height: 1; }
.stars { font-size: 1.9rem; color: #f59e0b; letter-spacing: 2px; } .muted { color: #64748b; font-size: .88rem; }
.chip { display: inline-block; padding: 3px 10px; border-radius: 999px; margin: 2px 4px 2px 0; font-size: .82rem;
        background: #eef2ff; color: #3730a3; border: 1px solid #c7d2fe; }
.chip.off { background: #f1f5f9; color: #94a3b8; border-color: #e2e8f0; text-decoration: line-through; }
.bar { height: 12px; border-radius: 6px; } .barbg { background: #f1f5f9; border-radius: 6px; width: 100%; }
.movie { border: 1px solid #e5e7eb; border-radius: 14px; padding: 12px 14px; margin-bottom: 10px; background: white; color: #0f172a; }
.movie .rank { font-size: 1.4rem; font-weight: 800; color: #4f46e5; margin-right: 8px; }
.movie .t { font-weight: 700; font-size: 1.02rem; } .w { padding: 1px 3px; border-radius: 4px; }
.card code { color: #be185d; background: #fdf2f8; }
.verdict { padding: 10px 14px; border-radius: 10px; font-weight: 600; margin-top: 8px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- appels API
@st.cache_data(ttl=30, show_spinner=False)
def model_info() -> dict:
    return requests.get(f"{API}/model-info", timeout=5).json()


@st.cache_data(ttl=600, show_spinner=False)
def search(q: str, limit: int = 30) -> list[dict]:
    return requests.get(f"{API}/movies", params={"q": q, "limit": limit}, timeout=10).json()


@st.cache_data(ttl=600, show_spinner=False)
def candidates() -> pd.DataFrame:
    """Échantillon large du catalogue, obtenu par plusieurs recherches (l'API ne pagine pas)."""
    seen: dict[int, dict] = {}
    for w in SEED_WORDS:
        for h in search(w, 100):
            seen[h["movie_id"]] = h
    return pd.DataFrame(seen.values())


def call(endpoint: str, fields: dict, poster=None) -> dict:
    files = {"poster": (poster.name, poster.getvalue(), poster.type)} if poster is not None else None
    r = requests.post(f"{API}/{endpoint}", data={"data": json.dumps(fields)}, files=files, timeout=120)
    out = r.json()
    if r.status_code != 200:
        raise RuntimeError(f"{r.status_code} : {out.get('error', out)}")
    return out


def predict_many(fields_list: list[dict]) -> list[dict]:
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(lambda f: call("predict", f), fields_list))


# --------------------------------------------------------------------------- rendu
def stars(x: float) -> str:
    n = max(0, min(5, round(x)))
    return "★" * n + "☆" * (5 - n)


def score_card(out: dict, title: str = "") -> None:
    conf = out["confidence"]
    cc = "#059669" if conf >= 0.6 else "#d97706" if conf >= 0.35 else "#dc2626"
    chips = "".join(f"<span class='chip'>{MOD_ICON[m]} {MOD_FR[m]}</span>" for m in out["modalities_used"])
    chips += "".join(f"<span class='chip off'>{MOD_ICON[m]} {MOD_FR[m]}</span>" for m in out["missing_modalities"])
    st.markdown(f"""<div class='card'><div class='muted'>{html.escape(title)}</div>
      <div style='display:flex;align-items:center;gap:22px;margin:6px 0'>
        <div class='score'>{out['prediction']:.2f}</div>
        <div><div class='stars'>{stars(out['prediction'])}</div><div class='muted'>note prédite sur 5</div></div>
        <div style='margin-left:auto;text-align:right'><div style='font-size:1.5rem;font-weight:700;color:{cc}'>{conf:.0%}</div>
        <div class='muted'>confiance</div></div></div>
      <div>{chips}</div>
      <div class='muted' style='margin-top:6px'>Utilisateur {'connu' if out['known_user'] else 'nouveau'} · historique de
      {out['history_length']} note(s) · {out['latency_ms']:.0f} ms · {out['model_version']}</div></div>""", unsafe_allow_html=True)


def weight_bars(weights: dict[str, float], caption: str) -> None:
    rows = "".join(f"<div style='display:flex;align-items:center;gap:10px;margin:5px 0'><div style='width:190px'>"
                   f"{MOD_ICON[m]} {MOD_FR[m]}</div><div class='barbg'><div class='bar' style='width:{max(v, 0) * 100:.0f}%;"
                   f"background:{MOD_COLOR[m]}'></div></div><div style='width:48px;text-align:right'>{v:.0%}</div></div>"
                   for m, v in sorted(weights.items(), key=lambda kv: -kv[1]))
    st.markdown(f"<div class='card'><b>Poids de la fusion</b><div class='muted'>{caption}</div>{rows}</div>", unsafe_allow_html=True)


def shapley_chart(e: dict) -> None:
    df = pd.DataFrame([{"modalité": f"{MOD_ICON[m]} {MOD_FR[m]}", "contribution": v, "m": m} for m, v in e["shapley"].items()])
    ch = alt.Chart(df).mark_bar(cornerRadius=4).encode(
        x=alt.X("contribution:Q", title="contribution à la note (étoiles)"), y=alt.Y("modalité:N", sort="-x", title=None),
        color=alt.condition("datum.contribution > 0", alt.value("#059669"), alt.value("#dc2626")),
        tooltip=["modalité", alt.Tooltip("contribution:Q", format="+.3f")]).properties(height=170)
    st.altair_chart(ch, width="stretch")
    st.markdown(f"<div class='muted'>Sans aucune modalité, le modèle prédirait <b>{e['baseline_no_modality']:.2f}</b> ; "
                f"chaque barre est la valeur de Shapley exacte de la modalité (16 combinaisons évaluées) → "
                f"<b>{e['prediction']:.2f}</b>.</div>", unsafe_allow_html=True)


def highlight(text: str, words: list) -> str:
    imp: dict[str, float] = {}
    for w, d in words:
        k = re.sub(r"\W", "", w.lower())
        if k and abs(d) > abs(imp.get(k, 0)):
            imp[k] = d
    top = max((abs(v) for v in imp.values()), default=1) or 1
    out = []
    for tok in re.split(r"(\s+)", text):
        k = re.sub(r"\W", "", tok.lower())
        if k in imp:
            a = 0.15 + 0.6 * abs(imp[k]) / top
            col = f"rgba(5,150,105,{a:.2f})" if imp[k] > 0 else f"rgba(220,38,38,{a:.2f})"
            out.append(f"<span class='w' style='background:{col}' title='{imp[k]:+.3f}'>{html.escape(tok)}</span>")
        else:
            out.append(html.escape(tok))
    return "".join(out)


def genre_chips(genres: list[str]) -> str:
    return "".join(f"<span class='chip'>{GENRE_ICON.get(g, '🎬')} {html.escape(g)}</span>" for g in genres)


# --------------------------------------------------------------------------- en-tête
try:
    info = model_info()
except Exception as exc:  # noqa: BLE001
    st.error(f"API injoignable ({API}) : {exc}")
    st.stop()
m = info.get("reference_metrics") or {}
st.markdown(f"""<div class='hero'><h1>🎬 Recommandation de films multimodale</h1>
<p>Quelle note cet utilisateur donnerait-il à ce film — même s'il vient de sortir et que personne ne l'a encore noté ?</p>
<div class='kpis'>
 <div class='kpi'><b>{info['variant']}</b><span>fusion retenue</span></div>
 <div class='kpi'><b>{m.get('cold_rmse', float('nan')):.3f}</b><span>RMSE films jamais notés</span></div>
 <div class='kpi'><b>{m.get('test_rmse', float('nan')):.3f}</b><span>RMSE films connus</span></div>
 <div class='kpi'><b>4</b><span>modalités : 📝 🖼️ 🏷️ 👥</span></div>
 <div class='kpi'><b>{info['model_version'].split(':')[-1]}</b><span>version champion (MLflow)</span></div>
</div></div>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("👤 Utilisateur")
    uid = st.number_input("Identifiant MovieLens (1–610)", min_value=0, max_value=610, value=5, step=1,
                          help="Les utilisateurs sont ceux du jeu MovieLens, identifiés par un numéro. 0 = nouvel utilisateur "
                               "sans historique (aucun compte, aucune donnée personnelle).")
    st.caption("Aucun compte : le modèle connaît l'historique de notes des 610 utilisateurs MovieLens.")
    st.divider()
    st.header("🔗 Coulisses MLOps")
    for k, v in LINKS.items():
        st.markdown(f"- [{k}]({v})")
    st.divider()
    st.caption("Projet 10 · F. Berrima & N. Akhsay · ING5 DS-A · Université SESAME")
user = int(uid) or None

tab_pred, tab_top, tab_cold, tab_model = st.tabs(["🎯 Prédire une note", "🏆 Top recommandations",
                                                  "🆕 Nouveau film (démarrage à froid)", "🧠 Le modèle"])

# --------------------------------------------------------------------------- 1. prédire
with tab_pred:
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        q = st.text_input("🔎 Rechercher un film du catalogue", "Matrix")
        hits = search(q) if q else []
        choice = st.selectbox("Film", hits, format_func=lambda h: f"{h['title']} ({h['year'] or '?'})") if hits else None
        if choice:
            st.markdown(genre_chips(choice["genres"]), unsafe_allow_html=True)
        poster = st.file_uploader("🖼️ Remplacer l'affiche (facultatif)", type=["jpg", "jpeg", "png", "webp"], key="p1")
        if poster:
            st.image(poster, width=160)
        go = st.button("Prédire la note", type="primary", width="stretch", disabled=choice is None)
    with right:
        if go and choice:
            fields = {"user_id": user, "movie_id": choice["movie_id"]}
            try:
                out = call("predict", fields, poster)
                e = call("explain", fields, poster)
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))
            else:
                score_card(out, f"{choice['title']} — utilisateur {user or 'nouveau'}")
                weight_bars(out["contributions"], "part de chaque modalité dans la prédiction (porte de fusion)")
                st.markdown("<div class='card'><b>Pourquoi cette note ?</b></div>", unsafe_allow_html=True)
                shapley_chart(e)
        else:
            st.info("Choisissez un film puis **Prédire la note**. Astuce : comparez la même note pour deux utilisateurs "
                    "différents (barre latérale) — la prédiction est personnalisée.")

# --------------------------------------------------------------------------- 2. top recommandations
with tab_top:
    st.markdown("Classe un échantillon du catalogue pour l'utilisateur choisi : c'est l'usage réel d'un système de "
                "recommandation. Chaque film est noté par l'API (fusion des 4 modalités).")
    c1, c2, c3 = st.columns([2, 1, 1])
    want = c1.multiselect("Genres souhaités (vide = tous)", GENRES, default=["Science Fiction"])
    n_cand = c2.slider("Films évalués", 20, 150, 60, step=10)
    k = c3.slider("Afficher le top", 5, 15, 8)
    if st.button("🏆 Recommander", type="primary"):
        cand = candidates()
        if want:
            cand = cand[cand["genres"].apply(lambda g: any(x in g for x in want))]
        cand = cand.sample(min(n_cand, len(cand)), random_state=user or 0) if len(cand) else cand
        if cand.empty:
            st.warning("Aucun film trouvé pour ces genres.")
        else:
            with st.spinner(f"Évaluation de {len(cand)} films…"):
                outs = predict_many([{"user_id": user, "movie_id": int(i)} for i in cand["movie_id"]])
            cand = cand.assign(note=[o["prediction"] for o in outs], confiance=[o["confidence"] for o in outs],
                               poids=[o["contributions"] for o in outs]).sort_values("note", ascending=False)
            colA, colB = st.columns([1.3, 1], gap="large")
            with colA:
                for r, row in enumerate(cand.head(k).itertuples(), 1):
                    dom = max(row.poids, key=row.poids.get)
                    st.markdown(f"""<div class='movie'><span class='rank'>#{r}</span><span class='t'>{html.escape(row.title)}</span>
                      <span class='muted'> ({row.year or '?'})</span><span style='float:right' class='stars'>{stars(row.note)}</span><br>
                      {genre_chips(row.genres)}<div class='muted'>note prédite <b>{row.note:.2f}</b> · confiance {row.confiance:.0%} ·
                      modalité dominante {MOD_ICON[dom]} {MOD_FR[dom]}</div></div>""", unsafe_allow_html=True)
            with colB:
                st.markdown("**Distribution des notes prédites**")
                st.altair_chart(alt.Chart(cand).mark_bar(color="#4f46e5", cornerRadius=3).encode(
                    x=alt.X("note:Q", bin=alt.Bin(step=0.25), title="note prédite"), y=alt.Y("count()", title="films")
                ).properties(height=220), width="stretch")
                st.markdown("**À éviter pour cet utilisateur**")
                for row in cand.tail(3).itertuples():
                    st.markdown(f"<div class='muted'>{stars(row.note)} {html.escape(row.title)} ({row.note:.2f})</div>",
                                unsafe_allow_html=True)

# --------------------------------------------------------------------------- 3. nouveau film
with tab_cold:
    st.markdown("Un film **qui vient de sortir** n'a aucune note : le filtrage collaboratif classique ne peut rien dire. "
                "Notre modèle le décrit par son **contenu** (synopsis, affiche, métadonnées).")
    if st.button("✨ Remplir avec un exemple"):
        for key, v in EXAMPLE.items():
            st.session_state[f"cold_{key}"] = v
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.text_input("Titre (affichage seulement)", key="cold_title")
        ov = st.text_area("📝 Synopsis (anglais)", key="cold_overview", height=120)
        img = st.file_uploader("🖼️ Affiche", type=["jpg", "jpeg", "png", "webp"], key="cold_poster")
        if img:
            st.image(img, width=160)
        g = st.multiselect("🏷️ Genres", GENRES, key="cold_genres")
        a, b, c = st.columns(3)
        y = a.number_input("Année", 0, 2030, key="cold_year", help="0 = inconnue")
        rt = b.number_input("Durée (min)", 0, 600, key="cold_runtime", help="0 = inconnue")
        lang = c.text_input("Langue (ISO)", key="cold_language")
        cold_go = st.button("Prédire pour ce nouveau film", type="primary", width="stretch")
    content = {k2: v for k2, v in {"overview": ov or None, "genres": g or None, "year": y or None, "runtime_min": rt or None,
                                   "language": lang or None}.items() if v}
    with right:
        if cold_go:
            if not content and img is None:
                st.warning("Donnez au moins une information sur le film (synopsis, affiche ou métadonnées).")
            else:
                try:
                    out = call("predict", {"user_id": user, **content}, img)
                    e = call("explain", {"user_id": user, **content}, img)
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
                else:
                    score_card(out, f"{st.session_state.get('cold_title') or 'Nouveau film'} — utilisateur {user or 'nouveau'}")
                    t1, t2, t3 = st.tabs(["🔍 Explication", "🧪 Et si une modalité manque ?", "👥 Qui aimera ce film ?"])
                    with t1:
                        shapley_chart(e)
                        if ov and e.get("top_words"):
                            st.markdown("**Mots du synopsis qui font monter (vert) ou baisser (rouge) la note**")
                            st.markdown(f"<div class='card'>{highlight(ov, e['top_words'])}</div>", unsafe_allow_html=True)
                    with t2:
                        variants = {"Toutes les modalités": (content, img)}
                        if ov:
                            variants["Sans synopsis"] = ({k2: v for k2, v in content.items() if k2 != "overview"}, img)
                        if img is not None:
                            variants["Sans affiche"] = (content, None)
                        meta_keys = {"genres", "year", "runtime_min", "language"}
                        if meta_keys & content.keys():
                            variants["Sans métadonnées"] = ({k2: v for k2, v in content.items() if k2 not in meta_keys}, img)
                        rows = []
                        for name, (cf, im) in variants.items():
                            if not cf and im is None:
                                continue
                            o = call("predict", {"user_id": user, **cf}, im)
                            rows.append({"scénario": name, "note": o["prediction"], "confiance": o["confidence"]})
                        df = pd.DataFrame(rows)
                        st.altair_chart(alt.Chart(df).mark_bar(cornerRadius=4).encode(
                            x=alt.X("confiance:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                            y=alt.Y("scénario:N", sort=None, title=None), color=alt.Color("confiance:Q", legend=None,
                                                                                         scale=alt.Scale(scheme="blues")),
                            tooltip=["scénario", alt.Tooltip("note:Q", format=".2f"), alt.Tooltip("confiance:Q", format=".0%")]
                        ).properties(height=40 * len(df) + 30), width="stretch")
                        st.dataframe(df.style.format({"note": "{:.2f}", "confiance": "{:.0%}"}), hide_index=True,
                                     width="stretch")
                        st.caption("Le modèle continue de prédire quand une modalité manque (fusion masquée) ; la confiance "
                                   "baisse avec le nombre de modalités disponibles.")
                    with t3:
                        outs = predict_many([{"user_id": u, **content} for u in PANEL]) if img is None else \
                            [call("predict", {"user_id": u, **content}, img) for u in PANEL]
                        df = pd.DataFrame({"utilisateur": [f"#{u}" for u in PANEL], "note": [o["prediction"] for o in outs]})
                        st.altair_chart(alt.Chart(df).mark_bar(cornerRadius=4).encode(
                            x=alt.X("note:Q", scale=alt.Scale(domain=[0, 5]), title="note prédite"),
                            y=alt.Y("utilisateur:N", sort="-x", title=None),
                            color=alt.Color("note:Q", scale=alt.Scale(scheme="redyellowgreen", domain=[1, 5]), legend=None),
                            tooltip=["utilisateur", alt.Tooltip("note:Q", format=".2f")]).properties(height=280),
                            width="stretch")
                        best = df.sort_values("note").iloc[-1]
                        st.markdown(f"<div class='verdict' style='background:#ecfdf5;color:#065f46'>🎯 À recommander en priorité "
                                    f"à l'utilisateur {best.utilisateur} ({best.note:.2f} ★)</div>", unsafe_allow_html=True)
                        st.caption("Même film, utilisateurs différents : la prédiction dépend de l'historique de chacun.")
        else:
            st.info("Décrivez un film (ou cliquez **Remplir avec un exemple**), puis **Prédire**. Essayez ensuite de retirer "
                    "le synopsis ou l'affiche : le modèle s'adapte.")

# --------------------------------------------------------------------------- 4. le modèle
with tab_model:
    a, b = st.columns([1.2, 1], gap="large")
    with a:
        st.subheader("Architecture")
        st.graphviz_chart("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];
          T [label="📝 Synopsis\\nSentence-BERT", fillcolor="#dbeafe"]; I [label="🖼️ Affiche\\nResNet-50", fillcolor="#fce7f3"];
          M [label="🏷️ Métadonnées\\ngenres, année, durée…", fillcolor="#fef3c7"]; D [label="👥 Identifiant\\n(collaboratif)", fillcolor="#d1fae5"];
          U [label="👤 Utilisateur\\n+ 30 dernières notes", fillcolor="#ede9fe"];
          F [label="Fusion tardive masquée\\n(têtes unimodales pondérées)", fillcolor="#1e3a8a", fontcolor="white"];
          R [label="⭐ Note prédite\\n+ confiance + explication", fillcolor="#f1f5f9"];
          T -> F; I -> F; M -> F; D -> F; U -> F; F -> R; }""")
        st.subheader("Chaîne MLOps")
        st.graphviz_chart("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f8fafc", fontname="Helvetica", fontsize=10];
          A [label="MovieLens + TMDB"]; B [label="DVC\\npipeline versionné"]; C [label="Optuna + MLflow\\n5 graines"];
          D [label="Registre MLflow\\nalias champion"]; E [label="API FastAPI\\n(Docker)"]; F2 [label="Prometheus\\nGrafana"];
          G [label="Dérive détectée\\n→ challenger"]; A -> B -> C -> D -> E -> F2 -> G; G -> D [style=dashed]; }""")
    with b:
        st.subheader("Fiche d'identité")
        src = info.get("source") or {}
        st.markdown(f"""<div class='card'>
          <b>Version servie</b> : {info['model_version']} (alias <code>champion</code>)<br>
          <b>Source</b> : <code>{src.get('uri', '?')}</code><br>
          <b>Variante</b> : {info['variant']} · graine {info.get('trained_seed')}<br>
          <b>Modalités</b> : {' '.join(MOD_ICON[x] + ' ' + MOD_FR[x] for x in info['modalities'])}<br>
          <b>Commit</b> : <code>{info.get('git_commit')}</code> · <b>données</b> : <code>{info.get('data_version')}</code></div>""",
                    unsafe_allow_html=True)
        st.subheader("Performances de référence")
        perf = pd.DataFrame([{"mesure": "RMSE validation", "valeur": m.get("val_rmse")},
                             {"mesure": "RMSE test (films connus)", "valeur": m.get("test_rmse")},
                             {"mesure": "RMSE films jamais notés", "valeur": m.get("cold_rmse")},
                             {"mesure": "NDCG@10 test", "valeur": m.get("test_ndcg10")}])
        st.dataframe(perf.style.format({"valeur": "{:.3f}"}), hide_index=True, width="stretch")
        st.subheader("Limites (IA responsable)")
        st.markdown("- Note estimée : erreur typique ≈ 0,8 étoile ; notes extrêmes mal prédites.\n"
                    "- Confiance heuristique, non calibrée.\n"
                    "- 610 utilisateurs MovieLens (1996–2018), majoritairement anglophones.\n"
                    "- Aucune donnée personnelle demandée ; journal pseudonymisé (SHA-256 salé), 90 jours.")
        st.markdown(f"[📄 Fiche modèle complète]({info.get('model_card', '#')})")
