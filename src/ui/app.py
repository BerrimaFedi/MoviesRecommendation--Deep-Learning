"""Interface de démonstration : streamlit run src/ui/app.py (API_URL, défaut http://localhost:8000)."""
from __future__ import annotations

import json
import os

import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")
GENRES = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama", "Family", "Fantasy", "Film-Noir",
          "History", "Horror", "Music", "Mystery", "Romance", "Science Fiction", "TV Movie", "Thriller", "War", "Western"]
MOD_FR = {"text": "synopsis", "image": "affiche", "meta": "métadonnées", "id": "identifiant (collaboratif)"}

st.set_page_config(page_title="Projet 10 — Recommandation multimodale", page_icon="🎬", layout="wide")
st.title("🎬 Quelle note cet utilisateur donnerait-il à ce film ?")

try:
    info = requests.get(f"{API}/model-info", timeout=5).json()
    st.caption(f"Modèle **{info['model_version']}** ({info['variant']}) · RMSE test de référence "
               f"{info['reference_metrics']['test_rmse']:.3f} · films froids {info['reference_metrics']['cold_rmse']:.3f}")
except Exception as e:  # noqa: BLE001
    st.error(f"API injoignable ({API}) : {e}")
    st.stop()

left, right = st.columns([1, 1])
with left:
    st.subheader("Utilisateur")
    uid = st.number_input("Identifiant MovieLens (0 = nouvel utilisateur)", min_value=0, value=1, step=1)
    st.subheader("Film")
    mode = st.radio("Source", ["Film du catalogue", "Nouveau film (démarrage à froid)"], horizontal=True)
    fields: dict = {"user_id": int(uid) or None}
    poster = None
    if mode == "Film du catalogue":
        q = st.text_input("Rechercher un titre", "Toy Story")
        hits = requests.get(f"{API}/movies", params={"q": q, "limit": 20}, timeout=10).json()
        if hits:
            choice = st.selectbox("Film", hits, format_func=lambda h: f"{h['title']} ({h['year']})")
            fields["movie_id"] = choice["movie_id"]
        with st.expander("Remplacer une modalité (facultatif)"):
            poster = st.file_uploader("Autre affiche", type=["jpg", "jpeg", "png", "webp"])
    else:
        poster = st.file_uploader("Affiche (facultatif)", type=["jpg", "jpeg", "png", "webp"])
        ov = st.text_area("Synopsis (facultatif)", "")
        g = st.multiselect("Genres (facultatif)", GENRES)
        y = st.number_input("Année (0 = inconnue)", min_value=0, max_value=2030, value=0)
        rt = st.number_input("Durée en minutes (0 = inconnue)", min_value=0, max_value=600, value=0)
        lang = st.text_input("Langue (code ISO, facultatif)", "")
        fields.update({k: v for k, v in {"overview": ov or None, "genres": g or None, "year": y or None,
                                         "runtime_min": rt or None, "language": lang or None}.items() if v})
    go = st.button("Prédire", type="primary")
    explain = st.checkbox("Expliquer (Shapley par modalité + mots influents)")

with right:
    if go:
        files = {"poster": (poster.name, poster.getvalue(), poster.type)} if poster else None
        r = requests.post(f"{API}/predict", data={"data": json.dumps(fields)}, files=files, timeout=60)
        if r.status_code != 200:
            st.error(f"Erreur {r.status_code} : {r.json().get('error')}")
        else:
            out = r.json()
            c1, c2, c3 = st.columns(3)
            c1.metric("Note prédite", f"{out['prediction']:.2f} / 5")
            c2.metric("Confiance", f"{out['confidence']:.0%}")
            c3.metric("Latence", f"{out['latency_ms']:.0f} ms")
            st.write("**Modalités utilisées** : " + ", ".join(MOD_FR[m] for m in out["modalities_used"]))
            if out["missing_modalities"]:
                st.warning("Modalités absentes : " + ", ".join(MOD_FR[m] for m in out["missing_modalities"]))
            st.bar_chart({MOD_FR[m]: v for m, v in out["contributions"].items()}, horizontal=True)
            st.caption(f"Poids de la fusion par modalité · utilisateur {'connu' if out['known_user'] else 'nouveau'} · "
                       f"historique de {out['history_length']} note(s) · {out['model_version']}")
            if explain:
                e = requests.post(f"{API}/explain", data={"data": json.dumps(fields)}, files=files, timeout=120).json()
                st.subheader("Explication")
                st.write(f"Sans aucune modalité, le modèle prédirait **{e['baseline_no_modality']:.2f}** ; contributions "
                         "(valeurs de Shapley, en étoiles) :")
                st.bar_chart({MOD_FR[m]: v for m, v in e["shapley"].items()}, horizontal=True)
                if e["top_words"]:
                    st.write("Mots du synopsis les plus influents : " +
                             ", ".join(f"« {w} » ({d:+.2f})" for w, d in e["top_words"]))
