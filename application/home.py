from pathlib import Path
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from PIL import Image
from pandas.tseries.holiday import USFederalHolidayCalendar

# ------------------------------------------------------------------ réglages
projet = Path(__file__).resolve().parent.parent
models_dir = projet / "models"
data_dir = projet / "data"

classes = ["actinic keratosis", "basal cell carcinoma", "dermatofibroma", "melanoma"]
noms_fr = {"actinic keratosis": "Kératose actinique", "basal cell carcinoma": "Carcinome basocellulaire",
           "dermatofibroma": "Dermatofibrome", "melanoma": "Mélanome"}
horizon = 20

st.set_page_config(page_title="Deep Learning · Classification et prévision", layout="wide")


# ------------------------------------------------------------------ outils
def lire_json(nom):
    return json.load(open(models_dir / nom, encoding="utf-8"))


def pct(x, decimales=1):
    return f"{x * 100:.{decimales}f} %".replace(".", ",")


def dollars(x):
    return f"{x:,.2f} $".replace(",", " ").replace(".", ",")


def couleurs():
    # Une couleur d'accent et des gris, ajustés au thème clair ou sombre
    theme = getattr(getattr(st.context, "theme", None), "type", None)
    if theme == "dark":
        return {"accent": "#338ced", "texte": "#efefef", "neutre": "#c8c8c8", "discret": "#8a8a8a", "barre": "#4a4a4a"}
    return {"accent": "#257de0", "texte": "#191919", "neutre": "#4a4a4a", "discret": "#8a8a8a", "barre": "#d0d0d0"}


# ================================================================== CLASSIFICATION
@st.cache_resource
def charger_classifieur():
    backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    backbone.eval()
    tete = nn.Linear(576, len(classes))
    tete.load_state_dict(torch.load(models_dir / "mobilenet_tete.pt"))
    tete.eval()
    return backbone, tete


def preparer_image(image):
    # Même préparation qu'à l'entraînement : RGB, 96 x 96, normalisation ImageNet, puis 224 x 224
    image = image.convert("RGB").resize((96, 96))
    x = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = (x - mean) / std
    return F.interpolate(x, size=224, mode="bilinear", align_corners=False)


@torch.no_grad()
def classer(image):
    backbone, tete = charger_classifieur()
    caracteristiques = backbone.avgpool(backbone.features(preparer_image(image))).flatten(1)
    return torch.softmax(tete(caracteristiques), dim=1).numpy().ravel()


def graphique_probabilites(probas, k):
    c = couleurs()
    df = pd.DataFrame({"Classe": [noms_fr[x] for x in classes], "Probabilité": probas,
                       "Texte": [pct(x, 0) for x in probas], "Retenue": np.arange(4) == k})
    base = alt.Chart(df).encode(
        y=alt.Y("Classe:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X("Probabilité:Q", scale=alt.Scale(domain=[0, 1]), title=None, axis=alt.Axis(format="%", tickCount=5)),
    )
    barres = base.mark_bar(cornerRadiusEnd=4, height=22).encode(
        color=alt.condition(alt.datum.Retenue, alt.value(c["accent"]), alt.value(c["barre"])),
        tooltip=[alt.Tooltip("Classe:N"), alt.Tooltip("Probabilité:Q", format=".1%")],
    )
    valeurs = base.mark_text(align="left", dx=6, color=c["texte"]).encode(text="Texte:N")
    return (barres + valeurs).properties(height=190)


def page_classification():
    st.title("Classification d'images")
    st.caption("Lésions de la peau, 4 classes · MobileNetV3-Small pré-entraîné sur ImageNet, figé, et une couche de classification entraînée")

    col_entree, col_resultat = st.columns([2, 3], gap="large")

    with col_entree:
        source = st.radio("Source", ["Importer une image", "Jeu de test"], horizontal=True, label_visibility="collapsed")
        image, vraie_classe = None, None
        if source == "Importer une image":
            fichier = st.file_uploader("Image de lésion (JPG ou PNG)", type=["jpg", "jpeg", "png"])
            if fichier is not None:
                image = Image.open(fichier)
        else:
            vraie_classe = st.selectbox("Classe", classes, format_func=lambda x: noms_fr[x])
            fichiers = sorted((data_dir / "Test" / vraie_classe).glob("*.jpg"))
            if fichiers:
                choix = st.selectbox("Image", fichiers, format_func=lambda f: f.stem)
                image = Image.open(choix)
            else:
                st.caption("Aucune image disponible pour cette classe.")
        if image is not None:
            apercu = image.convert("RGB")
            apercu.thumbnail((640, 640))
            st.image(apercu, width="stretch")

    with col_resultat:
        if image is None:
            st.caption("Importer une image ou en choisir une dans le jeu de test.")
        else:
            probas = classer(image)
            k = int(np.argmax(probas))
            st.metric("Classe prédite", noms_fr[classes[k]], f"probabilité {pct(probas[k], 0)}", delta_color="off", delta_arrow="off")
            if vraie_classe is not None:
                verdict = "correcte" if classes[k] == vraie_classe else "incorrecte"
                st.caption(f"Classe réelle : {noms_fr[vraie_classe]} · prédiction {verdict}")
            st.altair_chart(graphique_probabilites(probas, k), theme="streamlit", width="stretch")

    st.divider()
    cv = lire_json("mobilenet_cv_results.json")
    test = lire_json("mobilenet_results.json")
    r = cv["resume"]["Accuracy équilibrée"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy équilibrée, validation croisée", pct(r["Moyenne"]), f"IC 95 % : {pct(r['IC bas'])} – {pct(r['IC haut'])}",
              delta_color="off", delta_arrow="off")
    m2.metric("Accuracy équilibrée, test", pct(test["test_balanced_accuracy"]), "64 images", delta_color="off", delta_arrow="off")
    m3.metric("F1 macro, validation croisée", pct(cv["resume"]["F1 macro"]["Moyenne"]), "5 plis · 1 023 images", delta_color="off", delta_arrow="off")
    st.caption("Outil réalisé dans un cadre académique. Il ne remplace pas l'avis d'un dermatologue.")


# ================================================================== PRÉVISION
class LSTMModel(nn.Module):
    def __init__(self, taille_cachee, n_couches):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=taille_cachee, num_layers=n_couches,
                            batch_first=True, dropout=0.2)
        self.dense = nn.Linear(taille_cachee, 1)

    def forward(self, x):
        sorties, _ = self.lstm(x)
        return self.dense(sorties[:, -1, :])


@st.cache_resource
def charger_lstm():
    params = lire_json("lstm_nflx_results.json")
    model = LSTMModel(params["taille_cachee"], params["n_couches"])
    model.load_state_dict(torch.load(models_dir / "lstm_nflx.pt"))
    model.eval()
    return model, params


@st.cache_data(ttl=3600)
def charger_cours(derniers_cours):
    if derniers_cours:
        import yfinance as yf
        brut = yf.Ticker("NFLX").history(start="2016-01-01", auto_adjust=True)
        if brut.empty:
            raise RuntimeError("aucune donnée reçue de Yahoo Finance")
        cours = brut[["Close"]].rename(columns={"Close": "cloture"})
        cours.index = cours.index.tz_localize(None).normalize()
    else:
        cours = pd.read_csv(data_dir / "processed" / "nflx_cloture.csv", index_col="date", parse_dates=True)[["cloture"]]
    cours["rendement"] = cours["cloture"].pct_change()
    return cours.dropna()


@torch.no_grad()
def prevoir(model, params, rendements, prix_depart):
    # Prévision récursive : chaque rendement prédit est ajouté à la fenêtre
    moyenne, ecart_type, fenetre = params["moyenne_train"], params["ecart_type_train"], params["fenetre"]
    fenetre_z = list((rendements[-fenetre:] - moyenne) / ecart_type)
    prix, p = [], prix_depart
    for _ in range(horizon):
        x = torch.tensor(fenetre_z[-fenetre:], dtype=torch.float32).view(1, fenetre, 1)
        z = model(x).item()
        p = p * (1 + z * ecart_type + moyenne)
        prix.append(p)
        fenetre_z.append(z)
    return np.array(prix)


def graphique_prevision(cours, prevision):
    c = couleurs()
    reel = cours.iloc[-120:].reset_index()
    reel.columns = ["Date", "Prix", "rendement"]
    reel["Série"] = "Cours réel"
    prevu = prevision.reset_index().rename(columns={"index": "Date"})
    prevu["Série"] = "Prévision LSTM"
    dernier = cours["cloture"].iloc[-1]
    naif = pd.DataFrame({"Date": [cours.index[-1], prevu["Date"].iloc[-1]], "Prix": [dernier, dernier], "Série": "Modèle naïf"})
    lignes_df = pd.concat([reel[["Date", "Prix", "Série"]],
                           pd.concat([naif.iloc[[0]].assign(Série="Prévision LSTM"), prevu[["Date", "Prix", "Série"]]]),
                           naif])

    series = ["Cours réel", "Prévision LSTM", "Modèle naïf"]
    x = alt.X("Date:T", title=None, axis=alt.Axis(format="%d/%m/%y", tickCount=8))
    bande = alt.Chart(prevu).mark_area(opacity=0.15, color=c["accent"]).encode(
        x=x, y=alt.Y("Bas:Q"), y2="Haut:Q",
        tooltip=[alt.Tooltip("Date:T", format="%d/%m/%Y"), alt.Tooltip("Bas:Q", format=".2f", title="Borne basse ($)"),
                 alt.Tooltip("Haut:Q", format=".2f", title="Borne haute ($)")])
    lignes = alt.Chart(lignes_df).mark_line(strokeWidth=2).encode(
        x=x,
        y=alt.Y("Prix:Q", title="Prix ($)", scale=alt.Scale(zero=False)),
        color=alt.Color("Série:N", scale=alt.Scale(domain=series, range=[c["neutre"], c["accent"], c["discret"]]),
                        legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("Série:N", scale=alt.Scale(domain=series, range=[[1, 0], [1, 0], [4, 4]]), legend=None),
        tooltip=[alt.Tooltip("Date:T", format="%d/%m/%Y"), alt.Tooltip("Prix:Q", format=".2f", title="Prix ($)"), "Série:N"])
    points = alt.Chart(prevu).mark_circle(size=40, color=c["accent"]).encode(
        x=x, y="Prix:Q",
        tooltip=[alt.Tooltip("Date:T", format="%d/%m/%Y"), alt.Tooltip("Prix:Q", format=".2f", title="Prévision ($)"),
                 alt.Tooltip("Bas:Q", format=".2f", title="Borne basse ($)"),
                 alt.Tooltip("Haut:Q", format=".2f", title="Borne haute ($)")])
    return (bande + lignes + points).properties(height=380)


def page_prevision():
    st.title("Prévision boursière")
    st.caption("Netflix (NFLX) · 20 jours de bourse · LSTM entraîné sur les rendements quotidiens, intervalle de confiance à 95 %")

    source = st.radio("Données", ["Données du projet", "Derniers cours (Yahoo Finance)"], horizontal=True,
                      label_visibility="collapsed")
    try:
        cours = charger_cours(source.startswith("Derniers"))
    except Exception as erreur:
        st.error(f"Téléchargement impossible : {erreur}")
        return

    model, params = charger_lstm()
    resultats = lire_json("prevision_nflx_results.json")
    sigma = resultats["sigma_validation"]

    prix_prevus = prevoir(model, params, cours["rendement"].to_numpy(), cours["cloture"].iloc[-1])
    marge = 1.96 * sigma * np.sqrt(np.arange(1, horizon + 1))
    jour_bourse = pd.offsets.CustomBusinessDay(calendar=USFederalHolidayCalendar())
    dates = pd.date_range(cours.index[-1] + jour_bourse, periods=horizon, freq=jour_bourse)
    prevision = pd.DataFrame({"Prix": prix_prevus, "Bas": prix_prevus * (1 - marge), "Haut": prix_prevus * (1 + marge)},
                             index=dates)

    dernier = cours["cloture"].iloc[-1]
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Dernière clôture · {cours.index[-1]:%d/%m/%Y}", dollars(dernier))
    m2.metric(f"Prévision au {dates[-1]:%d/%m/%Y}", dollars(prix_prevus[-1]),
              f"{(prix_prevus[-1] / dernier - 1) * 100:+.1f} %".replace(".", ","), delta_color="off")
    m3.metric("Intervalle à 95 % au jour 20", f"{dollars(prevision['Bas'].iloc[-1])} – {dollars(prevision['Haut'].iloc[-1])}")

    st.altair_chart(graphique_prevision(cours, prevision), theme="streamlit", width="stretch")

    with st.expander("Détail des 20 jours"):
        tableau = pd.DataFrame({"Date": dates.strftime("%d/%m/%Y"), "Prix prévu": prevision["Prix"].map(dollars),
                                "Borne basse": prevision["Bas"].map(dollars), "Borne haute": prevision["Haut"].map(dollars)})
        st.dataframe(tableau, hide_index=True, width="stretch")

    with st.expander("Fiabilité du modèle"):
        lstm = lire_json("lstm_nflx_results.json")
        verif = resultats["verification_test"]
        m = lstm["test_mesures"]
        fiabilite = pd.DataFrame({
            "Mesure (période de test)": ["Erreur moyenne à 1 jour", "Erreur moyenne à 20 jours", "Sens de variation correct",
                                         "Prix réels dans l'intervalle à 95 %"],
            "LSTM": [dollars(m["LSTM"]["MAE ($)"]), dollars(verif["erreur_moyenne_j20_lstm"]), pct(lstm["test_sens_correct"]),
                     pct(verif["taux_couverture"])],
            "Modèle naïf": [dollars(m["Modèle naïf"]["MAE ($)"]), dollars(verif["erreur_moyenne_j20_naif"]), "–", "–"],
        })
        st.dataframe(fiabilite, hide_index=True, width="stretch")
        st.caption("Le modèle naïf prévoit que le prix reste égal au dernier cours connu. Le LSTM ne fait pas mieux que lui "
                   "sur la direction du cours ; l'intervalle de confiance, en revanche, s'est révélé fiable.")

    st.caption("Yves Zogo")


# ================================================================== ACCUEIL
def page_accueil():
    st.title("Deep Learning : classification d'images et prévision boursière de Netflix - ZOGO Yves")
    st.caption("Projet réalisé avec PyTorch · Deux modules indépendants, accessibles depuis le menu")

    col1, col2 = st.columns(2, gap="large")
    with col1, st.container(border=True):
        st.subheader("Classification d'images : Module 1")
        st.write("Identifie une lésion de la peau parmi quatre classes : kératose actinique, carcinome basocellulaire, "
                 "dermatofibrome et mélanome. Données : Kaggle, *Skin Cancer Detection*.")
        cv = lire_json("mobilenet_cv_results.json")["resume"]["Accuracy équilibrée"]["Moyenne"]
        st.metric("Accuracy équilibrée", pct(cv), "validation croisée · hasard : 25 %", delta_color="off", delta_arrow="off")
        st.page_link(pages["classification"], label="Ouvrir le module", icon=":material/arrow_forward:")
    with col2, st.container(border=True):
        st.subheader("Prévision boursière : Module 2")
        st.write("Prévoit le cours de l'action Netflix (NFLX) sur les 20 prochains jours de bourse, "
                 "avec un intervalle de confiance à 95 %.")
        couverture = lire_json("prevision_nflx_results.json")["verification_test"]["taux_couverture"]
        st.metric("Fiabilité de l'intervalle à 95 %", pct(couverture, 0), "période de test", delta_color="off", delta_arrow="off")
        st.page_link(pages["prevision"], label="Ouvrir le module", icon=":material/arrow_forward:")

    st.subheader("Modèles de classification comparés")
    lignes = []
    for nom, f_test, f_cv in [("CNN de base", "cnn_baseline_results.json", "cnn_baseline_cv_results.json"),
                              ("CNN régularisé", "cnn_regularise_results.json", "cnn_regularise_cv_results.json"),
                              ("MobileNetV3, retenu", "mobilenet_results.json", "mobilenet_cv_results.json")]:
        t, c = lire_json(f_test), lire_json(f_cv)
        lignes.append({"Modèle": nom,
                       "Paramètres entraînés": f"{t['n_params']:,}".replace(",", " "),
                       "Accuracy équilibrée (validation croisée)": pct(c["resume"]["Accuracy équilibrée"]["Moyenne"]),
                       "F1 macro (validation croisée)": pct(c["resume"]["F1 macro"]["Moyenne"]),
                       "Accuracy équilibrée (test)": pct(t["test_balanced_accuracy"])})
    st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
    st.caption("Validation croisée : 5 plis sur 1 023 images. Test : 64 images, 16 par classe.")


# ================================================================== NAVIGATION
pages = {
    "accueil": st.Page(page_accueil, title="Accueil", icon=":material/home:", default=True),
    "classification": st.Page(page_classification, title="Classification d'images", icon=":material/image_search:",
                              url_path="classification"),
    "prevision": st.Page(page_prevision, title="Prévision boursière", icon=":material/show_chart:", url_path="prevision"),
}
st.navigation(list(pages.values())).run()
