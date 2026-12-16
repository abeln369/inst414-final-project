"""INST414 Final Project: Predicting a Hit Before Licensing (extension of Module 5).

Extends the Module 5 random forest with:
  1. Module 3 methods: k-means clustering of actors by the genre mix of their careers,
     turned into "cast type" features for each film (re-run here on training films only).
  2. A time-based test: train on films from 2000-2017, test on 2018-2022.
  3. Stress tests: a 6.5 rating cutoff, small films (<1,000 votes), and a 1,000-vote label cutoff.

Run:  python final_project.py
The script downloads the course IMDB data if it is not in data/.
Outputs go to outputs/ and figures/.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (f1_score, precision_score, recall_score, roc_auc_score,
                             silhouette_score)
from sklearn.model_selection import train_test_split

DATA_URL = ("https://raw.githubusercontent.com/cbuntain/umd.inst414/main/data/"
            "imdb_movies_2000to2022.prolific.json")
DATA_PATH = Path("data/imdb_movies_2000to2022.prolific.json")
CLUSTER_PATH = Path("data/movie_to_cluster.csv")  # provided Module 5 film clusters (course ELMS file)
FIG, OUT = Path("figures"), Path("outputs")
FIG.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
SEED = 414
MIN_VOTES = 100
K_ACTORS = 6           # same k as my Module 3 post
MIN_ACTOR_FILMS = 5    # same rule as Module 3: need 5+ films to judge an actor's type
SPLIT_YEAR = 2017      # train <= 2017, test 2018-2022

# ------------------------------------------------------------------ 1. Load and clean (same as Module 5)
if not DATA_PATH.exists():
    DATA_PATH.parent.mkdir(exist_ok=True)
    DATA_PATH.write_bytes(requests.get(DATA_URL, timeout=60).content)
raw = pd.DataFrame([json.loads(line) for line in DATA_PATH.open()])
df = raw.copy()
df["avg_rating"] = df["rating"].apply(lambda r: r.get("avg") if isinstance(r, dict) else np.nan)
df["votes"] = df["rating"].apply(lambda r: r.get("votes") if isinstance(r, dict) else np.nan)
df["runtime"] = pd.to_numeric(df["runtime"], errors="coerce")
df["year"] = pd.to_numeric(df["year"], errors="coerce")
df["genres"] = df["genres"].apply(lambda gs: [g for g in gs if g])
clusters = pd.read_csv(CLUSTER_PATH).rename(columns={"movie_id": "imdb_id"})
df = df.merge(clusters, on="imdb_id", how="left")
steps = {"loaded": len(df)}
df = df[df["avg_rating"].notna()]; steps["has_rating"] = len(df)
df = df[df["votes"] >= MIN_VOTES]; steps["votes_ge_100"] = len(df)
df = df.drop_duplicates("imdb_id").reset_index(drop=True); steps["deduplicated"] = len(df)
steps["runtime_missing"] = int(df["runtime"].isna().sum())
steps["no_cluster_match"] = int(df["cluster"].isna().sum())
pd.Series(steps).to_csv(OUT / "cleaning_steps.csv", header=["count"])
print("Cleaning:", steps)
# sanity checks on cleaning (these counts match the Module 5 post)
assert steps["loaded"] == 20620 and steps["has_rating"] == 18841 and steps["votes_ge_100"] == 15201
assert steps["no_cluster_match"] == 0, "every film should match a provided Module 5 cluster"
ALL_GENRES = sorted({g for gs in df["genres"] for g in gs})


# ------------------------------------------------------------------ 2. Module 3: actor clusters
def actor_clusters(train):
    """Re-run my Module 3 clustering, using ONLY training films.
    Each actor = share of their genre tags in each genre (rows sum to 1)."""
    counts, nfilms = {}, {}
    for f in train.itertuples():
        for aid, _ in f.actors:
            nfilms[aid] = nfilms.get(aid, 0) + 1
            c = counts.setdefault(aid, {})
            for g in f.genres:
                c[g] = c.get(g, 0) + 1
    tab = pd.DataFrame.from_dict(counts, orient="index").reindex(columns=ALL_GENRES).fillna(0)
    tab = tab[(pd.Series(nfilms).reindex(tab.index) >= MIN_ACTOR_FILMS) & (tab.sum(axis=1) > 0)]
    shares = tab.div(tab.sum(axis=1), axis=0)
    km = KMeans(n_clusters=K_ACTORS, n_init=10, random_state=SEED).fit(shares)
    cent = pd.DataFrame(km.cluster_centers_, columns=ALL_GENRES)
    # name each cluster by its top two genres so names don't depend on k-means numbering
    names = {c: cluster_name(cent.loc[c]) for c in range(K_ACTORS)}
    assert np.allclose(shares.sum(axis=1), 1) and not shares.isna().any().any()
    for c in range(K_ACTORS):   # named clusters must lead with their genre
        if names[c] == "Horror specialists": assert cent.loc[c].idxmax() == "Horror"
        if names[c] == "Comedy": assert cent.loc[c].idxmax() == "Comedy"
    return pd.Series(km.labels_, index=shares.index), shares, cent, names, km


def cluster_name(c):
    """Readable name from a centroid's genre mix (same names as my Module 3 post where they match)."""
    top = c.idxmax()
    if top == "Horror": return "Horror specialists"
    if top == "Action": return "Action & crime"
    if top == "Comedy": return "Comedy"
    if c["Drama"] >= .35: return "Dramatic actors"
    if c["Comedy"] >= .20: return "Comedy-drama & romance"
    return "Drama-thriller generalists"


def kmeans_selection(shares):
    rows = []
    for k in range(2, 13):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(shares)
        rows.append(dict(k=k, inertia=km.inertia_,
                         silhouette=silhouette_score(shares, km.labels_, sample_size=3000, random_state=SEED)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 3. Features
def build(train, test, use_m3=True):
    genres = sorted({g for gs in train["genres"] for g in gs})
    film_clusters = sorted(train["cluster"].dropna().astype(int).unique())
    links = pd.DataFrame([(f.imdb_id, a[0], f.avg_rating) for f in train.itertuples() for a in f.actors],
                         columns=["imdb_id", "actor_id", "avg_rating"])
    stats = links.groupby("actor_id")["avg_rating"].agg(["sum", "count"])
    gmean, med_rt = train["avg_rating"].mean(), train["runtime"].median()
    if use_m3:
        a_lab, a_shares, *_ = actor_clusters(train)

    def feats(films, is_train):
        X = pd.DataFrame(index=films.index)
        for g in genres:
            X[f"genre_{g}"] = films["genres"].apply(lambda gs, g=g: int(g in gs))
        X["n_genres"] = films["genres"].apply(len)
        for c in film_clusters:
            X[f"cluster_{c}"] = (films["cluster"] == c).astype(int)
        X["runtime_missing"] = films["runtime"].isna().astype(int)
        X["runtime"] = films["runtime"].fillna(med_rt)
        X["year"] = films["year"]
        X["log_votes"] = np.log10(films["votes"])
        X["n_actors_listed"] = films["actors"].apply(len)
        # cast track record: leave-one-out for training films, so no film sees its own rating
        l = pd.DataFrame([(f.Index, f.avg_rating, a[0]) for f in films.itertuples() for a in f.actors],
                         columns=["row", "own", "actor_id"]).join(stats, on="actor_id")
        l[["sum", "count"]] = l[["sum", "count"]].fillna(0)
        if is_train:
            l["sum"] -= l["own"]; l["count"] -= 1
        l["m"] = np.where(l["count"] > 0, l["sum"] / l["count"].clip(lower=1), np.nan)
        agg = l.groupby("row").agg(mean=("m", "mean"), best=("m", "max"),
                                   known=("m", lambda s: s.notna().sum()), total=("count", "sum"))
        agg = agg.reindex(films.index)
        X["cast_has_history"] = agg["known"].fillna(0).gt(0).astype(int)
        X["cast_mean_rating"] = agg["mean"].fillna(gmean)
        X["cast_best_rating"] = agg["best"].fillna(gmean)
        X["cast_total_films"] = agg["total"].fillna(0)
        if use_m3:
            # Module 3 "cast type" features: which actor clusters the cast comes from,
            # and how well the film's genres fit the cast's usual genre mix.
            sh = np.zeros((len(films), K_ACTORS)); fit = np.full(len(films), np.nan); ncl = np.zeros(len(films))
            for i, f in enumerate(films.itertuples()):
                ids = [a[0] for a in f.actors if a[0] in a_lab.index]
                ncl[i] = len(ids)
                if ids:
                    for c in a_lab.loc[ids]:
                        sh[i, c] += 1 / len(ids)
                    prof = a_shares.loc[ids].mean().values
                    gv = np.array([1.0 if g in f.genres else 0.0 for g in ALL_GENRES])
                    if gv.sum() > 0:
                        fit[i] = prof @ gv / (np.linalg.norm(prof) * np.linalg.norm(gv))
            for c in range(K_ACTORS):
                X[f"castclust_{c}"] = sh[:, c]
            X["cast_clustered_n"] = ncl
            X["cast_genre_fit"] = np.nan_to_num(fit, nan=0.0)
            X["cast_genre_fit_missing"] = np.isnan(fit).astype(int)
        return X

    return feats(train, True), feats(test, False)


def rf():
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced",
                                  n_jobs=-1, random_state=SEED)


def evaluate(name, train, test, use_m3, threshold=7.0, keep_model=False):
    ytr = (train["avg_rating"] >= threshold).astype(int).values
    yte = (test["avg_rating"] >= threshold).astype(int).values
    Xtr, Xte = build(train, test, use_m3)
    m = rf().fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]; pred = (p >= 0.5).astype(int)
    order = np.argsort(-p); n10, n20 = int(round(len(p) * .1)), int(round(len(p) * .2))
    row = dict(experiment=name, cutoff=threshold, train_films=len(train), test_films=len(test),
               base_rate=yte.mean(), precision=precision_score(yte, pred), recall=recall_score(yte, pred),
               f1=f1_score(yte, pred), roc_auc=roc_auc_score(yte, p),
               top10_hit_rate=yte[order[:n10]].mean(), top20_capture=yte[order[:n20]].sum() / yte.sum())
    res = test[["imdb_id", "title", "year", "genres", "avg_rating", "votes"]].copy()
    res["score"], res["actual"] = p, yte
    return row, res, (m, Xtr, Xte) if keep_model else None


def deciles(res):
    r = res.copy()
    r["decile"] = pd.qcut(r["score"].rank(method="first", ascending=False), 10, labels=range(1, 11))
    return r.groupby("decile", observed=True)["actual"].mean()


# ------------------------------------------------------------------ 4. Experiments
rows = []
# (a) Random 80/20 split, exactly as in Module 5, with and without the new Module 3 features
tr_r, te_r = train_test_split(df, test_size=0.2, stratify=(df.avg_rating >= 7).astype(int), random_state=SEED)
tr_r, te_r = tr_r.reset_index(drop=True), te_r.reset_index(drop=True)
r, res_r5, _ = evaluate("Random split: Module 5 model", tr_r, te_r, False); rows.append(r)
r, res_r3, _ = evaluate("Random split: + Module 3 cast clusters", tr_r, te_r, True); rows.append(r)

# (b) Time-based split: learn from the past, predict newer films
tr_t = df[df.year <= SPLIT_YEAR].reset_index(drop=True)
te_t = df[df.year > SPLIT_YEAR].reset_index(drop=True)
r, res_t5, _ = evaluate("Time split: Module 5 model", tr_t, te_t, False); rows.append(r)
r, res_t3, mdl = evaluate("Time split: + Module 3 cast clusters", tr_t, te_t, True, keep_model=True); rows.append(r)

# (c) Stress tests on the time split, final model
r, res_65, _ = evaluate("Time split, 6.5 cutoff: + Module 3", tr_t, te_t, True, threshold=6.5); rows.append(r)
big_tr, big_te = tr_t[tr_t.votes >= 1000].reset_index(drop=True), te_t[te_t.votes >= 1000].reset_index(drop=True)
r, _, _ = evaluate("Time split, 1,000+ vote films only: + Module 3", big_tr, big_te, True); rows.append(r)

results = pd.DataFrame(rows)
results.to_csv(OUT / "experiment_results.csv", index=False)
pd.set_option("display.width", 200)
print("\n", results.round(3).to_string(index=False))

# small films inside the time-split test set
small = []
for name, res in [("Module 5 model", res_t5), ("+ Module 3 cast clusters", res_t3)]:
    n10 = int(round(len(res) * .1)); top = res.nlargest(n10, "score")
    for label, mask in [("<1,000 votes", res.votes < 1000), ("1,000+ votes", res.votes >= 1000)]:
        sub = res[mask]; hits = sub[sub.actual == 1]
        small.append(dict(model=name, films=label, n_films=len(sub), n_well_rated=len(hits),
                          base_rate=sub.actual.mean(), roc_auc=roc_auc_score(sub.actual, sub.score),
                          share_of_hits_in_top10=hits.imdb_id.isin(top.imdb_id).mean()))
small = pd.DataFrame(small); small.to_csv(OUT / "small_film_check.csv", index=False)
print("\nSmall-film check (time split):\n", small.round(3).to_string(index=False))

# shortlist overlap between 7.0 and 6.5 cutoffs
n20 = int(round(len(res_t3) * .2))
s70 = set(res_t3.nlargest(n20, "score").imdb_id); s65 = set(res_65.nlargest(n20, "score").imdb_id)
overlap = len(s70 & s65) / n20
print(f"\nTop-20% shortlist overlap, 7.0 vs 6.5 cutoff: {overlap:.1%}")
pd.Series({"top20_overlap_7_vs_65": overlap}).to_csv(OUT / "cutoff_overlap.csv", header=["value"])

# error films from the Module 5 post: did the scores move with the Module 3 features?
err_titles = ["The Amazing Spider-Man", "Wall Street: Money Never Sleeps", "Dreams Rewired",
              "Black Dynamite", "Tenets of the Maladjusted"]
e5 = res_r5.set_index("title").loc[err_titles, ["year", "avg_rating", "votes", "score"]]
e3 = res_r3.set_index("title").loc[err_titles, ["score"]]
err = e5.rename(columns={"score": "score_module5"}).join(e3.rename(columns={"score": "score_with_module3"}))
err.to_csv(OUT / "error_films_revisit.csv")
print("\nError films (random split):\n", err.round(3).to_string())

# feature importance, final model
m, Xtr, Xte = mdl
imp = pd.Series(m.feature_importances_, index=Xtr.columns).sort_values(ascending=False)
imp.to_csv(OUT / "feature_importance_final.csv", header=["importance"])
print("\nTop features (final model):\n", imp.head(15).round(3).to_string())
print("Module 3 features' total importance:", round(imp[[c for c in imp.index if c.startswith(("castclust_", "cast_clustered", "cast_genre_fit"))]].sum(), 3))

# actor clusters on training films: profile, k check, and well-rated share by cast type
a_lab, a_shares, cent, names, _ = actor_clusters(tr_t)
ksel = kmeans_selection(a_shares); ksel.to_csv(OUT / "actor_k_selection.csv", index=False)
print("\nActor k-selection (training films):\n", ksel.round(3).to_string(index=False))
sizes = a_lab.value_counts().sort_index()
prof = pd.DataFrame({"cluster": range(K_ACTORS), "name": [names[c] for c in range(K_ACTORS)],
                     "actors": [int(sizes.get(c, 0)) for c in range(K_ACTORS)]})
cent.round(3).assign(name=[names[c] for c in range(K_ACTORS)]).to_csv(OUT / "actor_cluster_centroids.csv")
dom = Xtr[[f"castclust_{c}" for c in range(K_ACTORS)]]
has = Xtr["cast_clustered_n"] > 0
dom_c = dom[has].values.argmax(axis=1)
y_tr = (tr_t["avg_rating"] >= 7).astype(int).values[has.values]
by = pd.DataFrame({"c": dom_c, "y": y_tr}).groupby("c")["y"].agg(["mean", "size"])
prof["films_led"] = prof.cluster.map(by["size"]).fillna(0).astype(int)
prof["well_rated_share"] = prof.cluster.map(by["mean"])
prof.to_csv(OUT / "actor_cluster_profile.csv", index=False)
print("\nActor clusters (training films):\n", prof.round(3).to_string(index=False))
fit_q = pd.qcut(Xtr.loc[has, "cast_genre_fit"], 4, labels=["lowest fit", "low", "high", "highest fit"])
fit_tab = pd.DataFrame({"q": fit_q.values, "y": y_tr}).groupby("q", observed=True)["y"].mean()
fit_tab.to_csv(OUT / "genre_fit_quartiles.csv", header=["well_rated_share"])
print("\nWell-rated share by cast-genre fit quartile:\n", fit_tab.round(3).to_string())

# ------------------------------------------------------------------ 5. Figures
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
GREY, BLUE, ORANGE = "#9aa0a6", "#1a73e8", "#e8710a"

# Fig 3: hit rate by decile on newer films, Module 5 vs final
d5, d3 = deciles(res_t5), deciles(res_t3)
fig, ax = plt.subplots(figsize=(9, 4.4)); x = np.arange(1, 11); w = 0.4
ax.bar(x - w / 2, d5.values * 100, w, color=GREY, label="Module 5 model")
ax.bar(x + w / 2, d3.values * 100, w, color=BLUE, label="+ Module 3 cast clusters")
br = te_t.avg_rating.ge(7).mean() * 100
ax.axhline(br, color="black", ls="--", lw=1); ax.text(10.5, br + 1.5, f"base rate {br:.0f}%", ha="right")
for xi, v in zip(x, d3.values):
    if xi <= 3: ax.text(xi + w / 2, v * 100 + 1, f"{v:.0%}", ha="center", fontsize=10)
for xi, v in zip(x, d5.values):
    if xi <= 3: ax.text(xi - w / 2, v * 100 + 1, f"{v:.0%}", ha="center", fontsize=10, color="#555")
ax.set_xticks(x); ax.set_xlabel("Model score decile on 2018–2022 films (1 = films the model likes most)")
ax.set_ylabel("Share actually rated 7.0+ (%)"); ax.legend(frameon=False)
ax.set_title("Trained on 2000–2017 films, tested on newer releases", loc="left")
fig.tight_layout(); fig.savefig(FIG / "fig3_hit_rate_by_decile_time_split.png", dpi=200); plt.close(fig)

# Fig 1: actor cluster profiles (Module 3 re-run on training films)
keep = cent.max(axis=0).sort_values(ascending=False).head(10).index
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.imshow(cent[keep], cmap="Blues", aspect="auto")
ax.set_xticks(range(len(keep)), keep, rotation=40, ha="right")
ax.set_yticks(range(K_ACTORS), [f"{names[c]} ({sizes.get(c, 0):,} actors)" for c in range(K_ACTORS)])
for i in range(K_ACTORS):
    for j, g in enumerate(keep):
        v = cent.loc[i, g]; ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                                    color="white" if v > .3 else "black")
ax.set_title("Six actor types from Module 3, rebuilt from 2000–2017 films", loc="left")
fig.tight_layout(); fig.savefig(FIG / "fig1_actor_clusters.png", dpi=200); plt.close(fig)

# Fig 2: well-rated share by the cast's main actor type
p2 = prof.sort_values("well_rated_share")
fig, ax = plt.subplots(figsize=(8.5, 4))
ax.barh([f"{n} ({f:,} films)" for n, f in zip(p2.name, p2.films_led)], p2.well_rated_share * 100,
        color=[BLUE if v == p2.well_rated_share.max() else GREY for v in p2.well_rated_share])
for i, v in enumerate(p2.well_rated_share):
    ax.text(v * 100 + .5, i, f"{v:.0%}", va="center")
ax.axvline(tr_t.avg_rating.ge(7).mean() * 100, color="black", ls="--", lw=1)
ax.set_xlabel("Films rated 7.0+ (%), training films 2000–2017")
ax.set_title("Hit rates differ a lot by the cast's main actor type", loc="left")
fig.tight_layout(); fig.savefig(FIG / "fig2_hit_rate_by_cast_type.png", dpi=200); plt.close(fig)

print("\nDone.")
