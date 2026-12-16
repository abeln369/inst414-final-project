# Can We Spot a Hit Before We License It? (INST414 Final Project)

Extends my Module 5 post, [Can We Predict a Hit Before We License It?](https://medium.com/@anegash1/can-we-predict-a-hit-before-we-license-it-supervised-learning-on-20-000-imdb-movies-9f924415d67e),
with methods from my Module 3 post, [Typecast: Clustering Hollywood Actors by Genre](https://medium.com/@anegash1/typecast-clustering-hollywood-actors-by-genre-c9a9c2c7648c) ([code](https://github.com/abeln369/inst414-actor-clusters)).

**Stakeholder:** a streaming service's content acquisitions team deciding which catalog films to shortlist for licensing.
**Question:** using only pre-deal information, can we rank films so the top of the list is mostly films rated 7.0+ on IMDB, and does that hold for newer films?

## What this adds to Module 5
1. **Module 3 k-means actor clusters** (k = 6, actors with 5+ films, genre-share vectors), rebuilt from training films only and turned into 9 "cast type" features per film.
2. **Time-based test:** train on 2000–2017 films, test on 2018–2022.
3. **Stress tests:** 6.5 rating cutoff, small films (<1,000 votes), and a 1,000-vote label cutoff.

## Main results (`outputs/experiment_results.csv`)
| Test | Model | Top-10% hit rate | Top-20% capture | ROC AUC |
| --- | --- | --- | --- | --- |
| Random split | Module 5 model | 65.1% | 72.9% | 0.895 |
| Random split | + Module 3 cast clusters | 64.8% | 72.1% | 0.894 |
| Time split | Module 5 model | 56.4% | 65.5% | 0.872 |
| Time split | + Module 3 cast clusters | 56.4% | 65.4% | 0.869 |

## Run it
```
pip install -r requirements.txt
python final_project.py
```
Runs in about a minute. The script downloads the course IMDB data
([imdb_movies_2000to2022.prolific.json](https://raw.githubusercontent.com/cbuntain/umd.inst414/main/data/imdb_movies_2000to2022.prolific.json))
into `data/` on first run. `data/movie_to_cluster.csv` is the provided Module 5 film-cluster file from ELMS.
The script stops with an error if the cleaning counts or cluster sanity checks fail.

## Outputs
- `figures/fig1_actor_clusters.png`: genre mix of the six actor clusters
- `figures/fig2_hit_rate_by_cast_type.png`: share of films rated 7.0+ by the cast's main actor type
- `figures/fig3_hit_rate_by_decile_time_split.png`: hit rate by score decile on 2018–2022 films
- `outputs/experiment_results.csv`: all models and stress tests
- `outputs/small_film_check.csv`, `outputs/cutoff_overlap.csv`, `outputs/error_films_revisit.csv`
- `outputs/feature_importance_final.csv`, `outputs/actor_cluster_profile.csv`, `outputs/actor_cluster_centroids.csv`,
  `outputs/actor_k_selection.csv`, `outputs/genre_fit_quartiles.csv`, `outputs/cleaning_steps.csv`
