import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import (
    mean_squared_error,
    precision_score,
    recall_score
)

# 1. TOP-K METRICS

def evaluate_top_k(recommended_items, actual_liked_items, k=10):
    """
    Calculates Precision@K and Recall@K.
    """

    top_k_recs = recommended_items[:k]

    hits = len(
        set(top_k_recs) &
        set(actual_liked_items)
    )

    precision_at_k = hits / k if k > 0 else 0

    recall_at_k = (
        hits / len(actual_liked_items)
        if len(actual_liked_items) > 0
        else 0
    )

    return precision_at_k, recall_at_k

# 2. PEARSON SIMILARITY
def calculate_pearson_similarity(user_matrix):
    """
    Calculates Pearson similarity matrix.
    """

    df_matrix = pd.DataFrame(user_matrix)

    pearson_corr = (
        df_matrix.T
        .corr(method='pearson')
        .fillna(0)
        .values
    )

    return pearson_corr

# 3. FULL EVALUATION PIPELINE
def run_full_evaluation(df):

    # PREPARE DATA

    # Convert play_count into rating scale (1–5)
    df['rating'] = pd.qcut(
        df['play_count'],
        5,
        labels=[1, 2, 3, 4, 5]
    ).astype(float)

    # Sample for performance
    df_sample = df.sample(
        n=min(15000, len(df)),
        random_state=42
    )

    # Train/Test Split
    train_df, test_df = train_test_split(
        df_sample,
        test_size=0.2,
        random_state=42
    )

    # COLLABORATIVE FILTERING
    user_item_matrix = train_df.pivot_table(
        index='user_id',
        columns='track_id',
        values='rating'
    ).fillna(0)

    user_similarity_cos = cosine_similarity(
        user_item_matrix
    )

    user_sim_df = pd.DataFrame(
        user_similarity_cos,
        index=user_item_matrix.index,
        columns=user_item_matrix.index
    )

    def predict_cf(user_id, track_id):

        if (
            user_id in user_item_matrix.index
            and track_id in user_item_matrix.columns
        ):

            sim_scores = user_sim_df[user_id]

            track_ratings = user_item_matrix[track_id]

            idx = track_ratings > 0

            if idx.sum() > 0:

                return np.dot(
                    sim_scores[idx],
                    track_ratings[idx]
                ) / (
                    sim_scores[idx].sum() + 1e-9
                )

        return train_df['rating'].mean()

    # CONTENT-BASED FILTERING

    features = [
        'danceability',
        'energy',
        'acousticness',
        'instrumentalness',
        'valence',
        'tempo'
    ]

    content_df = (
        df_sample[['track_id'] + features]
        .drop_duplicates(subset=['track_id'])
        .set_index('track_id')
    )

    content_df['tempo'] = (
        content_df['tempo']
        / content_df['tempo'].max()
    )

    liked_tracks = train_df[
        train_df['rating'] >= 4
    ]

    user_profiles = (
        liked_tracks
        .groupby('user_id')[features]
        .mean()
    )

    def predict_cb(user_id, track_id):

        if (
            user_id in user_profiles.index
            and track_id in content_df.index
        ):

            user_prof = (
                user_profiles.loc[user_id]
                .values
                .reshape(1, -1)
            )

            track_feat = (
                content_df.loc[track_id]
                .values
                .reshape(1, -1)
            )

            sim = cosine_similarity(
                user_prof,
                track_feat
            )[0][0]

            return (sim + 1) * 2.5

        return train_df['rating'].mean()

    # HYBRID FILTERING

    def predict_hybrid(user_id, track_id):

        cf_score = predict_cf(
            user_id,
            track_id
        )

        cb_score = predict_cb(
            user_id,
            track_id
        )

        return (cf_score + cb_score) / 2

    # RUN PREDICTIONS
    y_true = test_df['rating'].values

    print("Running evaluation...")

    y_pred_cf = [
        predict_cf(u, t)
        for u, t in zip(
            test_df['user_id'],
            test_df['track_id']
        )
    ]

    y_pred_cb = [
        predict_cb(u, t)
        for u, t in zip(
            test_df['user_id'],
            test_df['track_id']
        )
    ]

    y_pred_hy = [
        predict_hybrid(u, t)
        for u, t in zip(
            test_df['user_id'],
            test_df['track_id']
        )
    ]

    # RMSE
    rmse_cf = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred_cf
        )
    )

    rmse_cb = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred_cb
        )
    )

    rmse_hy = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred_hy
        )
    )

    # PRECISION & RECALL
    y_true_bin = (
        y_true >= 3.5
    ).astype(int)

    precision_cf = precision_score(
        y_true_bin,
        (np.array(y_pred_cf) >= 3.5).astype(int),
        zero_division=0
    )

    precision_cb = precision_score(
        y_true_bin,
        (np.array(y_pred_cb) >= 3.5).astype(int),
        zero_division=0
    )

    precision_hy = precision_score(
        y_true_bin,
        (np.array(y_pred_hy) >= 3.5).astype(int),
        zero_division=0
    )

    recall_cf = recall_score(
        y_true_bin,
        (np.array(y_pred_cf) >= 3.5).astype(int),
        zero_division=0
    )

    recall_cb = recall_score(
        y_true_bin,
        (np.array(y_pred_cb) >= 3.5).astype(int),
        zero_division=0
    )

    recall_hy = recall_score(
        y_true_bin,
        (np.array(y_pred_hy) >= 3.5).astype(int),
        zero_division=0
    )

    # RESULTS DATAFRAME
    results_df = pd.DataFrame({
        "Model": [
            "Collaborative",
            "Content-Based",
            "Hybrid"
        ],
        "RMSE": [
            rmse_cf,
            rmse_cb,
            rmse_hy
        ],
        "Precision@10": [
            precision_cf,
            precision_cb,
            precision_hy
        ],
        "Recall@10": [
            recall_cf,
            recall_cb,
            recall_hy
        ]
    })

    return results_df


# 4. VISUALIZATION
def plot_and_save_evaluation(results_df):

    models_names = results_df["Model"]

    rmse_scores = results_df["RMSE"]

    precision_scores = results_df["Precision@10"]

    recall_scores = results_df["Recall@10"]

    plt.style.use('ggplot')

    x = np.arange(len(models_names))

    width = 0.25

    # RMSE Chart
    fig1, ax1 = plt.subplots(figsize=(8, 5))

    ax1.bar(
        models_names,
        rmse_scores
    )

    ax1.set_title(
        'RMSE Comparison (Lower is Better)'
    )

    ax1.set_ylabel('RMSE')

    plt.tight_layout()

    plt.savefig(
        'rmse_comparison.png',
        dpi=300
    )

    plt.close(fig1)

    # Precision & Recall Chart
    fig2, ax2 = plt.subplots(figsize=(10, 6))

    ax2.bar(
        x - width/2,
        precision_scores,
        width,
        label='Precision@10'
    )

    ax2.bar(
        x + width/2,
        recall_scores,
        width,
        label='Recall@10'
    )

    ax2.set_ylabel('Scores')

    ax2.set_title(
        'Precision and Recall @ 10 Comparison'
    )

    ax2.set_xticks(x)

    ax2.set_xticklabels(models_names)

    ax2.legend()

    plt.tight_layout()

    plt.savefig(
        'precision_recall_comparison.png',
        dpi=300
    )

    plt.close(fig2)

    print("Evaluation charts saved successfully.")


# 5. TEST EXECUTION
if __name__ == "__main__":

    df = pd.read_csv(
        "processed_music_dataset.csv"
    )

    results = run_full_evaluation(df)

    print("\n--- Evaluation Results ---")
    print(results)

    results.to_csv(
        "system_evaluation_report.csv",
        index=False
    )

    plot_and_save_evaluation(results)