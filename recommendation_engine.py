import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

def get_recommendations(user_id, music_df, user_profiles, top_n=10):
    
    unique_songs = music_df.drop_duplicates(subset=['track_id']).copy()
    
    audio_features = [
        'danceability', 'energy', 'loudness', 'speechiness', 
        'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo'
    ]
    
    if user_id not in user_profiles.index:
        unique_songs['score'] = unique_songs['popularity'] / 100
        return unique_songs.sort_values(
            by='score',
            ascending=False
        ).head(top_n)

    user_vec = user_profiles.loc[[user_id]]
    
    song_genres = pd.get_dummies(unique_songs['track_genre'])
    common_genres = sorted(
        list(
            set(user_profiles.columns)
            &
            set(song_genres.columns)
        )
    )

    if len(common_genres) == 0:
        raise ValueError(
            "No matching genre columns found between "
            "preference_vector and songs."
        )

    song_genre_mat = song_genres[common_genres].values
    user_genre_vec = user_vec[common_genres].values
    scaler = MinMaxScaler()
    scaled_songs_audio = scaler.fit_transform(unique_songs[audio_features])
    
    user_history = music_df[music_df['user_id'] == user_id]
    
    if not user_history.empty:
        user_audio_mean = user_history[audio_features].mean().values.reshape(1, -1)
        scaled_user_audio = scaler.transform(user_audio_mean)
    else:
        scaled_user_audio = np.zeros((1, len(audio_features)))
        
    song_features_combined = np.hstack((song_genre_mat, scaled_songs_audio))
    user_features_combined = np.hstack((user_genre_vec, scaled_user_audio))
    
    content_scores = cosine_similarity(user_features_combined, song_features_combined).flatten()
    
    collab_scores = unique_songs['popularity'].values / 100.0
    
    hybrid_scores = (0.9 * content_scores) + (0.1 * collab_scores)
    
    unique_songs['score'] = hybrid_scores

    listened_songs = user_history['track_id'].unique()

    new_recommendations = unique_songs[
        ~unique_songs['track_id'].isin(listened_songs)
    ]

    final_results = new_recommendations.copy()

    # Small diversity boost
    final_results['score'] += np.random.uniform(
        0,
        0.02,
        len(final_results)
    )

    final_results = final_results.sort_values(
        by='score',
        ascending=False
    )

    # PEARSON COLLABORATIVE FILTERING

    pearson_recs = get_pearson_collaborative_recs(
        user_id,
        music_df,
        top_n=top_n
    )

    # Merge Pearson recommendations
    if not pearson_recs.empty:

        pearson_full = unique_songs[
            unique_songs['track_id'].isin(
                pearson_recs['track_id']
            )
        ].copy()

        pearson_full['score'] += 0.05

        final_results = pd.concat([
            final_results,
            pearson_full
        ]).drop_duplicates(
            subset='track_id'
        )

        final_results = final_results.sort_values(
            by='score',
            ascending=False
        )

        return final_results.head(top_n)

def get_pearson_collaborative_recs(target_user_id, music_df, top_n=10):
    
    # Create interaction column
    music_df['interaction'] = 1 

    # Create user-item matrix
    user_item_matrix = music_df.pivot_table(
        index='user_id',
        columns='track_id',
        values='interaction',
        fill_value=0
    )
    
    if target_user_id not in user_item_matrix.index:
        return pd.DataFrame() 

    
    user_similarity = user_item_matrix.T.corr(method='pearson')
    
    target_user_similarities = user_similarity[target_user_id].drop(target_user_id)
    
    similar_users = target_user_similarities.nlargest(5).index
    
    
    target_user_listened = set(music_df[music_df['user_id'] == target_user_id]['track_id'])
    
    recommendations = []
    for sim_user in similar_users:
        sim_user_listened = set(music_df[music_df['user_id'] == sim_user]['track_id'])
        new_songs = sim_user_listened - target_user_listened
        recommendations.extend(list(new_songs))
        
    recs_df = pd.DataFrame({'track_id': list(set(recommendations))})
    return recs_df.head(top_n)