import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import coo_matrix
import streamlit as st
import tensorflow as tf
from tensorflow.keras import layers

@st.cache_data
def load_data():
    courses = pd.read_csv('data/courses.csv')
    interactions = pd.read_csv('data/interactions.csv')
    return courses, interactions

def preprocess_courses(courses):
    courses['text'] = (
        courses['title'].fillna('') + ' ' +
        courses['subject'].fillna('') + ' ' +
        courses['difficulty'].fillna('') + ' ' +
        courses['tags'].fillna('') + ' ' +
        courses['description'].fillna('')
    )
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
    tfidf_matrix = tfidf.fit_transform(courses['text'])
    return tfidf_matrix

def preprocess_interactions(interactions):
    return interactions.dropna(subset=['user_id', 'course_id', 'rating'])

def content_recommend(courses, tfidf_matrix, course_id, top_n=5):
    if course_id not in courses['course_id'].values:
        return []
    idx = courses.index[courses['course_id'] == course_id].tolist()[0]
    sim = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    similar_idx = sim.argsort()[::-1][1:top_n+1]
    return courses.iloc[similar_idx][['course_id', 'title', 'subject']]

def build_user_item_matrix(interactions):
    user_enc = {u: i for i, u in enumerate(interactions['user_id'].unique())}
    item_enc = {i: j for j, i in enumerate(interactions['course_id'].unique())}
    rows = interactions['user_id'].map(user_enc)
    cols = interactions['course_id'].map(item_enc)
    data = interactions['rating']
    matrix = coo_matrix((data, (rows, cols)), shape=(len(user_enc), len(item_enc)))
    return matrix, user_enc, item_enc

def svd_recommend(interactions, courses, user_id, top_n=5):
    matrix, user_enc, item_enc = build_user_item_matrix(interactions)
    if user_id not in user_enc:
        return []
    svd = TruncatedSVD(n_components=20, random_state=42)
    user_factors = svd.fit_transform(matrix)
    item_factors = svd.components_.T

    user_idx = user_enc[user_id]
    scores = item_factors @ user_factors[user_idx]
    top_idx = scores.argsort()[::-1][:top_n]
    inv_item_enc = {v: k for k, v in item_enc.items()}
    rec_ids = [inv_item_enc[i] for i in top_idx]
    return courses[courses['course_id'].isin(rec_ids)][['course_id', 'title', 'subject']]

def build_ncf_model(num_users, num_items, embedding_dim=32):
    user_input = layers.Input(shape=(1,))
    item_input = layers.Input(shape=(1,))
    user_emb = layers.Embedding(num_users, embedding_dim)(user_input)
    item_emb = layers.Embedding(num_items, embedding_dim)(item_input)
    u = layers.Flatten()(user_emb)
    v = layers.Flatten()(item_emb)
    x = layers.concatenate([u, v])
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dense(64, activation='relu')(x)
    output = layers.Dense(1)(x)
    model = tf.keras.Model(inputs=[user_input, item_input], outputs=output)
    model.compile(optimizer='adam', loss='mse')
    return model

def train_ncf(interactions, user_enc, item_enc, epochs=3):
    df = interactions.copy()
    df['user_idx'] = df['user_id'].map(user_enc)
    df['item_idx'] = df['course_id'].map(item_enc)
    model = build_ncf_model(len(user_enc), len(item_enc))

    model.fit([df['user_idx'], df['item_idx']], df['rating'], epochs=epochs, batch_size=256,
              verbose=0)
    return model

def ncf_recommend(model, user_id, courses, user_enc, item_enc, top_n=5):
    if user_id not in user_enc:
        return []
    user_idx = user_enc[user_id]
    inv_item_enc = {v: k for k, v in item_enc.items()}
    all_items = np.array(list(item_enc.values()))
    user_array = np.array([user_idx] * len(all_items))
    preds = model.predict([user_array, all_items], verbose=0).flatten()
    top_items = preds.argsort()[::-1][:top_n]
    rec_ids = [inv_item_enc[i] for i in top_items]
    return courses[courses['course_id'].isin(rec_ids)][['course_id', 'title', 'subject']]

def main():
    st.title(" Personalized E-Learning Recommendation System")
    user_id_input = st.text_input("Enter your User ID:")

    if st.button("Get Recommendations") and user_id_input:
        user_id = user_id_input.strip()
        courses, interactions = load_data()
        tfidf_matrix = preprocess_courses(courses)
        interactions = preprocess_interactions(interactions)

        # Content-Based
        st.subheader(" Content-Based Recommendations")
        user_history = interactions[interactions['user_id'] == user_id]
        if not user_history.empty:
            last_course_id = user_history.iloc[-1]['course_id']
            content_recs = content_recommend(courses, tfidf_matrix, last_course_id)
            st.write(content_recs)
        else:
            st.info("No interaction history found. Showing popular courses.")
            st.write(courses[['course_id', 'title', 'subject']].head(5))

        st.subheader(" Collaborative Filtering (SVD)")
        svd_recs = svd_recommend(interactions, courses, user_id)
        if len(svd_recs) > 0:
            st.write(svd_recs)
        else:
            st.info("Not enough data for collaborative recommendations.")

        st.subheader(" Neural Collaborative Filtering")
        matrix, user_enc, item_enc = build_user_item_matrix(interactions)
        model = train_ncf(interactions, user_enc, item_enc, epochs=3)
        ncf_recs = ncf_recommend(model, user_id, courses, user_enc, item_enc)
        if len(ncf_recs) > 0:
            st.write(ncf_recs)
        else:
            st.info("Not enough data for NCF recommendations.")

if __name__ == '__main__':
    main()
