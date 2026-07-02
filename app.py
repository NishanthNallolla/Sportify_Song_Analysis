import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Spotify Music Analysis & Recommendation",
    page_icon="🎵",
    layout="wide"
)

st.title("🎧 Spotify Music Data Analysis")
st.subheader("Decision Support System using Machine Learning")

# ==================================================
# LOAD DATA
# ==================================================

@st.cache_data
def load_data():

    tracks = pd.read_csv("tracks.csv")
    artists = pd.read_csv("artists.csv")

    # Create year column
    if "release_date" in tracks.columns:

        tracks["release_date"] = pd.to_datetime(
            tracks["release_date"],
            errors="coerce"
        )

        tracks["year"] = tracks["release_date"].dt.year

    # ------------------------------------------
    # Merge followers from artists.csv
    # ------------------------------------------

    if "id_artists" in tracks.columns:

        tracks["artist_id"] = (
            tracks["id_artists"]
            .astype(str)
            .str.replace("[", "", regex=False)
            .str.replace("]", "", regex=False)
            .str.replace("'", "", regex=False)
            .str.split(",")
            .str[0]
            .str.strip()
        )

        artists["id"] = artists["id"].astype(str)

        tracks = tracks.merge(
            artists[["id", "followers"]],
            left_on="artist_id",
            right_on="id",
            how="left"
        )

    return tracks, artists


tracks, artists = load_data()

# ==================================================
# SIDEBAR
# ==================================================

page = st.sidebar.selectbox(
    "Select Page",
    [
        "Home",
        "Dataset",
        "EDA",
        "KMeans Clustering",
        "Song Recommendation"
    ]
)

# ==================================================
# HOME
# ==================================================

if page == "Home":

    st.header("Project Overview")

    st.markdown("""
    This project analyzes Spotify music data and uses Machine Learning techniques
    to provide intelligent song recommendations.

    ### Features

    - Exploratory Data Analysis
    - Correlation Analysis
    - KMeans Clustering
    - KNN Recommendation System

    ### Technologies

    - Python
    - Pandas
    - Scikit-Learn
    - Streamlit
    """)

# ==================================================
# DATASET
# ==================================================

elif page == "Dataset":

    st.header("Tracks Dataset")

    st.write(tracks.head())

    st.write("Shape:", tracks.shape)

    st.subheader("Columns")

    st.write(tracks.columns.tolist())

    st.header("Artists Dataset")

    st.write(artists.head())

    st.write("Shape:", artists.shape)

# ==================================================
# EDA
# ==================================================

elif page == "EDA":

    st.header("Exploratory Data Analysis")

    if "popularity" in tracks.columns:

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.hist(
            tracks["popularity"].dropna(),
            bins=30
        )

        ax.set_xlabel("Popularity")
        ax.set_ylabel("Count")

        st.pyplot(fig)

    if "danceability" in tracks.columns:

        st.subheader("Danceability Distribution")

        fig, ax = plt.subplots(figsize=(8,4))

        ax.hist(
            tracks["danceability"].dropna(),
            bins=30
        )

        ax.set_xlabel("Danceability")
        ax.set_ylabel("Count")

        st.pyplot(fig)

    #  Energy Distribution
    # ----------------------------------------

    if "energy" in tracks.columns:

        st.subheader("Energy Distribution")

        fig, ax = plt.subplots(figsize=(8,4))

        ax.hist(
            tracks["energy"].dropna(),
            bins=30
        )

        ax.set_xlabel("Energy")
        ax.set_ylabel("Count")

        st.pyplot(fig)

    # ----------------------------------------
    # Top 10 Popular Songs
    # ----------------------------------------

    if "popularity" in tracks.columns and "name" in tracks.columns:

        st.subheader("Top 10 Most Popular Songs")

        top_songs = (
            tracks
            .sort_values(
                by="popularity",
                ascending=False
            )
            .head(10)
        )

        fig, ax = plt.subplots(figsize=(10,5))

        ax.barh(
            top_songs["name"],
            top_songs["popularity"]
        )

        ax.set_xlabel("Popularity")
        ax.set_ylabel("Song")

        plt.tight_layout()

        st.pyplot(fig)

    if (
        "danceability" in tracks.columns
        and
        "energy" in tracks.columns
    ):

        st.subheader("Danceability vs Energy")

        fig, ax = plt.subplots(figsize=(8,5))

        sample = tracks.sample(
            min(5000, len(tracks)),
            random_state=42
        )

        ax.scatter(
            sample["danceability"],
            sample["energy"],
            alpha=0.3
        )

        ax.set_xlabel("Danceability")
        ax.set_ylabel("Energy")

        st.pyplot(fig)
    
    if "year" in tracks.columns:

        st.subheader("Tracks Released Per Year")

        year_count = (
            tracks["year"]
            .value_counts()
            .sort_index()
        )

        fig, ax = plt.subplots(figsize=(12,5))

        ax.plot(
            year_count.index,
            year_count.values
        )

        ax.set_xlabel("Year")
        ax.set_ylabel("Number of Songs")

        st.pyplot(fig)

    

    numeric = tracks.select_dtypes(include="number")

    if len(numeric.columns) > 1:

        st.subheader("Correlation Matrix")

        st.dataframe(
            numeric.corr().round(2)
        )

# ==================================================
# KMEANS CLUSTERING
# ==================================================

elif page == "KMeans Clustering":

    st.header("Music Style Clustering")

    features = [
        "danceability",
        "energy"
    ]

    data = tracks[features].dropna().copy()

    scaler = StandardScaler()

    scaled = scaler.fit_transform(data)

    model = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    data["Cluster"] = model.fit_predict(scaled)

    st.write(data.head())

    fig, ax = plt.subplots(figsize=(8, 5))

    for cluster in sorted(data["Cluster"].unique()):

        temp = data[
            data["Cluster"] == cluster
        ]

        ax.scatter(
            temp["danceability"],
            temp["energy"],
            alpha=0.6,
            label=f"Cluster {cluster}"
        )

    ax.set_xlabel("Danceability")
    ax.set_ylabel("Energy")

    ax.legend()

    st.pyplot(fig)

# ==================================================
# SONG RECOMMENDATION
# ==================================================

elif page == "Song Recommendation":

    st.header("🎵 KNN Song Recommendation")

    required_features = [
        "year",
        "danceability",
        "energy",
        "followers"
    ]

    data = tracks.dropna(
        subset=required_features
    ).copy()

    if len(data) == 0:

        st.error(
            "No records available after merging followers."
        )

    else:

        X = data[required_features]

        scaler = StandardScaler()

        X_scaled = scaler.fit_transform(X)

        knn = NearestNeighbors(
            n_neighbors=5,
            metric="euclidean"
        )

        knn.fit(X_scaled)

        st.subheader("Enter Song Preferences")

        year = st.slider(
            "Release Year",
            int(data["year"].min()),
            int(data["year"].max()),
            2015
        )

        danceability = st.slider(
            "Danceability",
            0.0,
            1.0,
            0.5
        )

        energy = st.slider(
            "Energy",
            0.0,
            1.0,
            0.5
        )

        followers = st.number_input(
            "Artist Followers",
            min_value=0,
            value=100000
        )

        if st.button("Recommend Songs"):

            user_input = pd.DataFrame(
                [[
                    year,
                    danceability,
                    energy,
                    followers
                ]],
                columns=required_features
            )

            user_scaled = scaler.transform(
                user_input
            )

            distances, indices = knn.kneighbors(
                user_scaled
            )

            st.success(
                "Top Recommended Songs"
            )

            for idx in indices[0]:

                song = data.iloc[idx]

                st.markdown(
                    f"### 🎶 {song['name']}"
                )

                if "artists" in song.index:
                    st.write(
                        "Artist:",
                        song["artists"]
                    )

                if "popularity" in song.index:
                    st.write(
                        "Popularity:",
                        song["popularity"]
                    )

                st.write(
                    "Year:",
                    int(song["year"])
                )

                st.write(
                    "Danceability:",
                    round(song["danceability"], 2)
                )

                st.write(
                    "Energy:",
                    round(song["energy"], 2)
                )

                st.write(
                    "Followers:",
                    int(song["followers"])
                )

                st.divider()