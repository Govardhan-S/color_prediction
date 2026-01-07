import streamlit as st
import numpy as np
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from yellowbrick.cluster import KElbowVisualizer
import webcolors

def closest_color(requested_color):
    min_colors = {}
    for key, name in webcolors.CSS3_HEX_TO_NAMES.items():
        r_c, g_c, b_c = webcolors.hex_to_rgb(key)
        rd = (r_c - requested_color[0]) ** 2
        gd = (g_c - requested_color[1]) ** 2
        bd = (b_c - requested_color[2]) ** 2
        min_colors[(rd + gd + bd)] = name
    return min_colors[min(min_colors.keys())]

def get_color_name(requested_color):
    try:
        closest_name = webcolors.rgb_to_name(requested_color)
    except ValueError:
        closest_name = closest_color(requested_color)
    return closest_name

def dominant_colors(image, max_clusters=10):
    # Resize image (optional)
    image = image.resize((320, 320))

    # Convert image to NumPy array
    ar = np.array(image).reshape((-1, 3)).astype(float)

    # Apply MiniBatchKMeans clustering
    kmeans = MiniBatchKMeans(init="k-means++", max_iter=4, random_state=1000)

    # Use Yellowbrick's KElbowVisualizer to find the optimal k
    visualizer = KElbowVisualizer(kmeans, k=(1, max_clusters), timings=False)
    visualizer.fit(ar)
    optimal_k = visualizer.elbow_value_

    # Apply MiniBatchKMeans clustering with the optimal number of clusters
    kmeans_optimal = MiniBatchKMeans(n_clusters=optimal_k, init="k-means++", max_iter=4, random_state=1000)
    codes_optimal = kmeans_optimal.fit_predict(ar)

    # Count occurrences of each cluster
    counts_optimal = np.bincount(codes_optimal)

    # Extract dominant colors
    colors_optimal = [tuple(map(int, center)) for center in kmeans_optimal.cluster_centers_[np.argsort(counts_optimal)[::-1]]]

    return colors_optimal

st.title('Dominant Colors Extractor')

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image.', use_column_width=True)
    st.write("")
    st.write("Extracting dominant colors...")
    
    result_colors = dominant_colors(image, max_clusters=10)
    
    st.write("Dominant Colors:")
    cols = st.columns(len(result_colors))
    for i, color in enumerate(result_colors):
        color_name = get_color_name(color)
        cols[i].markdown(f'<div style="background-color: rgb{color}; width: 150px; height: 150px;"></div>', unsafe_allow_html=True)
        cols[i].write(f'RGB: {color}')
        cols[i].write(f'Color Name: {color_name}')
