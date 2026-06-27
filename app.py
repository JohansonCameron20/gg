import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')


st.set_page_config(page_title="Gacha Game Market Analysis", layout="wide")
st.title("Gacha Game Market Churn Analysis")


@st.cache_data
def load_and_clean_data():
    df = pd.read_excel('Gacha_Games.xlsx')
    
    df['Monthly_Downloads'] = pd.to_numeric(df['Monthly_Downloads'], errors='coerce')
    df['Monthly_Downloads'] = df['Monthly_Downloads'].fillna(0)
    df['Lifetime_Downloads'] = df['Lifetime_Downloads'].fillna(0)
    df['Region'] = df['Region'].fillna('Global')
    df['Gacha_Type'] = df['Gacha_Type'].fillna('Character')
    
    drop_columns = ['Game_Title', 'Developers', 'Hard_Pity_Count']
    df_clean = df.drop(columns=drop_columns, errors='ignore')
    
    df_encode = pd.get_dummies(df_clean.drop(columns=['Art_Style'], errors='ignore'), drop_first=True)
    
    X = df_encode.drop(columns=['Status_EOS']) if 'Status_EOS' in df_encode.columns else df_encode
    if 'Status_Active' in df_encode.columns:
        X = X.drop(columns=['Status_Active'])
    y = df['Status']
    
    return df, df_clean, X, y

try:
    df_raw, df, X, y = load_and_clean_data()
except FileNotFoundError:
    st.error("Could not find `Gacha_Games.xlsx`. Please make sure it's in the same directory.")
    st.stop()

st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Data Overview & EDA", "Machine Learning Model", "Market Segmentation"])

if page == "Data Overview & EDA":
    st.header("Data Overview & Exploratory Data Analysis")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Games", df.shape[0])
    col2.metric("Active Games", df[df['Status']=='Active'].shape[0])
    col3.metric("EOS (End of Service)", df[df['Status']=='EOS'].shape[0])
    
    st.subheader("Raw Data Sample")
    st.dataframe(df_raw.sample(5))
    
    st.subheader("Distributions")
    colA, colB = st.columns(2)
    
    with colA:
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        sns.histplot(df['Probability_Highest_Rate'], bins=30, kde=True, ax=ax1)
        ax1.set_xlabel('Probability Highest Rate')
        ax1.set_title('Distribution of Highest Rate Probability')
        st.pyplot(fig1)
        
    with colB:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.histplot(df['Monthly_F2P_Pull_Income'], bins=30, kde=True, ax=ax2)
        ax2.set_xlabel('Monthly F2P Pull Income')
        ax2.set_title('Distribution of F2P Pull Income')
        st.pyplot(fig2)
        
    st.subheader("Impact of Features on Status")
    colC, colD = st.columns(2)
    
    with colC:
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        sns.boxplot(y='Highest_Revenue_Monthly', x='Status', data=df, ax=ax3)
        ax3.set_title('Game Status vs Highest Monthly Revenue')
        st.pyplot(fig3)
        
    with colD:
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        sns.countplot(x='Art_Style', hue='Status', data=df_raw, ax=ax4)
        ax4.set_title('Game Status vs Art Style')
        plt.xticks(rotation=45, ha="right")
        st.pyplot(fig4)

elif page == "Machine Learning Model":
    st.header("Machine Learning Model (Random Forest)")
    st.write("Predicting whether a game will survive (Active) or shut down (EOS).")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    
    # Tuned balanced model
    model = RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    st.subheader("Model Metrics")
    col1, col2 = st.columns(2)
    
    acc = accuracy_score(y_test, y_pred)
    col1.metric("Accuracy", f"{acc*100:.2f}%")
    
    with col2:
        st.text("Confusion Matrix:")
        st.dataframe(pd.DataFrame(confusion_matrix(y_test, y_pred, labels=model.classes_), 
                                  index=model.classes_, 
                                  columns=[f"Pred {c}" for c in model.classes_]))
                                  
    st.text("Classification Report:")
    st.text(classification_report(y_test, y_pred))
    
    st.subheader("Feature Importance")
    fi = pd.DataFrame({
        'Features': X.columns,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(y=fi['Features'].head(15), x=fi['Importance'].head(15), ax=ax)
    ax.set_title("Top 15 Most Important Features")
    st.pyplot(fig)


elif page == "Market Segmentation":
    st.header("Market Segmentation (K-Means Clustering)")
    
    # Base model for probability
    base_model = RandomForestClassifier(n_estimators=100, max_depth=3, random_state=42, class_weight='balanced')
    base_model.fit(X, y)
    
    # Calculate Active probability
    active_idx = list(base_model.classes_).index('Active') if 'Active' in base_model.classes_ else 0
    y_prob = base_model.predict_proba(X)[:, active_idx] 
    
    segmentation_data = pd.DataFrame({
        'Probability Highest Rate': df['Probability_Highest_Rate'],
        'Monthly F2P Pull Income': df['Monthly_F2P_Pull_Income'],
        'Highest Revenue Monthly': df['Highest_Revenue_Monthly'],
        'Survival probablity': y_prob 
    })
    
    scaler = StandardScaler()
    segmentation_data_scaled = scaler.fit_transform(segmentation_data)
    
    kmeans = KMeans(n_clusters=3, random_state=42)
    cluster = kmeans.fit_predict(segmentation_data_scaled)
    segmentation_data['cluster'] = cluster
    
    cluster_summary_labels = {
        0: 'Niche Low Revenue Games',
        1: 'Generous F2P Games',
        2: 'High Revenue Giants'
    }
    segmentation_data['quality'] = segmentation_data['cluster'].map(cluster_summary_labels)
    
    st.subheader("Cluster Visualization")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(x='Probability Highest Rate', y='Highest Revenue Monthly', data=segmentation_data, hue='quality', palette='Set1', ax=ax)
    ax.set_title("Market Segments by Probability Rate and Revenue")
    st.pyplot(fig)
    
    st.subheader("Cluster Profiles")
    cluster_summary = segmentation_data.groupby('quality').mean().drop(columns=['cluster'])
    st.dataframe(cluster_summary)
