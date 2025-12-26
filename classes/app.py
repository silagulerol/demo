import streamlit as st
import pandas as pd
import json
import os
import plotly.express as px
from collections import Counter     
from itertools import combinations   
from Recommender import JobRecommender

# Sayfa Ayarları
st.set_page_config(page_title="Job Market Analyzer", layout="wide")

# --- GÜNCELLENMİŞ VERİ YÜKLEME FONKSİYONLARI ---
@st.cache_data
def load_trend_data():
    # Streamlit hem "data/" klasörüne hem de ana dizine baksın
    possible_paths = ["data/job_trend_data.csv", "job_trend_data.csv"]
    
    for path in possible_paths:
        if os.path.exists(path):
            print("path bulundu")
            try:
                df = pd.read_csv(path)
                print("path okundu")
                df['date'] = pd.to_datetime(df['date'])
                return df
            except Exception as e:
                st.error(f"CSV okunurken hata oluştu: {e}")
                
    # Hiçbir yerde bulunamazsa
    return pd.DataFrame()

@st.cache_data
def load_labeled_data():
    # Aranacak klasörler: 'data' klasörü ve mevcut dizin ('.')   
    found_files = []

    if os.path.exists("../data/"):
        # Klasördeki uygun dosyaları listele
        files = [os.path.join("../data/", f) for f in os.listdir("../data/") 
                    if f.startswith("labeled_jobs") and f.endswith(".json")]
        print(files)
        found_files.extend(files)
    
    # Dosyaları ismine göre (tarih içerdiği için) tersten sırala -> En yenisi en başa gelir
    found_files.sort(reverse=True)
    
    if found_files:
        best_file = found_files[0]
        try:
            with open(best_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return pd.DataFrame(data), best_file
        except Exception:
            return pd.DataFrame(), None

    return pd.DataFrame(), None

def plot_skill_correlation(df_trends):
    """Hangi yetenekler birlikte aranıyor? (Co-occurrence Matrix)"""
    if df_trends.empty:
        return None
    
    # Aynı iş ilanındaki yetenekleri grupla
    # Not: CSV'de unique ID yok, o yüzden Tarih ve Başlık kombinasyonunu bir ilan varsayıyoruz
    grouped = df_trends.groupby(['date', 'job_title'])['skill'].apply(list).reset_index()
    
    # İkili kombinasyonları say
    skill_pairs = Counter()
    for skills in grouped['skill']:
        if len(skills) > 1:
            skills.sort() # A-B ile B-A aynı sayılsın diye sıralıyoruz
            for pair in combinations(skills, 2):
                skill_pairs[pair] += 1
                
    if not skill_pairs:
        return None

    # DataFrame'e dönüştür
    pair_df = pd.DataFrame(skill_pairs.items(), columns=['Pair', 'Count'])
    pair_df['Skill A'] = pair_df['Pair'].apply(lambda x: x[0])
    pair_df['Skill B'] = pair_df['Pair'].apply(lambda x: x[1])
    
    # Pivot tablo oluştur (Heatmap için)
    heatmap_data = pair_df.pivot(index='Skill A', columns='Skill B', values='Count').fillna(0)
    
    fig = px.imshow(heatmap_data, 
                    title="Yetenek Birliktelik Matrisi (Hangi yetenekler beraber isteniyor?)",
                    labels=dict(x="Yetenek 2", y="Yetenek 1", color="Birlikte Görülme Sayısı"),
                    color_continuous_scale='Viridis')
    return fig

def plot_title_keywords(df_jobs):
    """İş unvanlarında en çok geçen kelimeler (Senior, Lead, vb.)"""
    if df_jobs.empty:
        return None
    
    all_titles = " ".join(df_jobs['name'].astype(str)).lower()
    
    # Gereksiz kelimeleri çıkaralım
    stop_words = set(['and', 'or', 'the', 'in', 'at', 'for', 'of', 'a', '-', 'to', 'with', '&', 'we', 'are'])
    words = [w for w in all_titles.split() if w not in stop_words and len(w) > 2]
    
    word_counts = Counter(words).most_common(15)
    df_words = pd.DataFrame(word_counts, columns=['Kelime', 'Frekans'])
    
    fig = px.bar(df_words, x='Frekans', y='Kelime', orientation='h',
                 title="İş Unvanlarında En Sık Geçen Terimler",
                 color='Frekans', color_continuous_scale='Blues')
    fig.update_layout(yaxis={'categoryorder':'total ascending'})
    return fig

# --- RECOMMENDER ---
@st.cache_resource
def init_recommender(json_path):
    if not json_path: return None
    try:
        rec = JobRecommender()
        rec.build_engine(json_path)
        return rec
    except Exception as e:
        return None

# --- ARAYÜZ BAŞLANGICI ---
st.title("IT İş İlanları Analiz Paneli")

df_trends = load_trend_data()
df_jobs, json_path = load_labeled_data()

if df_jobs.empty or df_trends.empty:
    st.error("Veri dosyaları eksik! Lütfen backend scriptlerini (app.py) çalıştırın.")
    st.stop()

# --- 2 SEKME ---
tab1, tab2 = st.tabs(["Pazar Analizi & Trendler", "İş Öneri Asistanı"])

# --- TAB 1: TÜM GRAFİKLER ---
with tab1:
    # Üst Bölüm: Çizgi Grafik ve Pasta Grafik
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Zaman İçinde Yetenek Popülaritesi")
        all_skills = df_trends['skill'].unique()
        top_5_skills = df_trends['skill'].value_counts().head(5).index.tolist()
        
        selected_skills = st.multiselect("Yetenek Seçin:", all_skills, default=top_5_skills)
        
        if selected_skills:
            filtered = df_trends[df_trends['skill'].isin(selected_skills)]
            daily_counts = filtered.groupby(['date', 'skill']).size().reset_index(name='count')
            fig_trend = px.line(daily_counts, x='date', y='count', color='skill', markers=True)
            st.plotly_chart(fig_trend, use_container_width=True)
        else:
            st.warning("Grafiği görmek için yetenek seçin.")

    with col2:
        st.subheader("Sektör Dağılımı (Topic Modeling)")
        if 'assigned_topic' in df_jobs.columns:
            counts = df_jobs['assigned_topic'].value_counts().reset_index()
            counts.columns = ['Topic', 'Count']
            fig_pie = px.pie(counts, values='Count', names='Topic', hole=0.4)
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("Kategori verisi bulunamadı.")

    # Alt Bölüm: 2 Sütuna Bölüyoruz
    st.divider()
    
    col_bottom_left, col_bottom_right = st.columns(2)
    
    # SOL TARAFA GRAFİĞİ KOYUYORUZ
    with col_bottom_left:
        st.subheader("Yetenek Ekosistemi")
        st.markdown("Hangi teknolojiler birbirini tamamlıyor?")
        
        fig_corr = plot_skill_correlation(df_trends)
        if fig_corr:
            st.plotly_chart(fig_corr, use_container_width=True)
        else:
            st.info("Yeterli korelasyon verisi oluşmadı.")
            
    # SAĞ TARAFI BOŞ BIRAKIYORUZ
    with col_bottom_right:
        st.write("") # Boşluk

# --- TAB 2: ÖNERİ SİSTEMİ ---
with tab2:
    st.header("Akıllı İş Öneri Asistanı")
    recommender_engine = init_recommender(json_path)

    if recommender_engine and not df_jobs.empty:
        job_titles = df_jobs['name'].tolist()
        selected_job_name = st.selectbox("Referans almak istediğiniz ilanı seçin:", job_titles)

        if st.button("Benzer İlanları Bul"):
            try:
                idx = df_jobs[df_jobs['name'] == selected_job_name].index[0]
                recs = recommender_engine.get_recommendations(idx)
                
                if not recs.empty:
                    st.success(f"'{selected_job_name}' ilanına en çok benzeyen 5 ilan:")
                    for i, row in recs.iterrows():
                        with st.expander(f"{row['name']} (Benzerlik: %{row['similarity_score']*100:.1f})"):
                            st.info(f"**Kategori:** {row.get('assigned_topic','-')}")
                            if 'company' in row:
                                st.write(f"**Şirket:** {row['company']}")
                            st.write(f"**Özet:** {row.get('cleaned_text', '')[:350]}...")
                else:
                    st.warning("Yeterli benzerlikte ilan bulunamadı.")
            except Exception as e:
                st.error(f"Hata oluştu: {e}")
    else:
        st.warning("Öneri motoru yüklenemedi. Lütfen veri setini kontrol edin.")