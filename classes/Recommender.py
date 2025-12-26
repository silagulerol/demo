import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

class JobRecommender:
    def __init__(self):
        # Bu matrisleri hafızada tutacağız
        self.cosine_sim = None
        self.indices = None
        self.df = None

    def build_engine(self, json_file_path):
        print(f"Loading data from {json_file_path}...")
        
        # 1. Veriyi Yükle
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Pandas DataFrame'e çevir (İşlemleri kolaylaştırır)
        self.df = pd.DataFrame(data)
        
        # 2. "Soup" Oluştur (Başlık + Açıklama + Etiket)
        # Benzerliği sadece açıklamaya göre değil, başlığa ve atadığımız konuya (Topic) göre de bulsun.
        # fillna('') boş verileri boş string yapar, hata almayı önler.
        self.df['soup'] = (
            self.df['name'].fillna('') + " " + 
            self.df['assigned_topic'].fillna('') + " " + 
            self.df['cleaned_text'].fillna('')
        )
        
        print("Vectorizing data... (TF-IDF)")
        # 3. TF-IDF Vektörlerini Oluştur
        # stop_words='english' -> İngilizce dolgu kelimelerini (the, is, and) atar.
        tfidf = TfidfVectorizer(stop_words='english')
        
        # Metinleri sayılara çevir (Matrix: N jobs x M words)
        tfidf_matrix = tfidf.fit_transform(self.df['soup'])
        
        print("Calculating similarity matrix...")
        # 4. Benzerlik Matrisini Hesapla (Cosine Similarity)
        # linear_kernel, cosine_similarity ile aynı işi yapar ama TF-IDF için daha hızlıdır.
        self.cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
        
        # 5. İndeks Haritası Oluştur
        # İş başlığından o işin listedeki sırasını (index) bulmamızı sağlar.
        # Örnek: "Software Engineer" -> Index 5
        self.indices = pd.Series(self.df.index, index=self.df['name']).drop_duplicates()
        
        print("Engine built successfully!")

    def get_recommendations(self, title_or_index):
        # Eğer kullanıcı başlık (string) girdiyse, index'i bul
        if isinstance(title_or_index, str):
            if title_or_index not in self.indices:
                return f"Job title '{title_or_index}' not found."
            idx = self.indices[title_or_index]
            # Eğer aynı isimde birden fazla iş varsa ilkini al
            if isinstance(idx, pd.Series):
                idx = idx.iloc[0]
        else:
            # Kullanıcı direkt sayı (ID) girdiyse
            idx = title_or_index

        # 1. Bu işin benzerlik skorlarını al
        # (Bu dizi, bu işin diğer TÜM işlerle olan benzerlik skorudur)
        sim_scores = list(enumerate(self.cosine_sim[idx]))

        # 2. Skorlara göre sırala (En yüksekten en düşüğe)
        # x[1] skoru temsil eder. reverse=True büyükten küçüğe demektir.
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

        # 3. En iyi 5 taneyi al (0. kendisi olduğu için 1'den 6'ya kadar alıyoruz)
        sim_scores = sim_scores[1:6]

        # 4. Bu skorların hangi işlere ait olduğunu (indexlerini) al
        job_indices = [i[0] for i in sim_scores]

        # 5. Sonuçları döndür (Başlık, Şirket, Konu ve Skor)
        results = self.df.iloc[job_indices][['name',
                                             # 'company', 
                                             'assigned_topic']].copy()
        
        # Skorları da tabloya ekleyelim ki ne kadar benzediğini görelim
        scores = [i[1] for i in sim_scores]
        results['similarity_score'] = scores
        
        return results

if __name__ == "__main__":
    # Test Alanı
    recommender = JobRecommender()
    
    # En son oluşturduğun "labeled" dosyanı buraya gir
    # NOT: Tarih kısmını kendi dosya ismine göre güncellemeyi unutma!
    recommender.build_engine("../data/labeled_jobs_2025-12-26_16-27-00.json") 
    
    # Rastgele bir iş ID'si (örneğin 10. sıradaki iş) için öneri iste
    print("\n--- Recommendations for Job ID 10 ---")
    print(recommender.get_recommendations(10))