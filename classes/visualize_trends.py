import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

class TrendVisualizer:
    def __init__(self, labeled_json_path):
        print(f"Loading data from {labeled_json_path}...")
        # 1. Veriyi Yükle
        with open(labeled_json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 2. Pandas DataFrame'e çevir
        self.df = pd.DataFrame(data)
        
        # 3. Tarih Formatını Düzelt
        # 'publication_date' sütununu bilgisayarın anlayacağı tarih formatına çeviriyoruz.
        # Hatalı tarih varsa 'coerce' ile NaT (Not a Time) yapar, hata vermez.
        if 'publication_date' in self.df.columns:
            self.df['publication_date'] = pd.to_datetime(self.df['publication_date'], errors='coerce')
        
        # Stil ayarları (Grafikler daha güzel görünsün)
        sns.set_theme(style="whitegrid")

    def plot_topic_distribution(self):
        """Hangi alanda ne kadar iş ilanı var?"""
        plt.figure(figsize=(12, 6))
        
        # Kategori sayılarını al
        topic_counts = self.df['assigned_topic'].value_counts()
        
        # Bar grafiği çiz
        sns.barplot(x=topic_counts.values, y=topic_counts.index, palette='viridis', hue=topic_counts.index, legend=False)
        
        plt.title('İş Piyasası Dağılımı (Kategorilere Göre)', fontsize=16)
        plt.xlabel('İlan Sayısı')
        plt.ylabel('Kategori')
        plt.tight_layout()
        plt.show()

    def plot_top_companies_by_topic(self, topic_name=None):
        """Belirli bir alanda veya genel olarak en çok işe alım yapan şirketler"""
        plt.figure(figsize=(12, 6))
        
        # Eğer bir konu seçildiyse (örn: 'Cybersecurity') sadece o veriyi filtrele
        if topic_name:
            data_to_plot = self.df[self.df['assigned_topic'] == topic_name]
            title = f"{topic_name} Alanında En Çok İşe Alım Yapan 10 Şirket"
        else:
            data_to_plot = self.df
            title = "Genel Olarak En Çok İşe Alım Yapan 10 Şirket"
            
        # Şirket isimlerini say ve ilk 10'u al
        # 'hiring' veya gizli şirketleri çıkarmak isteyebilirsin, şimdilik olduğu gibi alıyoruz.
        top_companies = data_to_plot['company'].value_counts().head(10)
        
        sns.barplot(x=top_companies.values, y=top_companies.index, palette='magma', hue=top_companies.index, legend=False)
        
        plt.title(title, fontsize=16)
        plt.xlabel('İlan Sayısı')
        plt.tight_layout()
        plt.show()

    def plot_timeline_trends(self):
        """Zaman içinde iş ilanlarının değişimi (Çizgi Grafik)"""
        if 'publication_date' not in self.df.columns:
            print("Hata: Tarih verisi bulunamadı.")
            return

        plt.figure(figsize=(14, 7))
        
        # Tarihleri 'Ay' veya 'Gün' bazında grupla (Burada gün bazlı yapıyoruz)
        # Önce 'Tarih' sütununu sadece gün olarak alalım
        self.df['date_only'] = self.df['publication_date'].dt.date
        
        # Her gün, her konu başlığından kaç ilan gelmiş?
        timeline_data = self.df.groupby(['date_only', 'assigned_topic']).size().unstack(fill_value=0)
        
        # Çok fazla veri varsa grafik karışabilir, son 30 günü veya tüm zamanı çizdirebilirsin.
        # Çizgi grafiği
        sns.lineplot(data=timeline_data, dashes=False, linewidth=2.5)
        
        plt.title('Zaman İçinde İş Trendleri', fontsize=16)
        plt.xlabel('Tarih')
        plt.ylabel('Günlük İlan Sayısı')
        plt.legend(title='Kategoriler', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    # --- AYARLAR ---
    # Buraya en son oluşturduğun labeled dosyasının tam adını yazmalısın.
    # Senin yüklediğin dosya ismini aşağıya yazdım:
    json_file = "../data/labeled_jobs_2025-12-25_15-30-41.json"
    
    # Görselleştiriciyi başlat
    viz = TrendVisualizer(json_file)
    
    print("1. Pasta/Bar Grafiği oluşturuluyor...")
    viz.plot_topic_distribution()
    
    print("2. Şirket Grafiği oluşturuluyor...")
    viz.plot_top_companies_by_topic() # İstersen içine ("Cybersecurity") yazabilirsin
    
    print("3. Zaman Çizelgesi oluşturuluyor...")
    viz.plot_timeline_trends()