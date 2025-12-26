import json
from sklearn.feature_extraction.text import CountVectorizer
from nltk.corpus import stopwords
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics import silhouette_score
import pandas as pd
from datetime import datetime  

class RoleGrouper:

    def __init__(self):
        self.custom_stopwords = [
           # --- STANDARD NOISE ---
            'experience', 'work', 'team', 'will', 'skills', 'years', 'job', 
            'company', 'knowledge', 'working', 'ability', 'requirements', 
            'degree', 'development', 'software', 'engineering', 'role',
            'support', 'business', 'environment', 'solutions', 'systems',
            'must', 'preferred', 'including', 'opportunity', 'services',
            'benefits', 'time', 'paid', 'join', 'help', 'people', 
            'employment', 'qualifications', 'position', 'required', 
            'employees', 'clients', 'based', 'hours', 'making', 'better',
            'world', 'strong', 'technical', 'help', 'build', 'new', 'great',
            'projects', 'technologies', 'technology', 'product', 'best',
            'across', 'every', 'global', 'management', 'teams',
            
            # --- NEW: REMOVE 'WITH', 'THIS' AND OTHER CONNECTORS ---
            'with', 'this', 'that', 'from', 'have', 'has', 'had', 
            'what', 'which', 'their', 'there', 'these', 'those',
            'about', 'into', 'over', 'after', 'other', 'more',
            'such', 'through', 'under', 'within', 'between',
            
            # --- HTML ARTIFACTS ---
            'div', 'span', 'br', 'class', 'href', 'width', 'height',
            
            # --- LEGAL / EQUAL OPPORTUNITY BOILERPLATE ---
            'gender', 'disability', 'status', 'sexual', 'orientation', 
            'veteran', 'equal', 'opportunity', 'employer', 'identity',
            'race', 'color', 'religion', 'national', 'origin', 'protected',
            'law', 'commission', 'action', 'affirmative', 'marital', 
            'regard', 'without', 'receive', 'consideration', 'qualified',
            'applicants', 'salary', 'compensation', 'pay', 'money', 'range',
            'benefits', 'offer', 'base', 'range', 'bonus', 'financial',

            # --- NEW "KILL LIST" (Based on your latest output) ---
            # These are the words making your topics muddy
            'data', 'process', 'customer', 'customers', 'application', 
            'applications', 'platform', 'program', 'programs', 'information',
            'ensure', 'make', 'well', 'within', 'various', 'include', 
            'related', 'please', 'may', 'part', 'future', 'year', 'history',
            'office', 'member', 'members', 'operations', 'collaboration',
            'communication', 'design', 'professional', 'service', 'learning',
            'training', 'apply', 'candidates', 'candidate'

            # --- NEW: FINAL COMPANY & HR REMOVAL ---
            'uber', 'meta', 'google', 'amazon', 'lyft', 'doordash', 'ibm',
            'northrop', 'grumman', 'celonis', 'cvs', 'covey', 'epam', 
            'kyndryl', 'walmart', 'uline', 'tiktok', 'simventions', 'cox', 
            'farmers', 'sap', 'aws', 'azure', # Keep AWS/Azure if you want to track cloud, remove if they overpower topics
            
            # HR Fluff
            'wellness', 'coverage', 'leave', 'medical', 'family', 'term', 
            'short', 'day', 'career', 'requests', 'staff', 'home', 
            'multi', 'plan', 'impact', 'level', 'using', 'provide', 
            'high', 'one', 'drive' # 'drive' is tricky (drive results vs driving car). Keep if analyzing drivers.

            # --- 5. MUĞLAK FİİLLER VE SIFATLAR ---
            'ensure', 'make', 'well', 'within', 'various', 'include', 
            'related', 'please', 'may', 'part', 'future', 'year', 'history',
            'office', 'member', 'members', 'operations', 'collaboration',
            'communication', 'design', 'professional', 'service', 'learning',
            'training', 'provide', 'using', 'high', 'one', 'two', 'plus',
            'creating', 'create', 'maintain', 'maintaining', 'perform',
            'performing', 'excellent', 'good', 'advanced', 'proficient',
            'understanding', 'familiarity', 'demonstrated', 'proven',
            'track', 'record', 'written', 'verbal', 'oral'
        ]
    

    def get_topic_names(self):
        return{
            0: "Healthcare & Strategy",
            1: "General Tech Hiring",  # This is my 'noise' topic
            2: "Network Infrastructure",
            3: "Cloud & QA Engineering",
            4: "Tech Consulting",
            5: "Systems Risk & Quality",
            6: "Gig Economy (Driver)",
            7: "Cybersecurity"
        }

    def discover_topics(self, json_file_path):
        # Data Preparation
        try: 
            with open(json_file_path, 'r', encoding='utf-8') as file:
                data = json.load(file)
        except FileNotFoundError:
            print(f"Error: The file '{json_file_path}' was not found.")
            return
        
        # job_texts list is your "Corpus."
        job_texts = []
        for job in data:
            text = job.get('cleaned_text', '')
            job_texts.append(text)
        
        #  The process of converting the text to numbers is known as feature extraction or feature encoding.
        nltk_stops = set(stopwords.words("english"))
        full_stop_words = list(nltk_stops.union(self.custom_stopwords))


        ##########   create this DTM matrix using the CountVectorizer ##########
        # 1. Sample Data (The "Corpus") we did it above: job_texts

        # 2. Create the Document-Term Matrix 
        # Initialize the Vectorizer
        # max_df=0.95 -> Ignore words that appear in more than 60% of jobs (too common)
        # min_df=2    -> Ignore words that appear in fewer than 10 jobs (too rare/typos)
        vectorizer= CountVectorizer(
                        stop_words=full_stop_words, 
                        max_df=0.60, 
                        min_df=10,
                        token_pattern=r'\b[a-zA-Z]{3,}\b' ,
                        ngram_range=(1, 2)
                    )
        dtm = vectorizer.fit_transform(job_texts)  #Text -> Numbers : Document-Term Matrix 

        # --- OPTIONAL: Visualizing  ---
        # Get the names of the columns (the words)
        feature_names = vectorizer.get_feature_names_out()
        
        # Create a DataFrame just to look at it (Don't feed this to LDA, feed 'dtm')
        df_dtm = pd.DataFrame(dtm.toarray(), columns=feature_names)
        
        print(f"DTM Created Successfully!")
        print(f"Matrix Shape: {dtm.shape} (Jobs, Unique Words)")
        print("\nPreview of the DTM (first 5 jobs, first 10 words):")
        print(df_dtm.iloc[:5, :10]) # Just showing a tiny slice

        print("Fitting LDA Model... (This might take a moment)")
        
        # Initialize LDA
        # n_components = Number of topics you want to find (start with 5 or 10)
        # random_state = 42 ensures you get the same result every time you run it
        lda_model = LatentDirichletAllocation(n_components=8, random_state=42)
        
        # Fit the model to your matrix
        lda_model.fit(dtm)
        
        print("LDA Model Fitted Successfully!")

        # --- (METRIC 1: PERPLEXITY) ---
        print("\n--- Model Evaluation Metrics ---")
        perplexity = lda_model.perplexity(dtm)
        print(f"Model Perplexity: {perplexity:.2f}")
        print("--------------------------------\n")

       # --- YENİ EKLENEN KISIM (METRIC 2: SILHOUETTE SCORE) ---
        # Bu işlem kümelerin ne kadar iyi ayrıldığını ölçer.
        # Not: Metin verisi olduğu için 'cosine' (açısal) uzaklık kullanıyoruz.
        print("Calculating Silhouette Score... (This measures cluster separation)")
        
        # Önce her işin hangi kümeye ait olduğunu bulalım
        topic_distribution = lda_model.transform(dtm)
        dominant_topic_labels = topic_distribution.argmax(axis=1)
        
        # Skoru hesapla (Bu işlem veri boyutuna göre 10-20 saniye sürebilir)
        # sample_size=1000 parametresi işlemi hızlandırmak için örneklem alır. 
        # Verin küçük olduğu için kaldırabilirsin ama garanti olsun diye bırakabiliriz.
        sil_score = silhouette_score(dtm, dominant_topic_labels, metric='cosine')
        print(f"Model Silhouette Score: {sil_score:.4f}")
        print("--------------------------------\n")

        # --- Display the Topics ---
        print("\nTop words per topic:")
        for index, topic in enumerate(lda_model.components_):
            print(f"\nTopic #{index + 1}:")

            # Get the indices of the top 15 words for this topic
            #  topic: sözlüğümüzün büyüklüğü uzunluğundadır ve her kelimenin bu konu için önem puanını tutar. Çoğu puan 0'a yakındır.
            # .argsort(): Bu fonksiyon değerleri küçükten büyüğe sıralar, ancak değerlerin kendisini değil, o değerlerin bulunduğu indeksleri (sıra numaralarını) döndürür.
            # [-15:]: argsort küçükten büyüğe (ascending) sıraladığı için, en düşük puanlar baştadır.
            #  Bize en yüksek puanlı kelimeler lazım olduğu için listenin sonundaki 15 elemanı alırız.
            top_indices = topic.argsort()[-15:]


            # Map indices back to words using feature_names
            top_words = [feature_names[i] for i in top_indices]
            print(top_words)

        return dtm, vectorizer, lda_model
    

    def label_and_save(self, dtm, lda_model, vectorizer, original_json_path):
        print("\n--- Assigning Labels to Jobs ---")

        # 1. Loading original data so I can attach labels to it
        with open(original_json_path, 'r', encoding='utf-8') as file:
            original_data = json.load(file)

        # 2. Get the probability matrix
        # This tells me: alınan job için her konu için olasılık (örneğin: Job #1 is 10% Topic 0, 80% Topic 7, 10% Topic 2...)
        topic_probabilities = lda_model.transform(dtm)

        # 3. Get Topic Names
        topic_names = self.get_topic_names()

        labeled_data = []

        # 4. Loop through every job and assign the "Winning" topic
        for i, job in enumerate(original_data):
            # Get the probabilities for this specific job
            probs = topic_probabilities[i]
            
            # Find the index of the highest probability (e.g., 7)
            top_topic_index = probs.argmax()
            
            # Get the confidence score (e.g., 0.85)
            confidence = float(probs[top_topic_index])
            
            # Get the human-readable name
            topic_label = topic_names.get(top_topic_index, "Unknown")
            
            # Add these new fields to the job object
            job['assigned_topic'] = topic_label
            job['topic_confidence'] = confidence
            
            labeled_data.append(job)

        # 5. Save the new "Smart" JSON
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_filename = f"../data/labeled_jobs_{timestamp}.json"
        
        with open(output_filename, 'w', encoding='utf-8') as f:
            json.dump(labeled_data, f, indent=4)
            
        print(f"Success! Labeled data saved to '{output_filename}'")
        print(f"Success! Labeled data saved to '{output_filename}'")
        
        # --- METRIC 3: CONFIDENCE SCORE ---
        total_confidence = sum(job['topic_confidence'] for job in labeled_data)
        avg_confidence = total_confidence / len(labeled_data)
        print(f"\n--- Model Confidence Metric ---")
        print(f"Average Topic Assignment Confidence: {avg_confidence:.4f}")
        print("-------------------------------\n")
        
        # Print a quick summary of counts
        df = pd.DataFrame(labeled_data)
        print("\nJob Counts per Topic:")
        print(df['assigned_topic'].value_counts())



    def main(self, filename):
        # self.discover_topics(filename)

        dtm, vectorizer, lda_model = self.discover_topics(filename)
        
        # 2. Label and Save
        self.label_and_save(dtm, lda_model, vectorizer, filename)

if __name__ == "__main__":
    # UPDATE THIS with your actual cleaned filename
    grouper = RoleGrouper()
    grouper.main("../data/cleaned_jobs_2025-12-11_20-13-24.json")
