import spacy
import json
import pandas as pd
# from collections import Counter --> sayı tutmak yerine [Date, Skill] rows listesi oluşturucaz 
 
class SkillExtractor:
    # this class identifies skills in cleaned job descriptions
    def __init__(self): #Python'da Constructor (Yapıcı Metod) olarak bilinir.
        #load the model-  Ağır bir işlem olan NLP modelini hafızaya YÜKLÜYOR.
        self.nlp = spacy.load("en_core_web_sm")

        # Define the Knowledge Base-Arayacağımız yetenek listesini TANIMLIYOR.
        target_skills = [
            'python', 'java', 'sql', 'aws', 'docker', 'kubernetes', 'linux', 
            'html', 'css', 'react', 'angular', 'machine learning', 'data analysis',
            'javascript', 'go', 'c++', 'c#', 'azure', 'flask', 'django', 
            'terraform', 'jenkins', 'typescript' 
        ]

        patterns = [{"label": "SKILL", "pattern":skill} for skill in target_skills]

        # Put it 'before' NER so our explicit rules take priority over the AI's guesses
        # Modelin kurallarını (pipeline) AYARLIYOR.
        ruler = self.nlp.add_pipe("entity_ruler", before="ner")
        ruler.add_patterns(patterns)
    
        #__init__ sayesinde program başladığında model sadece 1 kez yüklenir ve self.nlp değişkenine atanır. 
        # Diğer metodlar (process_job gibi) bu hazır modeli kullanır.

    """def extract_and_count_skills(self, cleaned_file_path):
        # cleaned job file is downloaded 
        try:
            with open(cleaned_file_path, 'r', encoding='utf-8') as file:
                data = json.load(file)
        except FileNotFoundError:
            print(f"Error: The file '{cleaned_file_path}' was not found.")
            return

        skill_counter = Counter()
        print(f"Scanning {len(data)} jobs for skills...")
        

        for job in data:
            # Find matches in the Doc and add them to the doc.ents. 
            # Typically, this happens automatically after the component has been added to the pipeline using nlp.add_pipe
            text= job.get("cleaned_text")
            # Run the NLP model on the text. Bu bana text içindeki entityleri ve labellarını döner doc nesnesi şeklinde.
            doc = self.nlp(text)

            # Extract entities labeled as SKILL
            found_skills=[]
            for ent in doc.ents :
                # We only care if the label matches our custom "SKILL" tag.
                # doc nesnesinde model'i run ettiğimde oluşan entity ve label bilgileri var.
                # Bunları döngü ile gezip sadece SKILL label'ına sahip olanları alıyorum.
                if ent.label_ == "SKILL":
                    found_skills.append(ent.text)
            
            skill_counter.update(found_skills)
        
        
        print("\n--- JOB MARKET INSIGHTS ---")
        print("Top 5 Most In-Demand Skills:")

        for skill, count in skill_counter.most_common(5):
            print(f"{skill.upper()}: {count} mentions")
    """

    def process_job(self, cleaned_file_path):
        try:
            with open(cleaned_file_path, 'r', encoding='utf-8') as file:
                data = json.load(file)
        except FileNotFoundError:
            print(f"Error: The file '{cleaned_file_path}' was not found.")
            return

        print(f"Scanning {len(data)} jobs for skills...")

        #we will store every mention as a row: {Date, Skill, JobTitle}
        extracted_data= []
        jobs_with_skills = 0 # SAYAÇ
        total_jobs = len(data)

        for job in data:
            # her iş ilanı için date, title ve cleaned text alıyorum
            date = job.get("publication_date")
            title = job.get("name")
            text= job.get("cleaned_text")

            # Run the NLP model on the text. 
            doc = self.nlp(text)

            # Use a set to avoid counting "Python" multiple times in the same job description
            unique_skills = set()


            """
            In the context of the spaCy library, ent represents a single Named Entity found in your text.
            
            When you run doc = self.nlp(text), spaCy scans the text and looks for words or phrases that match specific patterns (like the skills you defined in target_skills).
            It stores these matches in doc.ents (a list of all entities found). The loop for ent in doc.ents: grabs them one by one.
            """
            for ent in doc.ents :
                # Each ent is a Span object (a slice of the document) that contains specific data about that match.
                if ent.label_ == "SKILL": # ent.text: The actual word found in the job description
                    unique_skills.add(ent.text) # ent.label_: The category assigned to that word.

            # SAYAÇ ARTIRMA
            if len(unique_skills) > 0:
                jobs_with_skills += 1
                
            # Add to our dataset
            for skill in unique_skills:
                extracted_data.append({
                    "date": date,
                    "skill": skill,
                    "job_title": title
                })

        # --- METRIC 4: COVERAGE HESAPLAMA ---
        coverage = (jobs_with_skills / total_jobs) * 100
        print(f"\n--- NER Performance Metrics ---")
        print(f"Extraction Coverage: {coverage:.2f}%")
        print("-------------------------------\n")

        # Convert to DataFrame for easier analysis 
        df = pd.DataFrame(extracted_data)

        # Clean up the Date format (Muse API returns ISO string, we want simple Date)
        # Handle cases where date might be missing
        if not df.empty and 'date' in df.columns:
            # Coerce errors allows it to skip bad date formats without crashing
            df['date'] = pd.to_datetime(df['date'], errors='coerce').dt.date 

        output_filename = "job_trend_data.csv"
        df.to_csv(output_filename, index=False)
        print(f"\nSuccess! Extracted {len(df)} data points to '{output_filename}'")
        print("Preview of your data:")
        print(df.head())


    def main(self, filename):
        # self.extract_and_count_skills(filename)
        self.process_job(filename)

if __name__ == "__main__":
    # UPDATE THIS with your actual cleaned filename
    extractor = SkillExtractor()
    extractor.main("../data/cleaned_jobs_2025-12-11_20-13-24.json")