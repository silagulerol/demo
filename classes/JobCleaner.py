import json
from bs4 import BeautifulSoup   
import os
from datetime import datetime

class JobCleaner:
    def clean_jobs_content(self, filename):
        try:
            with open(filename, 'r', encoding='utf-8') as file:
                data = json.load(file)
                # data is expected to be a list of job dictionaries
        except FileNotFoundError:
            print(f"Error: The file '{filename}' was not found.")
            return
        
        cleaned_data=[]
        title_blocklist = ["welding", "welder", "driver", "nurse"]
        print(f"Processing {len(data)} jobs...")

        for job in data:
            # Extract the 'contents' field which contains raw HTML
            raw_html = job.get('contents')
            title = job.get('name', 'Unknown')
            if any(bad_word in title.lower() for bad_word in title_blocklist):
                continue
            # Use BeautifulSoup to parse and clean HTML (creating soup object)
            soup = BeautifulSoup(raw_html, 'html.parser')

            # separator=' ' prevents "Java" and "Script" merging into "JavaScript"
            text_only= soup.get_text(separator=' ').lower()
            # Cleaning up extra whitespace (newlines, tabs converted to single spaces)
            text_only = " ".join(text_only.split())

            #Creating new schema with cleaned content
            cleaned_job={
                "id": job.get('id'),
                "name": job.get('name'),
                "cleaned_text": text_only,
                "publication_date": job.get('publication_date')
                # "raw_content": raw_html # Optional: Keep raw if you want to debug later
            }
            cleaned_data.append(cleaned_job)
        
        self.save_data(cleaned_data)

    def save_data(self, cleaned_data):
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"cleaned_jobs_{timestamp}.json"
        
        output_folder = "data"
        file_path= os.path.join(output_folder, filename)

        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(cleaned_data, f, indent=4, ensure_ascii=False)
        
        print(f"Success! Saved {len(cleaned_data)} cleaned jobs to {filename}")

    def main(self, filename):
        self.clean_jobs_content(filename)

if __name__ == "__main__":
    cleaner = JobCleaner() 
    cleaner.main('./data/jobs_2025-12-11_19-55-31.json')