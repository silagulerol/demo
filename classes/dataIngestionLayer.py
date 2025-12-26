import requests
import json 
import time
import os
from datetime import datetime 
       
class JobIngestor:
    # Logic to fetch job data from an API or database 

    def fetch_jobs(self, page_limit=80):
        all_jobs = []
        url = f"https://www.themuse.com/api/public/jobs"
        
        for page in range(1, page_limit + 1):
            params ={
                    "page": page,
                    "category": ["Computer and IT", "Data and Analytics", "IT","Software Engineer","Software Engineering","Data Science"]
                }   
            
            try:
                response= requests.get(url, params=params)
                if response.status_code == 200:
                    # APIs return data as a text string formatted as JSON. .json() converts that string into a usable Python dictionary.
                    data = response.json()
                    # Safe Access: Instead of using data['results'], it uses data.get('results', []).
                    # If the API changes its format and the key 'results' disappears, data['results'] would crash the program with a KeyError.
                    # data.get() is safer; if 'results' isn't found, it simply returns an empty list [].
                    # Return: It sends the list of jobs back.
                    jobs = data.get('results', [])
                    all_jobs.extend(jobs)
                else:
                    # In data engineering, we usually prefer "Best Effort."
                    # If one page fails, print the error, but continue the loop so we keep what we successfully gathered.
                    print(f"Warning: Page {page} failed with status {response.status_code}")
                    continue
                time.sleep(1)
            except requests.exceptions.RequestException as e:
                print('Error:', e)
                return None
        return all_jobs
    
    
    def main(self, pages=80):
        jobs = self.fetch_jobs(page_limit=pages)
        if jobs is None:
            print("No data retrieved.")
            return
        
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"jobs_{timestamp}.json"

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data_dir = os.path.join(base_dir, 'data')
        
        # Eğer data klasörü yoksa oluştur
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
            
        filepath = os.path.join(data_dir, filename)

        with open(filepath, "w") as out_file:
            json.dump(jobs, out_file, indent=6)

        print(f"File saved: {filepath}")

        return filepath
if __name__ == "__main__":
    JobIngestor().main()