from typing import List
import json
import requests
import os

class DBpediaSpotlight:
    def __init__(self):
        self.base_api = 'https://api.dbpedia-spotlight.org/en/annotate'

    def __call__(self, query: str, confidence: float = 0.5, types: str = '') -> str:
        headers = {
            'Accept': 'application/json'
        }
        body = {
            'text': query,
            'confidence': confidence,
            'types': types
        }
        try:
            response = requests.get(
                self.base_api,
                params=body,
                headers=headers
                )
            if response.status_code == 200:
                print('Dbpedia response successful!')
                data = response.json()
                return data
            else:
                print('Error: ', response.text)
        except requests.exceptions.RequestException as e:
            print(f"Request failed: {e}")



