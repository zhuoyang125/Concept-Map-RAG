import os
import requests
import json

class CustomLLM:
    def __init__(self, model_name):
        self.api_url = 'https://chat.ese.ic.ac.uk/api/chat/completions'
        self.model_name = model_name
        self.api_key = os.getenv('IMPERIAL_API_KEY')
    
    def __call__(self, prompt):
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.api_key}'
        }
        data = {
            'model': self.model_name,
            'messages': [{'role': 'user', 'content': prompt}],
        }
        response = requests.post(self.api_url, headers=headers, json=data, verify=False)
        if not response.ok:
            raise Exception(f"Error from LLM API: {response.status_code} - {response.text}")
        return response.json()['choices'][0]['message']['content']
    
    def call_json(self, prompt):
        response = self(prompt)
        try:
            left = response.find('{')
            right = response.find('}')
            if left != -1 and right != -1 and right > left:
                response = response[left:right+1]
                #print('JSON STRING: ', response)
                return json.loads(response)
            return None
        except Exception as e:
            return None


