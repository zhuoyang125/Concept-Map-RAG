import os
import requests
import json
import dspy
from typing import Optional, List
from pydantic import Field
from langchain_core.language_models.llms import LLM

class BaseCustomLLM:
    """Base class with shared functionality for both LangChain and DSPy LLMs"""
    
    def __init__(self, model_name: str, api_url: str = 'https://chat.ese.ic.ac.uk/api/chat/completions'):
        self.model_name = model_name
        self.api_url = api_url
        self.api_key = os.getenv('IMPERIAL_API_KEY')
        
        if not self.api_key:
            raise ValueError("IMPERIAL_API_KEY environment variable not set")
    
    def _make_api_request(self, prompt: str) -> str:
        """Make the actual API request"""
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.api_key}'
        }
        data = {
            'model': self.model_name,
            'messages': [{'role': 'user', 'content': prompt}]
        }
        
        response = requests.post(self.api_url, headers=headers, json=data, verify=False)
        
        if not response.ok:
            raise Exception(f"API Error: {response.status_code} - {response.text}")
        
        return response.json()['choices'][0]['message']['content']


class LangchainLM(LLM, BaseCustomLLM):
    """Custom LangChain LLM for OpenWebUI"""
    
    api_url: str = Field(default='https://chat.ese.ic.ac.uk/api/chat/completions')
    model_name: str
    api_key: str = Field(default_factory=lambda: os.getenv('IMPERIAL_API_KEY'))

    def __init__(self, model_name: str, **kwargs):
        # Initialize LangChain LLM
        super(LLM, self).__init__(model_name=model_name, **kwargs)
        # Initialize our base class
        BaseCustomLLM.__init__(self, model_name, self.api_url)

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        """LangChain's required method"""
        return self._make_api_request(prompt)

    @property
    def _llm_type(self) -> str:
        """LangChain's required property"""
        return 'custom_openwebui'
    
    def __call__(self, prompt: str) -> str:
        """Direct call method"""
        return self._make_api_request(prompt)
    
    def call_json(self, prompt: str) -> Optional[dict]:
        """Extract JSON from response"""
        response = self(prompt)
        try:
            # Find first complete JSON object
            left = response.find('{')
            right = response.rfind('}')  # Use rfind for last occurrence
            
            if left != -1 and right != -1 and right > left:
                json_str = response[left:right+1]
                return json.loads(json_str)
            return None
        except (json.JSONDecodeError, Exception):
            return None


class DspyLM(dspy.LM, BaseCustomLLM):
    """Custom DSPy LM for OpenWebUI"""
    
    def __init__(self, model_name: str):
        # Initialize DSPy LM
        dspy.LM.__init__(self, model=model_name)
        # Initialize our base class
        BaseCustomLLM.__init__(self, model_name)
    
    def __call__(self, prompt=None, messages=None, **kwargs) -> List[str]:
        """DSPy's required method"""
        final_prompt = self._extract_prompt(prompt, messages)
        response = self._make_api_request(final_prompt)
        return [response]
    
    def _extract_prompt(self, prompt, messages) -> str:
        """Extract prompt from DSPy's various input formats"""
        if messages is not None:
            if isinstance(messages, str):
                return messages
            elif isinstance(messages, list) and messages:
                if isinstance(messages[-1], dict):
                    return messages[-1].get('content', str(messages[-1]))
                else:
                    return str(messages[-1])
            else:
                return str(messages)
        
        return str(prompt) if prompt is not None else ""
