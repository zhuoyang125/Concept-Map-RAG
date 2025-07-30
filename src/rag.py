from langchain.chat_models import init_chat_model
from llm import CustomLLM

llm = CustomLLM('phi4:14b-q8_0')
res = llm.invoke("why doesn't my girlfriend like me?")
print(res)
