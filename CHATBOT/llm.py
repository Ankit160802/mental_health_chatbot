import os
# from mistralai import Mistral
import nltk
nltk.download('punkt_tab')

# from google import genai

# client = genai.Client(api_key="AIzaSyDfr-6fEAouStvTRk6iEao9kwdKrU6GkPk")

# response = client.models.generate_content(
#     model="gemini-2.0-flash", contents="Explain how AI works in a few words"
# )

# api_key = "qiZYtoKJm47G7rjnjNlcFPV0532q2TER"
# model = "mistral-large-latest"

# client = Mistral(api_key=api_key)


# prompt_template = """
# You are a helpful assistant.refine the below sentence and make it possible and add if you want something to add.
# and do not add here's a refined version of the sentence  stuffs in reply

# Question: {question}

# Answer:
# """
# question="hello"
# populated_prompt = prompt_template.format(question=question)

# chat_response = client.chat.complete(
#     model= model,
#     messages = [
#         {
#             "role": "user",
#             "content": populated_prompt,
#         },
#     ]
# )


# print(chat_response.choices[0].message.content)


# def RefineAnswer(message):
   
#     prompt_template = """
#     You are a helpful assistant.refine the below sentence and make it possible and add if you want something to add.
#     and do not add here's a refined version of the sentence  stuffs in reply

#     Question: {question}

#     Answer:
#     """
#     question=message
#     populated_prompt = prompt_template.format(question=question)

#     chat_response = client.chat.complete(
#         model= model,
#         messages = [
#             {
#                 "role": "user",
#                 "content": populated_prompt,
#             },
#         ]
#     )
#     return chat_response.choices[0].message.content
  

# qiZYtoKJm47G7rjnjNlcFPV0532q2TER

def RefineAnswer(message):
   
    return message

# qiZYtoKJm47G7rjnjNlcFPV0532q2TER