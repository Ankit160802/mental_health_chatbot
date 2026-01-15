import os
import json
import random
import numpy as np
import nltk
import pandas as pd
import ast
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import copy
from chromadb.utils import embedding_functions
from langchain.vectorstores.chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from llm import RefineAnswer


device="cuda" if torch.cuda.is_available() else "cpu"
class ChatbotModel(nn.Module):
    def __init__(self, input_size, output_size):
        super(ChatbotModel, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

    def __getstate__(self):
        # Return a dictionary of picklable attributes
        state = self.__dict__.copy()
        # Remove any non-picklable attributes (e.g., classmethod)
        if 'non_picklable_attr' in state:
            del state['non_picklable_attr']
        return state

    def __setstate__(self, state):
        # Restore the state and reinitialize non-picklable attributes
        self.__dict__.update(state)
        # Reinitialize non-picklable attributes if needed
        self.non_picklable_attr = classmethod(lambda cls: cls)


class ChatbotAssistant:
    def __init__(self, intents_path):
        self.model = None
        self.intents_path = intents_path

        self.documents = []
        self.vocabulary = []
        self.intents = []
        self.intents_responses = {}

        self.X = None
        self.y = None

    @staticmethod
    def tokenize_and_lemmatize(text):
        lemmatizer = nltk.WordNetLemmatizer()
        words = nltk.word_tokenize(text)
        words = [lemmatizer.lemmatize(word.lower()) for word in words]
        return words

    def bag_of_words(self, words):
        return [1 if word in words else 0 for word in self.vocabulary]

    def parse_intents(self):
        print("Parsing intents...\n")
        if os.path.exists(self.intents_path):
            df = pd.read_csv(self.intents_path)
            for _, row in df.iterrows():
                question = row['question']
                responses = ast.literal_eval(row['Responses'])  # Convert string to list

                # Assign a unique tag for each question
                tag = f"intent_{_}"

                if tag not in self.intents:
                    self.intents.append(tag)
                    self.intents_responses[tag] = responses

                # Tokenize and process the question
                question_words = self.tokenize_and_lemmatize(question)
                self.vocabulary.extend(question_words)
                self.documents.append((question_words, tag))

            self.vocabulary = sorted(set(self.vocabulary))

    def prepare_data(self):
        bags = []
        indices = []

        for document in self.documents:
            words = document[0]
            bag = self.bag_of_words(words)
            intent_index = self.intents.index(document[1])
            bags.append(bag)
            indices.append(intent_index)

        self.X = np.array(bags)
        self.y = np.array(indices)

    def train_model(self, batch_size, lr, epochs):
        X_tensor = torch.tensor(self.X, dtype=torch.float32).to(device)
        y_tensor = torch.tensor(self.y, dtype=torch.long).to(device)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model = ChatbotModel(self.X.shape[1], len(self.intents)).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)

        for epoch in tqdm(range(epochs)):
            running_loss = 0.0
            for batch_X, batch_Y in loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_Y)
                loss.backward()
                optimizer.step()
                running_loss += loss
            if(epoch%100==0):
                print(f"Epoch {epoch + 1}: loss: {running_loss / len(loader):.4f}")

    def load_model(self, model_path, dimensions_path):
        print("Loading model...")
        with open(dimensions_path, 'r') as f:
            dimensions = json.load(f)
        self.model = ChatbotModel(dimensions['input_size'], dimensions['output_size'])
        self.model.load_state_dict(torch.load(model_path))
        print("Model loaded successfully.")

    def process_message(self, input_message):
        words = self.tokenize_and_lemmatize(input_message)
        bag = self.bag_of_words(words)

        bag_tensor = torch.tensor([bag], dtype=torch.float32)
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(bag_tensor)

        predicted_class_index = torch.argmax(predictions, dim=1).item()
        predicted_intent = self.intents[predicted_class_index]

        if self.intents_responses[predicted_intent]:
            return random.choice(self.intents_responses[predicted_intent])
        else:
            return None



def get_embedding_function():
    embeddings = HuggingFaceEmbeddings()
    return embeddings

def get_refined_question(message,CHROMA_PATH):
    db = Chroma(
        persist_directory=CHROMA_PATH, 
        embedding_function=get_embedding_function()
    )
    results = db.similarity_search(message)
    results=results[0].page_content
    results=re.sub(r'^question:\s*', '', results)
    return results


if __name__ == '__main__':

    assistant = ChatbotAssistant('updated_combined.csv')
    assistant.parse_intents()
    assistant.load_model('chatbot_model.pth', 'dimensions.json')
    CHROMA_PATH="questiondb"
    while True:
        message = input('Enter your message:')
        message=message.lower()

        if message == '/quit':
            break

        message = re.sub(r'[^\w\s]', '', message)
        message=get_refined_question(message,CHROMA_PATH)
        message=assistant.process_message(message)
        
        print(message)
        print("\n\n")

            