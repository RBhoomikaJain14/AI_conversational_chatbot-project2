import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class KnowledgeEngine:

    def __init__(self, filepath):

        # Load dataset
        self.data = pd.read_csv(filepath)

        # Load embedding model
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        # Use instruction column as questions
        self.questions = self.data["instruction"].astype(str).tolist()

        # Convert questions into embeddings
        self.embeddings = self.model.encode(self.questions)

    def get_answer(self, query):

        query_embedding = self.model.encode([query])

        similarity = cosine_similarity(query_embedding, self.embeddings)

        index = similarity.argmax()

        confidence = similarity[0][index]

        # Confidence filtering
        if confidence < 0.4:
            return "I'm not confident about that question. Please contact customer support."

        return self.data.iloc[index]["response"]