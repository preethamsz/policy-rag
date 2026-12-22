from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

question = "Can I take a vacation?"
sentences = [
    "Employees receive flexible paid time off.",
    "Submit receipts to claim your expenses.",
]

question_vector = model.encode(question)
sentence_vectors = model.encode(sentences)

print("Numbers per sentence:", len(question_vector))
for sentence, vector in zip(sentences, sentence_vectors):
    score = util.cos_sim(question_vector, vector).item()
    print(round(score, 2), sentence)