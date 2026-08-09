from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer('all-MiniLM-L6-v2')

sentences = [
    "I love learning artificial intelligence.",
    "I enjoy studying machine learning.",
    "The weather is very pleasant today.",
    "I like playing football with my friends.",
    "Artificial intelligence is an interesting field."
]

embeddings = model.encode(sentences)

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        score = util.cos_sim(embeddings[i], embeddings[j])
        print(f"\nSentence {i+1}: {sentences[i]}")
        print(f"Sentence {j+1}: {sentences[j]}")
        print("Similarity:", round(score.item(), 4))