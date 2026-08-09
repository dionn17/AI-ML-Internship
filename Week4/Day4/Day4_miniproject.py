from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer('all-MiniLM-L6-v2')

print("TEXT SIMILARITY ANALYZER")

s1 = input("Enter first sentence: ")
s2 = input("Enter second sentence: ")

e1 = model.encode(s1)
e2 = model.encode(s2)

score = util.cos_sim(e1, e2).item()

print("\nSimilarity Score:", round(score, 4))

if score >= 0.7:
    print("Meaning: Highly Similar")
elif score >= 0.4:
    print("Meaning: Moderately Similar")
else:
    print("Meaning: Not Similar")