from ml.similarity import SimilarityChecker

checker = SimilarityChecker()

old_texts = [
    "This is my homework about economics",
    "I like math and computer science"
]

new_text = "This is my homework about economics and markets"

score = checker.check(new_text, old_texts)
print("Similarity:", score)
