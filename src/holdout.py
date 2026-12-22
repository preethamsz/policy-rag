import json
from chunk import chunk_text, chunk_by_section
from evaluate import evaluate

with open("eval/holdout.json", encoding="utf-8") as file:
    questions = json.load(file)

evaluate(chunk_text, questions)
evaluate(chunk_by_section, questions)