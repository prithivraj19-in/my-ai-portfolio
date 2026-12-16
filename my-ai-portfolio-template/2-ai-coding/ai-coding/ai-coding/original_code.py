
# GenAI Foundation

print("hello")

from transformers import pipeline

?pipeline

gen = pipeline("text-generation",
               model="gpt2")

