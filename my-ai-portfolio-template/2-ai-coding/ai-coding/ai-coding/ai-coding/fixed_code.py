
# GenAI Foundation - Corrected Code

print("Hello")

from transformers import pipeline

# Display pipeline documentation
help(pipeline)

# Create a text-generation pipeline
gen = pipeline(
    "text-generation",
    model="gpt2"
)

# Generate sample text
result = gen(
    "Artificial Intelligence is",
    max_length=50,
    num_return_sequences=1
)

print(result[0]["generated_text"])
