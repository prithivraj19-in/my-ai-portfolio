# 2-ai-coding
# AI Coding – Bug Identification and Resolution

## Project
Generative AI Foundation – GPT-2 Text Generation

## 1. Original Code
The original Google Colab notebook contained the following command:

`?pipeline`

## 2. Bug Identified
The `?pipeline` command is a Jupyter Notebook-specific help feature. It is not valid standard Python syntax and cannot be directly executed in a normal Python script.

## 3. AI-Assisted Debugging
I used an AI assistant to analyse the code and identify the compatibility issue.

**Prompt used:**

"Analyse my Hugging Face Transformers text-generation code. Identify syntax or compatibility errors and provide a corrected version suitable for execution as a Python script."

## 4. Solution
I replaced the notebook-specific `?pipeline` command with Python's built-in `help(pipeline)` function.

I also added a text-generation example using the GPT-2 model to test the pipeline.

## 5. Expected Result
- Python displays the greeting.
- Pipeline documentation can be accessed using `help()`.
- The GPT-2 model loads successfully.
- The model generates text based on the given prompt.

## 6. Learning Outcome
I learned the difference between Jupyter Notebook commands and standard Python syntax. I also gained experience using AI assistance to identify code compatibility issues and improve a Hugging Face Transformers text-generation program.Add your files here. Delete this note when you add your first file.
