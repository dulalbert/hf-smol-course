from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM3-3B")

messages = [
    {"role": "system", "content": "/nothink"}
    {"role": "user", "content": "Hi there!"},
    {"role": "assistant", "content": "Nice to meet you!"},
    {"role": "user", "content":  "Can I ask a question?"},
]

# Without generation prompt - for completed conversations
formatted_without = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=False
)

print("Without generation prompt:")
print(formatted_without)
print("\n" + "=" * 50 + "\n")

# With generation prompt - for inference
formatted_with = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)

print("With generation prompt:")
print(formatted_with)
