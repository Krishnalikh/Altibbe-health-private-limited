from transformers import T5Tokenizer, T5ForConditionalGeneration

tokenizer = T5Tokenizer.from_pretrained("t5-small")
model = T5ForConditionalGeneration.from_pretrained("t5-small")

def generate_questions(description: str):
    input_text = f"generate questions: {description}"
    input_ids = tokenizer(input_text, return_tensors="pt").input_ids
    outputs = model.generate(input_ids, max_length=64, num_return_sequences=3)
    return [tokenizer.decode(output, skip_special_tokens=True) for output in outputs]
