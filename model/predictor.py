from transformers import GPT2Tokenizer, GPT2LMHeadModel
import torch

print("Loading GPT-2...")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")
model.eval()
print("GPT-2 Loaded Successfully")


def predict_next_word(input_text):
    print(f"Input received for prediction: {input_text}")
    if not input_text.strip():
        return "[No input]"

    inputs = tokenizer.encode(input_text, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(inputs, max_new_tokens=3, do_sample=True)

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Decoded output: {decoded}")

    new_word = decoded[len(input_text):].strip()
    print(f"Predicted next word: {new_word}")

    return new_word if new_word else "[unknown]"
