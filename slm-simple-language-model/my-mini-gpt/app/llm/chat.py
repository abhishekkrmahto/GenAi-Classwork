import ollama

def generate_response(message):
    
    response = ollama.chat(
        model="qwen2.5:1.5b",
        messages=[
            {
                "role": "system",
                "content": "You are MiniGPT, a helpful AI assistant."
            },
            {
                "role": "user",
                "content": message
            }
        ]
    )
    
    
    return response['message']['content']

if __name__ == "__main__":
    while True:
        user_input = input("USER:")
        if user_input.lower() in ["exit", "quit"]:
            break
        if len(user_input.strip()) == 0:
            continue
        response = generate_response(user_input)
        print("MiniGPT:", response)