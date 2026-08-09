memory = []

print("Chatbot: Hello! I can remember our conversation.")
print("Chatbot: Type 'exit' to stop.")

while True:
    try:
        user = input("You: ").strip()

        if user.lower() == "exit":
            print("Chatbot: Goodbye!")
            break

        if not user:
            print("Chatbot: Please enter a message.")
            continue

        memory.append(user)

        if "hello" in user.lower() or "hi" in user.lower():
            response = "Hello! How are you?"
        elif "how are you" in user.lower():
            response = "I'm doing great!"
        elif "what did i say" in user.lower():
            response = "You said: " + ", ".join(memory[:-1])
        elif "name" in user.lower():
            response = "I am a local chatbot."
        else:
            response = "I remember that you said: " + user

        print("Chatbot:", response)

    except Exception:
        print("Chatbot: Something went wrong. Please try again.")