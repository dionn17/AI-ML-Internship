print("Chatbot: Hello! Type 'exit' to stop.")

while True:
    try:
        user = input("You: ").strip()

        if user.lower() == "exit":
            print("Chatbot: Goodbye!")
            break

        if not user:
            print("Chatbot: Please enter something.")
        elif "hello" in user.lower() or "hi" in user.lower():
            print("Chatbot: Hello! How are you?")
        elif "how are you" in user.lower():
            print("Chatbot: I'm doing great!")
        elif "name" in user.lower():
            print("Chatbot: I am a local chatbot.")
        elif "bye" in user.lower():
            print("Chatbot: You can type 'exit' to leave.")
        else:
            print("Chatbot: Sorry, I don't understand that.")

    except Exception as e:
        print("Chatbot: An error occurred. Please try again.")