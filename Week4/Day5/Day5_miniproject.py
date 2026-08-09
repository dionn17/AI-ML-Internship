def assistant(question):
    q = question.lower()

    if "python" in q:
        return "Python is a high-level, interpreted programming language."

    elif "sql" in q:
        return "SQL is used to store, manage and retrieve data from databases."

    elif "c#" in q or "c sharp" in q:
        return "C# is a programming language developed by Microsoft."

    elif "loop" in q:
        return "A loop is used to repeat a block of code. Common loops are for and while."

    elif "variable" in q:
        return "A variable is used to store data in a program."

    elif "debug" in q or "error" in q:
        return "Debugging is the process of finding and fixing errors in a program."

    elif "function" in q:
        return "A function is a reusable block of code designed to perform a specific task."

    elif "if" in q:
        return "An if statement is used to execute code when a condition is true."

    else:
        return "Sorry, I can only answer basic Python, SQL, C#, programming concepts and debugging questions."


print("AI Programming Assistant v1")
print("Type 'exit' to stop.")

while True:
    question = input("\nYou: ")

    if question.lower() == "exit":
        print("Assistant: Goodbye!")
        break

    print("Assistant:", assistant(question))