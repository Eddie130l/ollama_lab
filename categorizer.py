import ollama
import os

model = "gemma3:12b"

#paths to input and output files
input_file = r"C:\Users\user\Desktop\ollama_lab\grocery_list.txt"
output_file = r"C:\Users\user\Desktop\ollama_lab\grocery_list_categorizer.txt"

#check if the input file exists
if not os.path.exists(input_file):
    print(f"Input file '{input_file}' not found.")
    exit(1)

#read the uncategorized grocery items from the input file
with open(input_file, "r") as f:
    items = f.read().strip()

#prepare the prompt for the model
prompt = f"""
you are an assistant that categorizes and sorts grocery items.

here is a list of grocery items:

{items}

please:

1. categorize these items into appropriate categories such as produce, dairy, meat, bakery, beverage, etc.
2. sort the items alphabetically within each category.
3. present the categorized list in a clear and organized manner, using bullet points or numbering.

"""

#send the prompt and get the response
try:
    response = ollama.generate(model=model, prompt=prompt)
    generated_text = response.get("response", "")
    print("=====CATEGORIZED LIST:=====")
    print(generated_text)

    #write the categorized list to the output file
    with open(output_file, "w") as f:
        f.write(generated_text.strip())

    print(f"categorized grocery list has been saved to '{output_file}'.")
except Exception as e:
    print("an error occurred:", str(e))