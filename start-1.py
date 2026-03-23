import json
import requests

url = "http://localhost:11434/api/generate"

data = {
    "model": "gemma3:12b",
    "prompt": "tell me a short story and make it funny"


}

response = requests.post(url, json = data, stream = True)

#check the response status
if response.status_code == 200:
    print("Generate Text:", end=" ", flush = True)
    #Iterate over the streaming response
    for line in response.iter_lines():
        if line:
            #Decode the line and parse the JSON
            decode_line = line.decode("utf-8")
            result = json.loads(decode_line)
            #Get the text from the response
            generate_text = result.get("response", "")
            print(generate_text, end="", flush=True)
else:
    print("Error", response.status_code, response.text)