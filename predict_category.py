
import pickle

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

while True:
    text = input("Unesi naziv proizvoda (ili 'exit'): ")
    if text.lower() == "exit":
        break
    print("Predložena kategorija:", model.predict([text])[0])
