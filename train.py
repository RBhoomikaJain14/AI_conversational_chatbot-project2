from chatbot.intent_classifier import intent_classifier

clf = intent_classifier()
clf.train("data/intents.json")

print("Model trained successfully!")
