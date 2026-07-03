class Memory:
    def __init__(self):
        self.history = []

    def add(self, user_input, response):
        self.history.append((user_input, response))

    def get_history(self):
        return self.history
