from random import Random

class LinearEquation:

    def __init__(self, seed=5, size=10_000, min_val=-10, max_val=10):
        self.seed = seed
        self.size = size
        self.min_val = min_val
        self.max_val = max_val
    
    def __len__(self):
        return self.size

    def _generate(self, index):
        random = Random(self.seed + index)

        a = random.randint(self.min_val, self.max_val)
        while a == 0:
            a = random.randint(self.min_val, self.max_val)
        x = random.randint(self.min_val, self.max_val)
        y = random.randint(self.min_val, self.max_val)

        c = (a * x) + y

        if y > 0:
            question = f"{a}x + {y} = {c}"
            think = f"{question}\n{a}x = {c} - {y}\n{a}x = {c - y}\nx = {c - y} /  {a}\nx = {x}"
        else:
            question = f"{a}x - {abs(y)} = {c}"
            think = f"{question}\n{a}x = {c} + {abs(y)}\n{a}x = {c + abs(y)}\nx = {c + abs(y)} / {a}\nx = {x}"
        
        return {"question": "Find x.\n"+question, "answer": x, "think": think}

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self._generate(i) for i in range(*index.indices(self.size))]

        if not 0 <= index < self.size:
            raise IndexError("Index out of range")
        
        return self._generate(index)

    def __iter__(self):
        for i in range(self.size):
            yield self[i]