class SimpleTokenizer:
    def __init__(self):
        self.vocab_size = 4
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"
        self.word_to_id = {
            self.pad_token: 0,
            self.unk_token: 1,
            self.bos_token: 2,
            self.eos_token: 3
        }
        self.id_to_word = {
            0: self.pad_token,
            1: self.unk_token,
            2: self.bos_token,
            3: self.eos_token
        }
        self.vocab = set()

    def build_vocab(self, texts: list[str]) -> None:
        """
        Builds the vocabulary in place.
        """
        for text in texts:
            tokens = text.split()
            self.vocab.update(tokens)
        self.vocab_list = sorted(self.vocab)
        for token in self.vocab_list:
            self.word_to_id[token] = self.vocab_size
            self.id_to_word[self.vocab_size] = token
            self.vocab_size += 1

    def encode(self, text: str) -> list[int]:
        """
        Returns token IDs for the input text.
        """
        tokens = text.split()
        return [self.word_to_id[token.lower()] if token.lower() in self.word_to_id else self.word_to_id[self.unk_token] for token in tokens]

    def decode(self, ids: list[int]) -> str:
        """
        Returns the decoded, space-separated text.
        """
        return " ".join([self.id_to_word[id]  if id in  self.id_to_word else self.id_to_word[self.word_to_id[self.unk_token]] for id in ids])
            