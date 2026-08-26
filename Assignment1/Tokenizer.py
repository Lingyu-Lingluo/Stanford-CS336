import pickle
import regex as re
class tokenizer():
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens if special_tokens is not None else []
        max_id = max(self.vocab.keys())
        for st in self.special_tokens:
            st_bytes = st.encode('utf-8')
            if st_bytes not in self.vocab.values():
                max_id += 1
                self.vocab[max_id] = st_bytes

        # Cache encode_vocab and merges ranks for fast encoding
        self.encode_vocab = {bt: tk for tk, bt in self.vocab.items()}
        self.merges_dict = {pair: i for i, pair in enumerate(self.merges)}


    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        with open(vocab_filepath, 'rb') as f: 
            vocab = pickle.load(f)
        with open(merges_filepath, 'rb') as f: 
            merges = pickle.load(f)
        return cls(vocab, merges, special_tokens)
    
    def encode(self, text: str):
        if self.special_tokens:
            special_pattern = '|'.join(re.escape(s) for s in self.special_tokens)
            text_parts = re.split(f'({special_pattern})', text)
        else:
            text_parts = [text]

        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    
        token_list = []
        for part in text_parts:
            # Handle empty parts resulting from re.split
            if not part:
                continue

            if part in self.special_tokens:
                token_bytes = part.encode('utf-8')
                token_list.append(self.encode_vocab[token_bytes])
                continue
            
            for match in re.finditer(PAT, part):
                pretoken = match.group()
                pretoken_bytes = pretoken.encode('utf-8')
                byte_list = [bytes([b]) for b in pretoken_bytes]
                
                while len(byte_list) >= 2:
                    # Find all adjacent pairs
                    pairs = [(byte_list[i], byte_list[i+1]) for i in range(len(byte_list)-1)]
                    # Find the pair that was merged earliest during training
                    min_pair = min(pairs, key=lambda p: self.merges_dict.get(p, float('inf')))
                    
                    # If none of the pairs exist in our merges, we are done merging
                    if min_pair not in self.merges_dict:
                        break
                    
                    new_list = []
                    i = 0
                    while i < len(byte_list):
                        if i < len(byte_list) - 1 and byte_list[i] == min_pair[0] and byte_list[i+1] == min_pair[1]:
                            new_list.append(min_pair[0] + min_pair[1])
                            i += 2
                        else:
                            new_list.append(byte_list[i])
                            i += 1
                    byte_list = new_list

                for token_bytes in byte_list:
                    token_list.append(self.encode_vocab[token_bytes])
        return token_list
    
    def encode_iterable(self, iterable):
        for text in iterable:
            encoded_text = self.encode(text)
            yield from encoded_text

    def decode(self, ids):
        byte_list = []
        for token in ids:
            word = self.vocab[token]
            byte_list.append(word)

        return b''.join(byte_list).decode('utf-8', errors='replace')


        
