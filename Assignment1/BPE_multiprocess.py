import regex as re
import os
import pickle
import heapq
from collections import defaultdict
from resources.pretokenization import find_chunk_boundaries
from multiprocessing import Pool
from functools import partial


class _HeapItem:
    #Lazy-heap entry. heapq pops the "smallest", so __lt__ is defined so that the
    #best pair (highest freq, then lexicographically larger bytes) compares as smallest.
    __slots__ = ('freq', 'b0', 'b1', 'pair')

    def __init__(self, freq, b0, b1, pair):
        self.freq = freq
        self.b0 = b0
        self.b1 = b1
        self.pair = pair

    def __lt__(self, other):
        if self.freq != other.freq:
            return self.freq > other.freq
        if self.b0 != other.b0:
            return self.b0 > other.b0
        return self.b1 > other.b1


def _index_add(word, freq, stats, pair_to_words, heap, vocab):
    #Add a word's contribution to stats / inverted index / heap.
    for i in range(len(word) - 1):
        pair = (word[i], word[i + 1])
        stats[pair] += freq
        pair_to_words[pair].add(word)
        heapq.heappush(heap, _HeapItem(stats[pair], vocab[pair[0]], vocab[pair[1]], pair))


def _index_remove(word, freq, stats, pair_to_words, heap, vocab):
    #Remove a word's contribution from stats / inverted index / heap.
    for i in range(len(word) - 1):
        pair = (word[i], word[i + 1])
        if pair not in stats:
            continue
        stats[pair] -= freq
        words = pair_to_words.get(pair)
        if words is not None:
            words.discard(word)
        if stats[pair] <= 0:
            stats.pop(pair, None)
            pair_to_words.pop(pair, None)
        else:
            heapq.heappush(heap, _HeapItem(stats[pair], vocab[pair[0]], vocab[pair[1]], pair))


def get_words_freqs(text, special_tokens):
    #return a dict that contains frequency of words(bytes form)
    special_pattern = '|'.join(re.escape(s) for s in special_tokens)#re.escape('<|start|>') = '\<\|start\|\>'
    text_parts = re.split(f'({special_pattern})', text)

    word_freqs = defaultdict(int)
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    for part in text_parts:
        if part in special_tokens:
            continue
        for match in re.finditer(PAT, part):
            word = match.group()
            word_bytes = tuple(word.encode('utf-8'))
            word_freqs[word_bytes] += 1

    return word_freqs


def divide_into_chunks(f, num_processes, special_token):
    boundaries = find_chunk_boundaries(f, num_processes, special_token.encode('utf-8'))
    chunk_list = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        chunk_list.append(chunk)
    return chunk_list


def train_BPE(input_path: str, vocab_size: int, special_tokens: list[str]):
    vocab = {i: bytes([i]) for i in range(256)}
    for i, token_str in enumerate(special_tokens):
        vocab[256+i] = token_str.encode('utf-8')

    #Small files: spawning a process Pool (each worker re-imports heavy modules) costs
    #more than it saves, so tokenize in-process. Large files: use multiprocessing.
    file_size = os.path.getsize(input_path)
    if file_size < 5_000_000:
        num_processes = 1
    else:
        num_processes = min(128, os.cpu_count() or 1)

    with open(input_path, 'rb') as f:
        chunk_list = divide_into_chunks(f, num_processes, special_tokens[0])

    if num_processes == 1:
        words_freq_list = [get_words_freqs(chunk, special_tokens) for chunk in chunk_list]
    else:
        with Pool(processes=num_processes) as pool:
            workers_function = partial(get_words_freqs, special_tokens=special_tokens)
            words_freq_list = pool.map(workers_function, chunk_list)
    words_freq = defaultdict(int)
    for sub_dict in words_freq_list:
        for word, count in sub_dict.items():
            words_freq[word] += count

    #Build pair statistics, inverted index (pair -> words containing it), and the heap once.
    stats = defaultdict(int)
    pair_to_words = defaultdict(set)
    for word, freq in words_freq.items():
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            stats[pair] += freq
            pair_to_words[pair].add(word)

    heap = [_HeapItem(freq, vocab[pair[0]], vocab[pair[1]], pair) for pair, freq in stats.items()]
    heapq.heapify(heap)

    merges = []
    num_merges = vocab_size - len(vocab)
    for i in range(num_merges):
        #Pop the best still-valid pair (skip stale heap entries).
        pair = None
        while heap:
            item = heapq.heappop(heap)
            if item.freq > 0 and stats.get(item.pair, 0) == item.freq:
                pair = item.pair
                break
        if pair is None:
            break

        new_token_id = 256 + len(special_tokens) + i
        merges.append(pair)
        vocab[new_token_id] = vocab[pair[0]] + vocab[pair[1]]

        #Only touch the words that actually contain this pair.
        affected = list(pair_to_words.get(pair, ()))
        for word in affected:
            freq = words_freq.get(word)
            if freq is None:
                continue
            _index_remove(word, freq, stats, pair_to_words, heap, vocab)

            new_word_list = []
            j = 0
            while j < len(word):
                if j < len(word) - 1 and (word[j], word[j+1]) == pair:
                    new_word_list.append(new_token_id)
                    j += 2
                else:
                    new_word_list.append(word[j])
                    j += 1
            new_word = tuple(new_word_list)

            del words_freq[word]
            words_freq[new_word] = freq
            _index_add(new_word, freq, stats, pair_to_words, heap, vocab)

    merges_record = [(vocab[s[0]], vocab[s[1]]) for s in merges]#turn the list[tuple[int, int]] to list[tuple[bytes, bytes]]
    return vocab, merges_record


if __name__ == '__main__':
    vocab, merges = train_BPE('resources/TinyStories_train.txt', 10000, ['<|endoftext|>'])

    with open('vocab.pkl', 'wb') as f:
        pickle.dump(vocab, f)
    with open('merges.pkl', 'wb') as f:
        pickle.dump(merges, f)
