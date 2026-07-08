import regex
import heapq
import pickle
from collections import Counter

PAT = regex.compile(r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+")

class BPEToken:
    def __init__(self, value):
        self.value = value
        self.prev = None
        self.next = None
        self.alive = True

def byte_pair_encode(training_text_filepath, vocab_size):

    vocabulary = set()
    corpus = []

    with open(training_text_filepath, "r", encoding="utf-8") as file:
        training_text = file.read()
    
    chunks = PAT.findall(training_text)

    for chunk in chunks:
        corpus.append(list(chunk))
        for code_point in chunk:
            vocabulary.add(code_point)
    
    pair_count_heap, pair_counts, pair_positions = get_pair_counts(corpus)

    merge_rules = []
    while len(vocabulary) < vocab_size and pair_count_heap:

        neg_count, merge_pair = heapq.heappop(pair_count_heap)

        if pair_counts[merge_pair] !=-neg_count:
            continue
        
        new_token = merge_pair[0] + merge_pair[1]
        vocabulary.add(new_token)
        merge_rules.append(((merge_pair[0], merge_pair[1]), new_token))

        merge_positions = pair_positions[merge_pair]

        affected = set()

        for token in list(merge_positions):

            first = token
            second = token.next
            
            if (
                not first.alive
                or second is None
                or not second.alive
                or (first.value, second.value) != merge_pair
            ):
                continue

            before = first.prev
            after = second.next

            remove_pair_at(before, pair_counts, affected)
            remove_pair_at(first, pair_counts, affected)
            remove_pair_at(second, pair_counts, affected)

            new = BPEToken(first.value + second.value)
            new.prev = before
            new.next = after

            if before:
                before.next = new
            if after:
                after.prev = new

            first.alive = False
            second.alive = False

            add_pair_at(before, pair_positions, pair_counts, affected)
            add_pair_at(new, pair_positions, pair_counts, affected)
        
        for pair in affected:
            if pair_counts[pair] > 0:
                heapq.heappush(pair_count_heap, (-pair_counts[pair], pair))
    
    vocabulary = sorted(vocabulary)
    
    token_to_id = {}
    id_to_token = {}

    for (i, token) in enumerate(vocabulary):
        token_to_id[token] = i
        id_to_token[i] = token
    
    return vocabulary, merge_rules, token_to_id, id_to_token

def remove_pair_at(left: BPEToken, pair_counts, affected):
    if left is None or left.next is None:
        return
    
    pair = (left.value, left.next.value)
    pair_counts[pair] -=1
    affected.add(pair)

def add_pair_at(left: BPEToken, pair_positions, pair_counts, affected):
    if left is None or left.next is None:
        return
    
    pair = (left.value, left.next.value)
    if pair not in pair_positions:
        pair_positions[pair] = set()

    pair_positions[pair].add(left)
    pair_counts[pair] +=1
    affected.add(pair)

def get_pair_counts(corpus: list[list[str]]) -> tuple[list[tuple[str, str]], Counter[tuple], dict[tuple[str, str], set[BPEToken]]]:

    pair_counts = Counter()
    positions = {}

    for chunk in corpus:
        occurence = BPEToken(chunk[0])
        for i in range(len(chunk) - 1):

            pair = (chunk[i], chunk[i+1])

            next_occurence = BPEToken(chunk[i+1])

            next_occurence.prev = occurence
            occurence.next = next_occurence

            if pair not in positions:
                positions[pair] = set()
            positions[pair].add(occurence)

            occurence = next_occurence

            pair_counts[pair] +=1
    
    pair_count_heap = []
    for pair, count in pair_counts.items():
        pair_count_heap.append((-count, pair))
    
    heapq.heapify(pair_count_heap)
    
    return pair_count_heap, pair_counts, positions

def apply_merge(corpus, pair, merged):
    new_corpus = []

    for chunk in corpus:
        new_chunk = []
        c = 0
        while c < len(chunk):
            if c < len(chunk) - 1 and (chunk[c], chunk[c + 1]) == pair:
                new_chunk.append(merged)
                c += 2
            else:
                new_chunk.append(chunk[c])
                c += 1
        new_corpus.append(new_chunk)

    return new_corpus

def encode(string, merge_rules, token_to_id):

    chunks = PAT.findall(string)
    corpus = [list(chunk) for chunk in chunks]

    for pair, merged in merge_rules:
        corpus = apply_merge(corpus, pair, merged)

    tokens = [token for chunk in corpus for token in chunk]
    return [token_to_id[token] for token in tokens]

def decode(ids: list[int], id_to_token: dict):
    return "".join(id_to_token[id] for id in ids)

def save_tokenizer(vocabulary, merge_rules, token_to_id, id_to_token):

    tokenizer = {
        "vocabulary": vocabulary,
        "merge_rules": merge_rules,
        "token_to_id": token_to_id,
        "id_to_token": id_to_token
    }

    with open("tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)

def load_tokenizer(tokenizer_file):

    with open(tokenizer_file, "rb") as f:
        tokenizer = pickle.load(f)
    
    vocabulary = tokenizer["vocabulary"]
    merge_rules = tokenizer["merge_rules"]
    token_to_id = tokenizer["token_to_id"]
    id_to_token = tokenizer["id_to_token"]

    return vocabulary, merge_rules, token_to_id, id_to_token