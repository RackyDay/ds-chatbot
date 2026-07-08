import pickle
import regex

PAT = regex.compile(r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+")

def get_pair_frequencies(corpus):

    frequencies = {}

    for chunk in corpus:
        for i in range(len(chunk) - 1):

            pair = (chunk[i], chunk[i+1])

            if pair not in frequencies:
                frequencies[pair] = 1
            else:
                frequencies[pair] +=1
    
    return frequencies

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

    merge_rules = []
    while len(vocabulary) < vocab_size:

        frequencies = get_pair_frequencies(corpus)
        highest_frequency = max(frequencies, key=frequencies.get)

        new_token = highest_frequency[0] + highest_frequency[1]
        merge_rules.append(((highest_frequency[0], highest_frequency[1]), new_token))

        vocabulary.add(new_token)
        print(f"new token minted: {new_token}")

        corpus = apply_merge(corpus, highest_frequency, new_token)
    
    vocabulary = sorted(vocabulary)
    
    token_to_id = {}
    id_to_token = {}

    for (i, token) in enumerate(vocabulary):
        token_to_id[token] = i
        id_to_token[i] = token
    
    return vocabulary, merge_rules, token_to_id, id_to_token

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

save_tokenizer(*byte_pair_encode("data/tokenizer_corpus.txt", 5000))

v, m, t, ind = load_tokenizer("tokenizer.pkl")
test = encode("This is a test string for encoding on a much larger sample size of project gutenberg books. I'd be interested to see how it tokenizes this and if it leads to noticeably improved performance over the previous version trained only on alice in wonderland. My name is Remy and I am an absolute CHUD yet I somehow have a beautiful beautiful girlfriend!!!!", m, t)
print(test)

test_list = []

for id in test:
    test_list.append(ind[id])

print(test_list)