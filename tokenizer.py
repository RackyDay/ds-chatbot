import pickle

def get_pair_frequencies(corpus):

    frequencies = {}

    for i in range(len(corpus) - 1):
        pair = (corpus[i], corpus[i+1])
        
        if pair not in frequencies:
            frequencies[pair] = 1
        else:
            frequencies[pair] +=1
    
    return frequencies

def update_corpus(corpus, merges):
    new_corpus = []
    i = 0

    while i < len(corpus):
        if i < len(corpus) - 1 and (corpus[i], corpus[i+1]) in merges:
            new_corpus.append(merges[(corpus[i], corpus[i+1])])
            i +=2
        else:
            new_corpus.append(corpus[i])
            i +=1
    
    return new_corpus

def byte_pair_encode(training_text_filepath, vocab_size):

    vocabulary = set()
    corpus = []

    with open(training_text_filepath, "r", encoding="utf-8") as file:
        training_text = file.read()

    for code_point in training_text:
        vocabulary.add(code_point)
        corpus.append(code_point)
    
    merge_dict = {}
    merge_rules = []
    while len(vocabulary) <= vocab_size:

        frequencies = get_pair_frequencies(corpus)
        highest_frequency = max(frequencies, key=frequencies.get)

        new_token = highest_frequency[0] + highest_frequency[1]

        merge_dict[highest_frequency] = new_token
        merge_rules.append(((highest_frequency[0], highest_frequency[1]), new_token))

        vocabulary.add(new_token)
        
        corpus = update_corpus(corpus, merge_dict)
    
    vocabulary = sorted(vocabulary)
    
    token_to_id = {}
    id_to_token = {}

    for (i, token) in enumerate(vocabulary):
        token_to_id[token] = i
        id_to_token[i] = token
    
    return vocabulary, merge_rules, token_to_id, id_to_token

def decode(ids: list[int], id_to_token: dict):
    return "".join(id_to_token[id] for id in ids)

def apply_merge(corpus, pair, merged):
    new_corpus = []
    i = 0

    while i < len(corpus):
        if i < len(corpus) - 1 and (corpus[i], corpus[i + 1]) == pair:
            new_corpus.append(merged)
            i += 2
        else:
            new_corpus.append(corpus[i])
            i += 1

    return new_corpus

def encode(string, merge_rules, token_to_id):

    corpus = list(string)

    for pair, merged in merge_rules:
        corpus = apply_merge(corpus, pair, merged)
    
    return [token_to_id[token] for token in corpus]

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

vocab_size = 5000
training_filepath = "tokenizer_train.txt"

save_tokenizer(*byte_pair_encode(training_filepath, vocab_size))