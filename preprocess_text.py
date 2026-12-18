import html
import unicodedata
import numpy as np


class PreprocessText:
    def __init__(self, merges):
        """Provided: the original 49,408-token OpenCLIP byte-level BPE vocabulary."""
        values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        codes = values.copy()
        extra = 0
        for byte in range(256):
            if byte not in values:
                values.append(byte)
                codes.append(256 + extra)
                extra += 1
        self.byte_encoder = dict(zip(values, map(chr, codes)))
        merges = [tuple(pair) for pair in merges]
        vocab = list(self.byte_encoder.values())
        vocab += [value + '</w>' for value in vocab]
        vocab += [''.join(pair) for pair in merges]
        vocab += ['<start_of_text>', '<end_of_text>']
        self.vocab = dict(zip(vocab, range(len(vocab))))
        self.ranks = dict(zip(merges, range(len(merges))))
        self.cache = {'<start_of_text>': '<start_of_text>', '<end_of_text>': '<end_of_text>'}

    def clean(self, text):
        """Provided: normalize ordinary Unicode, HTML, curly quotes and ligatures."""
        text = html.unescape(html.unescape(text))
        c1 = {code: bytes([code]).decode('cp1252', errors='ignore') for code in range(128, 160)}
        text = text.translate(c1)
        quotes = str.maketrans({c: "'" for c in '\u2018\u2019\u201a\u201b'})
        text = text.translate(quotes).translate(str.maketrans({c: '"' for c in '\u201c\u201d\u201e\u201f'}))
        ligatures = {'\ufb00': 'ff', '\ufb01': 'fi', '\ufb02': 'fl', '\ufb03': 'ffi',
                     '\ufb04': 'ffl', '\ufb05': 'st', '\ufb06': 'st'}
        text = text.translate(str.maketrans(ligatures))
        text = ''.join(unicodedata.normalize('NFKC', c) if 0xFF00 <= ord(c) <= 0xFFEF else c for c in text)
        text = unicodedata.normalize('NFC', text)
        return ' '.join(text.split()).lower()

    def tokenize(self, text):
        """Provided: Unicode letters, single digits, contractions and punctuation.
        Equivalent lexical grouping to CLIP's Unicode regex, without regex/ftfy.
        Normal Unicode input is supported, including Chinese and emoji.
        """
        parts, index = [], 0
        while index < len(text):
            if text[index].isspace():
                index += 1
                continue
            special = next((s for s in ('<start_of_text>', '<end_of_text>', "'s", "'t", "'re", "'ve", "'m", "'ll", "'d")
                            if text.startswith(s, index)), None)
            if special:
                parts.append(special)
                index += len(special)
                continue
            start = index
            category = unicodedata.category(text[index])[0]
            index += 1
            if category == 'L':
                while index < len(text) and unicodedata.category(text[index])[0] == 'L':
                    index += 1
            elif category != 'N':
                while index < len(text) and not text[index].isspace() and unicodedata.category(text[index])[0] not in ('L', 'N'):
                    index += 1
            parts.append(text[start:index])
        return parts

    def bpe(self, token):
        """Provided: repeatedly merge the adjacent pair with the lowest BPE rank."""
        if token in self.cache:
            return self.cache[token].split()
        word = tuple(token[:-1]) + (token[-1] + '</w>',)
        while len(word) > 1:
            pairs = set(zip(word, word[1:]))
            pair = min(pairs, key=lambda value: self.ranks.get(value, float('inf')))
            if pair not in self.ranks:
                break
            result, index = [], 0
            while index < len(word):
                if index + 1 < len(word) and (word[index], word[index + 1]) == pair:
                    result.append(word[index] + word[index + 1])
                    index += 2
                else:
                    result.append(word[index])
                    index += 1
            word = tuple(result)
        self.cache[token] = ' '.join(word)
        return list(word)

    def token_ids(self, text):
        """Provided: UTF-8 bytes -> reversible Unicode symbols -> BPE -> token IDs."""
        ids = []
        for token in self.tokenize(self.clean(text)):
            encoded = ''.join(self.byte_encoder[b] for b in token.encode('utf-8'))
            ids.extend(self.vocab[piece] for piece in self.bpe(encoded))
        return ids

    def __call__(self, article):
        """Accept a free text string, a list of strings, or a caption/headline dict."""
        if isinstance(article, dict):
            article = ' '.join(str(article.get(key, '')) for key in ('caption', 'headline'))
        return self.encode([article] if isinstance(article, str) else article)

    def encode(self, texts):
        """Provided: Build the real OpenCLIP BPE input, not the tiny lab vocabulary.
        Input: list of B arbitrary Unicode strings. Output: int64 IDs [B,77].
        Step 1: Build B rows of 77 zeros with lists and np.array(...,dtype="int64"); PAD is 0.
        Step 2: For each string, call the provided self.token_ids(text).
        Step 3: Prepend SOT=49406, append EOT=49407 to the resulting BPE IDs.
        Step 4: If length exceeds 77, keep the first 77 and set the final ID to EOT.
        Step 5: Write this sequence into the corresponding row, leaving padding 0.
        Return only tokens; the original text tower uses a causal mask, not a
        padding mask. EOT is the largest ID, so a basic loop can locate the first EOT.
        Do not use whitespace splitting, a train-only vocabulary, or CLS=2/SEP=3.
        """
        tokens = np.array([[0] * 77 for text in texts], dtype='int64')
        for index, text in enumerate(texts):
            ids = [49406] + self.token_ids(text) + [49407]
            ids = ids[:77]
            ids[-1] = 49407
            tokens[index, :len(ids)] = ids
        return tokens
