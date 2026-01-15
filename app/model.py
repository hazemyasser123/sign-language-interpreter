import pickle
from collections import defaultdict


class TrieNode:
    """Node for Trie data structure"""
    def __init__(self):
        self.children = {}
        self.is_end_of_word = False
        self.frequency = 0


class TrieWordPredictor:
    """Trie-based word prediction"""
    def __init__(self):
        self.root = TrieNode()
        self.word_frequencies = {}
    
    def get_suggestions(self, prefix, max_suggestions=10):
        if not prefix:
            return []
        
        node = self.root
        for char in prefix.lower():
            if char not in node.children:
                return []
            node = node.children[char]
        
        suggestions = []
        self._collect_words(node, prefix.lower(), suggestions)
        suggestions.sort(key=lambda x: x[1], reverse=True)
        return [word for word, freq in suggestions[:max_suggestions]]
    
    def _collect_words(self, node, prefix, suggestions):
        if node.is_end_of_word:
            suggestions.append((prefix, node.frequency))
        for char, child_node in node.children.items():
            self._collect_words(child_node, prefix + char, suggestions)


class NGramWordPredictor:
    """N-gram based word prediction"""
    def __init__(self, n=3):
        self.n = n
        self.ngrams = defaultdict(lambda: defaultdict(int))
        self.word_scores = {}
    
    def __getstate__(self):
        state = self.__dict__.copy()
        state['ngrams'] = {k: dict(v) for k, v in self.ngrams.items()}
        return state
    
    def __setstate__(self, state):
        self.__dict__.update(state)
        self.ngrams = defaultdict(lambda: defaultdict(int), 
                                 {k: defaultdict(int, v) for k, v in state['ngrams'].items()})
    
    def get_suggestions(self, prefix, max_suggestions=10):
        if not prefix:
            return []
        
        prefix = prefix.lower()
        candidates = {}
        
        for word, score in self.word_scores.items():
            if word.startswith(prefix):
                ngram_score = 0
                for i in range(len(prefix) - self.n + 1):
                    ngram = prefix[i:i+self.n]
                    if i + self.n < len(word):
                        next_char = word[i+self.n]
                        ngram_score += self.ngrams[ngram].get(next_char, 0)
                
                total_score = score + ngram_score
                candidates[word] = total_score
        
        sorted_candidates = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
        return [word for word, score in sorted_candidates[:max_suggestions]]


class HybridWordPredictor:
    """Hybrid predictor combining Trie and N-gram"""
    def __init__(self, trie_predictor, ngram_predictor):
        self.trie_predictor = trie_predictor
        self.ngram_predictor = ngram_predictor
    
    def get_suggestions(self, prefix, max_suggestions=10):
        if not prefix:
            return []
        
        trie_suggestions = set(self.trie_predictor.get_suggestions(prefix, max_suggestions * 2))
        ngram_suggestions = set(self.ngram_predictor.get_suggestions(prefix, max_suggestions * 2))
        
        all_suggestions = trie_suggestions.union(ngram_suggestions)
        
        scored_suggestions = []
        for word in all_suggestions:
            score = 0
            if word in trie_suggestions:
                score += self.trie_predictor.word_frequencies.get(word, 0)
            if word in ngram_suggestions:
                score += self.ngram_predictor.word_scores.get(word, 0)
            
            scored_suggestions.append((word, score))
        
        scored_suggestions.sort(key=lambda x: x[1], reverse=True)
        return [word for word, score in scored_suggestions[:max_suggestions]]