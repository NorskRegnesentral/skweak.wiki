<br>

## Step 1: Labelling functions

Labelling functions are at the core of `skweak`.  They can be constructed in several ways. The key idea behind all labelling functions is that they take a `Doc` object as input, and returns a list of (token-level) spans with associated labels. For sequence labelling, the spans simply corresponds to the entities one wish to detect. For text classification tasks (such as sentiment analysis), the span corresponds to the full text you wish to classify (which may be a sentence, or perhaps the full document). 

### `base.SpanAnnotator`

The generic class for all labelling functions is `SpanAnnotator`. An flexible way to create a labelling function is to create a child class of `SpanAggregator`, and implement the method `find_spans(doc)`, like this:

```python
class MoneyDetector(base.SpanAggregator):
    def __init__(self):
        super(MoneyDetector, self).__init__("money_detector")

    def find_spans(self, doc):
        for i, tok in enumerate(doc[1:]):
            if tok.text[0].isdigit() and tok.nbor(-1).is_currency:
                yield (i-1,i+1, "MONEY")

money_detector = MoneyDetector()
```

### `heuristics.FunctionAnnotator`

If the function to apply is relatively simple and stateless, one can also use `FunctionAnnotator` to accomplish the same thing:

```python
def money_detector_fun(doc):
    for i, tok in enumerate(doc[1:]):
        if tok.text[0].isdigit() and tok.nbor(-1).is_currency:
            yield (i-1,i+1, "MONEY")

money_detector = heuristics.FunctionAnnotator("money_detector", money_detector_fun)
```

In both cases, you can also specify a number of "incompatible labelling functions" (see `to_exclude` parameters) that should take precedence over the current function if their spans overlap with one another. For instance, if we were to add a function to detect entities of type `CARDINAL`, we may want to specify that we wish to skip numbers that were already labelled by `money_detector`, since the entity is then most likely a `MONEY`. 


### `heuristics.TokenConstraintAnnotator`

We sometimes wish to find all sequences of tokens that satisfy a given token-level constraint. For instance, we may wish to extract all spans of `NNP` tokens, and associate those with an `ENT` label:

```python
nnp_detector = TokenConstraintAnnotator("nnp_detector", lambda tok: tok.tag_ in {"NNP", "NNPS"}, "ENT")
```

`TokenConstraintAnnotator` only extract the longest subsequences where each token satisfies the constraint. It is also possible to specify specific tokens that may be relaxed from this constraint when occurring in the middle of the sequence (see method `add_gap_tokens`).

### `heuristics.SpanConstraintAnnotator`

We can create a similar type of labelling function where the constraint is at the level of spans instead of tokens. This labelling function depends on having access to the result of another labelling function to generate candidate spans. For instance, once can use the result of the `nnp_detector` above, and add an additional constraint that the span must be more than two tokens:

```python
multitoken_nnp_detector = SpanConstraintAnnotator("multitoken_nnp_detector", "nnp_detector", lambda span: len(span) > 1)
```

### `heuristics.SpanEditorAnnotator`

Instead of specifying a constraint, we can provide as function an "editor" which takes a span and returns another span or `None`. This can be done with `SpanEditorAnnotator`. For instance, we can extend the money detector we just created with a new function that checks whether the money entity is followed by a thousand/million/billion, like "$40 million", in which case we extend the span to include this last token:

```python
def transform_money_span(span):
    last_token = span[-1]
    if last_token .n_rights and last_token.nbor(1).text in {"thousand, million, billion}
        return span.doc[span.start:span.end+1]
    else:
        return span
money_detector2 = SpanEditorAnnotator("money_detector2", "money_detector", transform_money_span)
```

### `heuristics.VicinityAnnotator`

The last type of heuristic we can incorporate is based on cue words in the vicinity of a span. This labelling function is again based on the result of another function, such as `nnp_detector`. We then specify a list of cue words, and a window size for search for those cue words (either in their original form, or as lemma):

```python
# Typically, entities next to words like say/tell/listen etc. will be PERSON
cue_words = ["say", "indicate", "reply", "claim", "declare", "tell", "answer", "listen"]
VicinityAnnotator("money_detector2", cue_words, "nnp_detector", "PERSON", max_window=2)
```
Of course, this labelling function will "fail" from time to time, as a company can sometimes also be the agent or patient of those verbs. But it is worth stressing that labelling functions do not need to be perfect and should be expected to yield incorrect predictions from time to time. The purpose of weak supervision is precisely to combine together a set of weaker/noisier supervision signals, leading to a form of denoising. As long as we also integrate other labelling functions to detect e.g. ORG, the aggregation model should be able to find out what is the most likely prediction based on the results of all functions, and the estimated accuracy of each.

### `gazetteers.GazetteerAnnotator`

Another way to create labelling functions is by compiling lists of entities to detect. This is known in NLP as a *gazetteer*. `skweak` comes equipped with a gazetteer implementation that can scale to very large lists with several million entries. Technically, this is done by using a *trie* to efficiently search for all possible occurrences. 

In practice, you 

### `spacy.ModelAnnotator`

### `spacy.TruecaseAnnotator`

### `doclevel.DocumentHistoryAnnotator`

### `doclevel.DocumentMajorityAnnotator`

