After the labelling functions have been applied to the corpus, we are left with many, potentially conflicting annotation layers (one per function). The goal of the aggregation step is to unify all those annotations into a single, probabilistic annotation.

`skweak` currently includes two distinct aggregation models:
- a *majority voter* that simply consider each labelling function as a voter, and outputs the most frequent label
- a *generative model* that represents the aggregated labels as latent variables, and the outputs of labelling functions as observed variables. For sequence labelling, this model takes the form of a Hidden Markov Model with multiple emissions (one per labelling functions). For text classification, this reduces to Naive Bayes, since there are no transitions.

### Basic setup

To aggregate the annotations of your documents using majority voting, simply create a `MajorityVoter` object:
```python
voter = MajorityVoter("maj_voter", labels=["PER", "LOC", "MISC", "ORG"], sequence_labelling=True)
```

where the first argument is the aggregator name and the second is the list of output labels that will be considered during the aggregation. Labels that are not specified as output (and are not underspecified, see below) are simply ignored from the aggregation. 

The third argument specifies whether the task is a sequence labelling task (in which each token receives an individual label) or not. If `sequence_labelling=False`, the aggregator simply determines all distinct spans occurring in the results of the labelling functions, and aggregates a classification decision for each. 

### Underspecified labels

One novelty in `skweak` is the ability to create labelling functions that produce *underspecified labels*. For instance, a function may predict that a token is part of a named entity (but without committing to a specific label), or that a sentence does *not* express a particular sentiment (but without committing to a specific class). This ability extends the expressive power of labelling functions and makes it possible to define complex hierarchies between categories - for instance, `COMPANY` may be a sub-category of `ORG`, which is itself a sub-category of `ENT`. It also enables the expression of "negative" signals that indicate that the output should *not* be a particular label.

To indicate that a label is underspecified, use the function `add_underspecified_label`:

```python
voter.add_underspecified_label("ENT", ["ORG", "LOC", "PER", "MISC"])
```

The line above specifies at `ENT` is a generic label that corresponds to both `ORG`, `LOC`, `PER` or `MISC`. A "negative" prediction would for instance take the form of a label `NOT_PER` with possible values `ORG`, `LOC` or `MISC`. The underspecified labels are taken into account in the aggregation and "vote" for all labels they are compatible with.

The aggregation itself can be executed by:
```python
voter(doc)
```

And the result will be available in `doc.spans["name_of_aggregator"]`.

### Labelling functions to consider

By default, the aggregator takes into account all labelling functions that are specified for a given document. But we sometimes wish to deliberately exclude some labelling functions, for instance in order to perform ablation experiments. To ensure a labelling function is skipped, you can simply update the variables `sources_to_avoid`:

```python
voter.sources_to_avoid.append("function_name_to_skip_in_aggregation")
```

### Generative model

An important shortcoming of the `MajorityVoter` is that it treats all labelling functions in the same manner, ignoring the fact that those functions may exhibit very different precision/recall tradeoffs. A better approach is to rely on a `generative model` that automatically learns the relative accuracy and correlations of each labelling functions by comparing the results of labelling functions with each other. 

To create this model, simply create an `HMM` model (this also works for text classification -- just that there are no transitions):
```python
hmm = HMM("hmm", labels=["PER", "LOC", "MISC", "ORG"], sequence_labelling=True)
```

Contrary to the majority voter, the HMM model must be fit before it can be applied. The easiest is to first store all documents (after the labelling functions have been applied to them) in a `DocBin` file:
```python
skweak.utils.docbin_writer(docs, "/path/to/file")
hmm.fit("/path/to/file")
```

The emission and transition probabilities are then estimated through the Baum-Welch algorithm, which a variant of EM that uses the forward-backward algorithm to compute the statistics for the expectation step. For efficient inference, skweak combines Python with C-compiled routines from the [hmmlearn](https://hmmlearn.readthedocs.io/) for parameter estimation and decoding. 

![Generative model](https://raw.githubusercontent.com/NorskRegnesentral/skweak/main/data/model.PNG)

### Redundancy weights

The emissions are of the basic HMM model are assumed to be independent of one another conditional on the latent label. But in practice, labelling functions are often correlated with one another. This is especially the case for labelling functions that are built from the output of other labelling functions. To capture those correlations, `skweak` has integrated a weighting scheme, such that labelling functions that are highly correlated with other sources get a lower weight. 

The strength of this weighting scheme is set by the variable `redundancy_weight`. A weight of 0 disables the weighting mechanism. 

### Probabilities

The `HMM` model generates posterior predictions over each possible label. Although the content in `doc.spans["name_of_aggregator"]` only contains the single most likely predictions, the raw posterior probabilities are available in `doc.spans["name_of_aggregator"].attrs['probs']`
