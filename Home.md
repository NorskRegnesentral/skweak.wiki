
`skweak` is a versatile, Python-based software toolkit enabling NLP developers to apply _weak supervision_ to a wide range of tasks, and in particular sequence labelling and text classification. Instead of labelling data points by hand, we define _labelling functions_ to automatically annotate text documents from the target domain. The results of those labelling functions are then aggregated into one single annotation layer using a generative model.

<br>
<p align="center">
<img src="https://raw.githubusercontent.com/NorskRegnesentral/skweak/main/data/skweak_procedure.png">
</p>
<br>

As shown above, weak supervision with `skweak` is divided in several steps:

## [Start: Preprocessing](https://github.com/NorskRegnesentral/skweak/wiki/Start:-Preprocessing)

We must first prepare the (unlabelled) corpus onto which the labelling functions will be applied.  `skweak` is build on top of [SpaCy](http://www.spacy.io), and operates with Spacy `Doc` objects, so you first need to convert your documents to `Doc` objects with `spacy`.

## [Step 1: Labelling functions](https://github.com/NorskRegnesentral/skweak/wiki/Step-1:-Labelling-functions)

We then define a range of labelling functions that will take those documents and annotate spans with labels. Those labelling functions can take a variety of forms, from handcrafted heuristics to machine learning models, gazetteers, etc.  

## [Step 2: Aggregation](https://github.com/NorskRegnesentral/skweak/wiki/Step-2:-Aggregation)

Once the labelling functions have been applied to your corpus, we _aggregate_ their results in order to obtain a single, probabilistic annotation (instead of the multiple, possibly conflicting annotations from the labelling functions). This is done in `skweak` using a generative model that automatically estimates the relative accuracy and possible confuctions of each labelling function. 

## [Step 3: Final model](https://github.com/NorskRegnesentral/skweak/wiki/Step-3:-Final-model)

Finally, based on those aggregated labels, we train our final model. Step 2 gives us a labelled corpus that (probabilistically) aggregates the outputs of all labelling functions, and you can use this labelled data to estimate any kind of machine learning model.

<br>

***

<br>

If you wish to know more about `skweak` and how it relates to previous work on weak supervision, please have a look at our paper: 

Pierre Lison, Jeremy Barnes and Aliaksandr Hubin (2021), "[skweak: Weak Supervision Made Easy for NLP](http://arxiv.org/abs/2104.09683)", *arXiv:2104.09683*